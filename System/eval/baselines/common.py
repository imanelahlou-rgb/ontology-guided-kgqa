"""Shared code of the two GPT-4o baselines (2026-12-04). Scoring is the scorer of the framework (run_eval100.py).

Baselines:
  B1 (b1_direct.py)            : direct answer without the knowledge graph.
  B2 (b2_zero_shot_sparql.py)  : zero-shot text-to-SPARQL, one query, executed with rdflib, no correction round.

Metrics, overall and per category A/B/C/D, computed exactly as for the framework:
  strict EM            : same value set after trimming and lower-casing only (analyse_end_to_end_v4.py);
  relaxed EM           : run_eval100.score exact_match (IRI = local name or label, date part, '_'/'-' as spaces);
  requested-column EM  : relaxed EM on the last projected column when the reference projects several columns;
  F1                   : run_eval100.score f1;
  A / W / M            : answered and correct (relaxed EM), answered and wrong, missing (no value or an error);
  cost                 : per-call list price (run_eval100.call_cost_usd).
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
EVAL = HERE.parent
SYSTEM = EVAL.parent
sys.path[:0] = [str(SYSTEM), str(SYSTEM.parent), str(EVAL)]

import run_eval100 as h  # noqa: E402

TEMPERATURE = 0.0


def load_dataset(path: str | Path) -> list[dict[str, Any]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def gold_for(item: dict[str, Any], graph: Any) -> tuple[list[str], list[str] | None, int]:
    """Gold = execution of the reference SPARQL (as for the framework): values, requested column, n columns."""
    res = graph.query(h.with_prefixes(item["sparql_query"]))
    values = h.result_to_values(res)
    requested, n_cols = h.requested_column_values(res)
    return values, requested, n_cols


def strict_em(pred: list[str], gold: list[str]) -> bool:
    norm = lambda v: str(v).strip().lower()  # noqa: E731
    return bool(pred) and bool(gold) and {norm(v) for v in pred} == {norm(v) for v in gold}


def score_row(pred: list[str], pred_requested: list[str] | None, item: dict[str, Any], graph: Any) -> dict[str, Any]:
    gold, gold_req, n_cols = gold_for(item, graph)
    s = h.score(pred, gold, graph)
    if n_cols > 1 and gold_req is not None:
        adj = h.score(pred_requested if pred_requested is not None else pred, gold_req, graph)
    else:
        adj = s
    return {"gold_values": gold, "gold_n_columns": n_cols, "strict_exact_match": strict_em(pred, gold), **s,
            "exact_match_requested_column": adj["exact_match"], "f1_requested_column": adj["f1"]}


def awm(row: dict[str, Any]) -> str:
    if row.get("error") or not row.get("predicted_values"):
        return "M"
    return "A" if row.get("exact_match") else "W"


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def agg(rs):
        n = len(rs)
        if not n:
            return {"n": 0}
        cnt = lambda k: sum(bool(r.get(k)) for r in rs)  # noqa: E731
        return {"n": n, "strict_em": cnt("strict_exact_match"), "relaxed_em": cnt("exact_match"),
                "requested_column_em": cnt("exact_match_requested_column"),
                "mean_f1": round(sum(r.get("f1") or 0 for r in rs) / n, 4),
                "A": sum(awm(r) == "A" for r in rs), "W": sum(awm(r) == "W" for r in rs),
                "M": sum(awm(r) == "M" for r in rs),
                "prompt_tokens": sum(r.get("prompt_tokens") or 0 for r in rs),
                "completion_tokens": sum(r.get("completion_tokens") or 0 for r in rs),
                "cost_usd": round(sum(r.get("cost_usd") or 0 for r in rs), 4),
                "mean_latency_s": round(sum(r.get("latency_s") or 0 for r in rs) / n, 3)}

    by_cat = defaultdict(list)
    for r in rows:
        by_cat[str(r.get("category", "?"))[:1]].append(r)
    return {"overall": agg(rows), "by_category": {k: agg(v) for k, v in sorted(by_cat.items())}}


def summary_markdown(name: str, summ: dict[str, Any]) -> str:
    keys = ["n", "strict_em", "relaxed_em", "requested_column_em", "mean_f1", "A", "W", "M", "cost_usd"]
    lines = [f"# {name}", "", "| scope | " + " | ".join(keys) + " |", "|---" * (len(keys) + 1) + "|"]
    for scope, s in [("overall", summ["overall"])] + list(summ["by_category"].items()):
        lines.append(f"| {scope} | " + " | ".join(str(s.get(k, "")) for k in keys) + " |")
    return "\n".join(lines) + "\n"


class Chat:
    """Minimal OpenAI chat wrapper (temperature 0). `create` may be replaced by a mock in the tests."""

    def __init__(self, model: str, create: Callable[..., Any] | None = None) -> None:
        self.model = model
        self._create = create

    def __call__(self, system: str, user: str, max_tokens: int) -> tuple[str, dict[str, Any]]:
        if self._create is None:
            from openai import OpenAI

            self._create = OpenAI(api_key=os.environ.get("OPENAI_API_KEY")).chat.completions.create
        t0 = time.perf_counter()
        resp = self._create(model=self.model, temperature=TEMPERATURE, max_tokens=max_tokens,
                            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
        usage = getattr(resp, "usage", None)
        call = {"model_requested": self.model, "model_returned": getattr(resp, "model", None),
                "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
                "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
                "latency_s": round(time.perf_counter() - t0, 3)}
        call["cost_usd"] = round(h.call_cost_usd(call), 6)
        return (resp.choices[0].message.content or "").strip(), call


def run(name: str, items: list[dict[str, Any]], answer_one: Callable[[dict[str, Any]], dict[str, Any]],
        out_dir: Path, cap_usd: float, per_question_reserve_usd: float) -> dict[str, Any]:
    """Answer every item in order; stop before a question whose worst-case cost could pass the cap."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, spent, stopped = [], 0.0, None
    with (out_dir / "results.jsonl").open("w", encoding="utf-8") as fh:
        for item in items:
            if spent + per_question_reserve_usd > cap_usd:
                stopped = f"cap {cap_usd} USD reached before {item['id']} (spent {spent:.4f})"
                break
            row = answer_one(item)
            spent += row.get("cost_usd") or 0
            rows.append(row)
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"{row['id']} EM={row.get('exact_match')} cost={spent:.4f}", flush=True)
    summ = summarize(rows)
    summ.update(run=name, n_items=len(items), n_answered=len(rows), stopped=stopped, cap_usd=cap_usd)
    (out_dir / "summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    (out_dir / "summary.md").write_text(summary_markdown(name, summ), encoding="utf-8")
    return summ
