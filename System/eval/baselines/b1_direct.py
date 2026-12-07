"""Baseline B1: GPT-4o answers the question directly, without the knowledge graph (temperature 0, short answers).
Usage (from System/): venv_kgqa\\Scripts\\python.exe eval\\baselines\\b1_direct.py <dataset.json> <out_name> --cap 0.15
         [--model gpt-4o] [--limit N]
Paid: one chat call per question. Writes eval/outputs/<out_name>/results.jsonl, summary.json, summary.md.
"""
from __future__ import annotations

import argparse
import re
import time
from typing import Any

import common as c

SYSTEM_PROMPT = (
    "You answer questions about a COVID-19 dataset of persons, households, tests, contacts and health states. "
    "Give only the answer, with no explanation. Formats: for a yes/no question answer Yes or No; for a count give "
    "the number only; for a date use YYYY-MM-DD; for several values separate them with ' ; '. If you do not know, "
    "give your best guess."
)
USER_TEMPLATE = "Question: {question}\nAnswer:"
MAX_TOKENS = 100
RESERVE_USD = 0.002  # worst case per question at the gpt-4o list price (about 150 input and 100 output tokens)


def parse_answer(text: str) -> list[str]:
    text = text.strip().strip(".").strip()
    text = re.sub(r"^(answer\s*:\s*)", "", text, flags=re.I)
    parts = [p.strip().strip('"').strip() for p in re.split(r"\s*;\s*|\n+", text)]
    return [p for p in parts if p]


def make_answer_one(chat: c.Chat, graph: Any):
    def answer_one(item: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        row: dict[str, Any] = {"id": item["id"], "category": item.get("category"), "question": item["question"],
                               "baseline": "B1_direct_no_kg"}
        try:
            text, call = chat(SYSTEM_PROMPT, USER_TEMPLATE.format(question=item["question"]), MAX_TOKENS)
            row.update(raw_answer=text, llm_calls=[call], prompt_tokens=call["prompt_tokens"],
                       completion_tokens=call["completion_tokens"], cost_usd=call["cost_usd"])
            pred = parse_answer(text)
        except Exception as exc:  # noqa: BLE001 — recorded as missing
            row.update(error=f"{type(exc).__name__}: {str(exc)[:300]}", cost_usd=0.0)
            pred = []
        row["predicted_values"] = pred
        row.update(c.score_row(pred, None, item, graph))
        row["latency_s"] = round(time.perf_counter() - t0, 3)
        return row

    return answer_one


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("out_name")
    ap.add_argument("--cap", type=float, required=True)
    ap.add_argument("--model", default="gpt-4o")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    import rdflib

    c.h.load_env_from_bat()
    g = rdflib.Graph()
    g.parse(str(c.h.OWL_PATH), format="turtle")
    items = c.load_dataset(a.dataset)[: a.limit]
    summ = c.run("B1 direct answer, no KG", items, make_answer_one(c.Chat(a.model), g),
                 c.EVAL / "outputs" / a.out_name, a.cap, RESERVE_USD)
    print(c.summary_markdown("B1", summ))


if __name__ == "__main__":
    main()
