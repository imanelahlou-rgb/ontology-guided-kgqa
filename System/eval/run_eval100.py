"""
Evaluation harness for the 100-question KGQA validation dataset (dataset test/files.zip).

Pipeline per question (production code is imported, never modified):
  1. route   : question_type_detector.detect_question_type()  (or dataset labels with --oracle-routing)
  2. dispatch:
       single_hop / single_hop_count -> entity linking -> schema retrieval -> triples
                                        -> prompt_builder.build_prompt() -> sparql_generator.run_sparql_pipeline()
                                        (same service path as System/scripts/run_eval30_batch.py)
       multi_hop                     -> multi_hop.pipeline.MultiHopRetrievalPipeline.run_diagnostic()
       multi_hop_count               -> multi_hop.pipeline_count.MultiHopCountPipeline.run_diagnostic()
  3. score   : predicted answer vs gold answer (exact match + set precision / recall / F1)

Instrumentation lives only in this file: OpenAI calls are intercepted by wrapping
openai.resources.chat.completions.Completions.create (token usage, latency, calling function),
and the entity-linking orchestrator's run() is wrapped for timing.

Usage (from System/, with venv_kgqa):
  .\\venv_kgqa\\Scripts\\python.exe eval\\run_eval100.py --dry-run            # no API call (routing only)
  .\\venv_kgqa\\Scripts\\python.exe eval\\run_eval100.py --limit 4            # first 4 questions
  .\\venv_kgqa\\Scripts\\python.exe eval\\run_eval100.py --ids Q001,Q031,Q061,Q086
  .\\venv_kgqa\\Scripts\\python.exe eval\\run_eval100.py --oracle-routing     # ablation: dataset labels
"""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import os
import re
import sys
import time
import traceback
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

EVAL_DIR = Path(__file__).resolve().parent
SYSTEM_DIR = EVAL_DIR.parent
ROOT_DIR = SYSTEM_DIR.parent
ZIP_PATH = ROOT_DIR / "dataset test" / "files.zip"
DATASET_DIR = EVAL_DIR / "outputs" / "dataset"
DATASET_JSON = DATASET_DIR / "kgqa_eval_dataset_100.json"
OWL_PATH = ROOT_DIR / "Application" / "ontology" / "covid_inferred.ttl"

for p in (ROOT_DIR, SYSTEM_DIR):  # repo root first: full kgqa_decomposer package (see run_eval30_batch.py)
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

log = logging.getLogger("run_eval100")

# Standard prefixes of the project (dataset gold queries carry no PREFIX block).
PREFIXES: dict[str, str] = {
    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
    "xsd": "http://www.w3.org/2001/XMLSchema#",
    "owl": "http://www.w3.org/2002/07/owl#",
    "covid": "http://ontology.eil.utoronto.ca/icity/COVID#",
    "person": "http://ontology.eil.utoronto.ca/icity/Person/",
    "household": "http://ontology.eil.utoronto.ca/icity/Household/",
    "codo": "https://w3id.org/codo#",
    "activity": "http://ontology.eil.utoronto.ca/icity/Activity/",
    "change": "http://ontology.eil.utoronto.ca/icity/Change/",
    "icontact": "http://ontology.eil.utoronto.ca/icontact.owl#",
    "iso21972": "http://ontology.eil.utoronto.ca/ISO21972/iso21972#",
    "time": "http://www.w3.org/2006/time#",
    "schema1": "http://schema.org/",
}

# Prefixes declared by covid_inferred.ttl itself and used by data/bundles.json. The pipeline resolves them through the
# graph's namespace bindings. They are used ONLY when the harness re-executes the pipeline's final query (added
# 2026-12-03: without them every final query using them was scored as an empty answer). They are not added to
# PREFIXES because rdflib keeps one prefix per namespace (household / icity-household share one), which would break
# the reference queries.
ONTOLOGY_PREFIXES: dict[str, str] = {
    "icity-household": "http://ontology.eil.utoronto.ca/icity/Household/",
    "icontact-owl": "http://ontology.eil.utoronto.ca/icontact.owl#",
    "gci-shelters-owl": "http://ontology.eil.utoronto.ca/GCI/Shelters/GCI-Shelters.owl#",
    "OM": "http://ontology.eil.utoronto.ca/icity/OM/",
    "skos": "http://www.w3.org/2004/02/skos/core#",
}


def prediction_prefixes(query: str) -> dict[str, str]:
    """Project prefixes plus the ontology prefixes the final query uses (a project prefix sharing the namespace of a
    used ontology prefix is left out, since rdflib keeps one prefix per namespace)."""
    used = {k: v for k, v in ONTOLOGY_PREFIXES.items() if re.search(rf"(?<![\w-]){re.escape(k)}:", query)}
    base = {k: v for k, v in PREFIXES.items() if v not in used.values() or re.search(rf"(?<![\w-]){re.escape(k)}:", query)}
    return {**base, **used}


PIPELINE_TYPES = ("single_hop", "single_hop_count", "multi_hop", "multi_hop_count")
# Questions kept with their dataset label but flagged (label not validated by the parser-based criterion).
LABEL_FLAGS = {
    "Q061": "labelled multi-hop, but the reference SPARQL has a single object-property edge (see checks/label_check.jsonl)",
}


# ─────────────────────────────────────────────────────────────── dataset ──
def ensure_dataset(path: Path | None = None) -> list[dict[str, Any]]:
    """Load the dataset. Default: extract the original zip to eval/outputs/dataset (never in place) and load the JSON.
    With `path`, load that JSON file instead (e.g. dataset test/kgqa_eval_dataset_100_v2.json)."""
    if path is not None:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        assert isinstance(data, list) and data, "unexpected dataset format"
        return data
    if not DATASET_JSON.is_file():
        DATASET_DIR.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(ZIP_PATH) as zf:
            zf.extractall(DATASET_DIR)
    data = json.loads(DATASET_JSON.read_text(encoding="utf-8"))
    assert isinstance(data, list) and data, "unexpected dataset format"
    return data


def gold_type(item: dict[str, Any]) -> str:
    hop = "multi_hop" if str(item.get("hop_type", "")).startswith("multi") else "single_hop"
    return hop + ("_count" if item.get("count_type") == "count" else "")


def with_prefixes(query: str) -> str:
    declared = {m.lower() for m in re.findall(r"(?im)^\s*PREFIX\s+([\w-]+)\s*:", query)}
    block = "".join(f"PREFIX {k}: <{v}>\n" for k, v in PREFIXES.items() if k.lower() not in declared)
    return block + query


# ───────────────────────────────────────────────────────── normalisation ──
_NUM_RE = re.compile(r"^[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?$")
_LABEL_CACHE: dict[str, set[str]] = {}


def _local_name(uri: str) -> str:
    return re.split(r"[#/]", uri.rstrip("/#"))[-1]


def _clean(text: str) -> str:
    text = text.strip().strip('"').strip()
    text = re.sub(r"\^\^.*$", "", text)  # drop datatype suffix if serialised
    return re.sub(r"\s+", " ", text).lower()


def value_forms(value: Any, graph: Any | None = None) -> set[str]:
    """All acceptable normalised forms of one answer value (URI local name, labels, number, yes/no)."""
    s = str(value).strip()
    if not s:
        return set()
    low = s.lower()
    if low in {"yes", "true"}:
        return {"yes"}
    if low in {"no", "false"}:
        return {"no"}
    if _NUM_RE.match(s):
        f = float(s)
        return {str(int(f)) if f.is_integer() else repr(f)}
    forms: set[str] = set()
    if s.startswith(("http://", "https://")):
        local = _local_name(s)
        forms.add(local.lower())
        forms.add(re.sub(r"[_\-]+", " ", local).lower().strip())
        if graph is not None:
            if s not in _LABEL_CACHE:
                from rdflib import RDFS, URIRef

                _LABEL_CACHE[s] = {_clean(str(o)) for o in graph.objects(URIRef(s), RDFS.label)}
            forms |= _LABEL_CACHE[s]
    else:
        c = _clean(s)
        forms.add(c)
        forms.add(re.sub(r"[_\-]+", " ", c))
        # date / dateTime literal → date part
        m = re.match(r"^(\d{4}-\d{2}-\d{2})", c)
        if m:
            forms.add(m.group(1))
    return {f for f in forms if f}


def split_gold(answer: str) -> list[str]:
    return [a.strip() for a in str(answer).split(";") if a.strip()]


def result_to_values(result: Any) -> list[str]:
    """rdflib Result (SELECT/ASK) → flat list of string values."""
    if result is None:
        return []
    if getattr(result, "type", None) == "ASK":
        return ["Yes" if bool(result.askAnswer) else "No"]
    vals: list[str] = []
    for row in result:
        for v in row:
            if v is not None:
                vals.append(str(v))
    return vals


def requested_column_values(result: Any) -> tuple[list[str], int]:
    """Values of the last projected variable (the requested value) and the number of projected columns.

    Used by the adjusted score (requested column only): a reference query that projects several columns (for
    example person and date) is compared on its last column only."""
    if result is None or getattr(result, "type", None) != "SELECT":
        return result_to_values(result), 1
    variables = list(getattr(result, "vars", None) or [])
    if len(variables) <= 1:
        return result_to_values(result), len(variables) or 1
    last = len(variables) - 1
    return [str(row[last]) for row in result if row[last] is not None], len(variables)


def score(pred_values: list[str], gold_values: list[str], graph: Any | None) -> dict[str, Any]:
    pf = [value_forms(v, graph) for v in pred_values]
    gf = [value_forms(v, graph) for v in gold_values]
    pf = [f for f in pf if f]
    gf = [f for f in gf if f]
    matched_gold = sum(1 for g in gf if any(g & p for p in pf))
    matched_pred = sum(1 for p in pf if any(p & g for g in gf))
    precision = matched_pred / len(pf) if pf else 0.0
    recall = matched_gold / len(gf) if gf else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    exact = bool(gf) and bool(pf) and matched_gold == len(gf) and matched_pred == len(pf)
    return {"exact_match": exact, "precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}


# ───────────────────────────────────────────────────── instrumentation ──
class CallRecorder:
    """Records OpenAI chat calls (caller, tokens, latency) and timed stages for the current question."""

    _TRACKED = (
        "generate_sparql", "correct_sparql", "correct_sparql_multihop", "fallback_llm_response",
        "fallback_from_chain", "decompose_question", "decompose_question_count", "decompose_count",
        "_run_once_count", "complete", "_call_openai", "correct_sparql_feedback",
    )

    def __init__(self) -> None:
        self.block_api = False
        self.reset()

    def reset(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.stages: dict[str, float] = defaultdict(float)

    def caller(self) -> str:
        names = [f.function for f in inspect.stack()[2:30]]
        for n in names:
            if n in self._TRACKED:
                return n
        return names[0] if names else "?"

    def install(self) -> None:
        from openai.resources.chat.completions import Completions

        original = Completions.create
        rec = self

        def wrapped(self_c, *args, **kwargs):  # type: ignore[no-untyped-def]
            if rec.block_api:
                raise RuntimeError("OpenAI call blocked (--dry-run)")
            who = rec.caller()
            t0 = time.perf_counter()
            try:
                resp = original(self_c, *args, **kwargs)
            except Exception as exc:  # recorded for the run guard, then re-raised unchanged
                rec.calls.append({"caller": who, "model_requested": kwargs.get("model"), "model_returned": None,
                                  "prompt_tokens": None, "completion_tokens": None,
                                  "latency_s": round(time.perf_counter() - t0, 3),
                                  "api_error": f"{type(exc).__name__}: {str(exc)[:300]}"})
                raise
            dt = time.perf_counter() - t0
            usage = getattr(resp, "usage", None)
            rec.calls.append({
                "caller": who,
                "model_requested": kwargs.get("model"),
                "model_returned": getattr(resp, "model", None),
                "prompt_tokens": getattr(usage, "prompt_tokens", None),
                "completion_tokens": getattr(usage, "completion_tokens", None),
                "latency_s": round(dt, 3),
            })
            rec.stages[f"llm:{who}"] += dt
            return resp

        Completions.create = wrapped  # type: ignore[assignment]

    def time_method(self, cls: Any, name: str, stage: str) -> None:
        original = getattr(cls, name)
        rec = self

        def wrapped(*args, **kwargs):  # type: ignore[no-untyped-def]
            t0 = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                rec.stages[stage] += time.perf_counter() - t0

        setattr(cls, name, wrapped)


REC = CallRecorder()

# Run guard (stop and report): assumed list price of the chat model, USD per 1M tokens (GPT-4o; to be checked).
PRICE_USD_PER_M = {"input": 2.50, "output": 10.00}
MAX_PROJECTED_COST_USD = 15.0
# The projection is checked from the 5th question on (2026-12-03): a single long first prompt stopped the v5 run after
# Q001 with a projection far above the real cost; runs are also launched under an external cumulative cost cap.
MIN_QUESTIONS_FOR_PROJECTION = 5
MAX_CONSECUTIVE_API_ERRORS = 5


# Per-model list prices, USD per 1M tokens (input, output), standard tier, from
# https://developers.openai.com/api/docs/pricing (fetched 2026-12-03). Reasoning tokens are billed as output and are
# included in completion_tokens. A model not listed is priced at the highest output price of the table (conservative).
MODEL_PRICES_USD_PER_M = {
    "gpt-4o": (2.50, 10.00), "gpt-4.1": (2.00, 8.00), "gpt-4.1-mini": (0.40, 1.60), "gpt-5": (1.25, 10.00),
    "gpt-5-mini": (0.25, 2.00), "gpt-5.1": (1.25, 10.00), "gpt-5.2": (1.75, 14.00), "gpt-5.3-codex": (1.75, 14.00),
    "gpt-5.4": (2.50, 15.00), "gpt-5.4-mini": (0.75, 4.50), "gpt-5.5": (5.00, 30.00), "gpt-6.2-sol": (2.00, 10.00),
    "gpt-6.1-sol": (2.00, 10.00), "o3": (2.00, 8.00),
}
_UNLISTED_PRICE = (10.00, 50.00)


def call_cost_usd(call: dict[str, Any]) -> float:
    model = str(call.get("model_requested") or os.environ.get("OPENAI_CHAT_MODEL") or "gpt-4o")
    pin, pout = MODEL_PRICES_USD_PER_M.get(model, _UNLISTED_PRICE)
    return (call.get("prompt_tokens") or 0) / 1e6 * pin + (call.get("completion_tokens") or 0) / 1e6 * pout


def cost_usd(rows: list[dict[str, Any]]) -> float:
    """Per-call priced cost when the rows carry it (cost_usd); otherwise the gpt-4o list price (older rows)."""
    if rows and all("cost_usd" in r for r in rows):
        return sum(r["cost_usd"] for r in rows)
    pin = sum(r.get("prompt_tokens") or 0 for r in rows)
    pout = sum(r.get("completion_tokens") or 0 for r in rows)
    return pin / 1e6 * PRICE_USD_PER_M["input"] + pout / 1e6 * PRICE_USD_PER_M["output"]


def load_env_from_bat() -> None:
    """Read OPENAI_API_KEY / OPENAI_CHAT_MODEL from set_env.bat like run_eval30_batch (values never printed)."""
    for bat in (SYSTEM_DIR / "set_env.bat", ROOT_DIR / "set_env.bat"):
        if not bat.is_file():
            continue
        for line in bat.read_text(encoding="utf-8").splitlines():
            m = re.match(r"^\s*set\s+(OPENAI_API_KEY|OPENAI_CHAT_MODEL|KGQA_ENABLE_FEWSHOT)\s*=\s*(.+?)\s*$", line, re.IGNORECASE)
            if m and not os.environ.get(m.group(1).upper()):
                os.environ[m.group(1).upper()] = m.group(2)


# ───────────────────────────────────────────────────────────── runners ──
class Services:
    """Lazily built production services (each heavy object built once)."""

    def __init__(self) -> None:
        import rdflib

        self.graph = rdflib.Graph()
        self.graph.parse(str(OWL_PATH), format="turtle")
        self._single: tuple[Any, ...] | None = None
        self._mh: Any = None
        self._mhc: Any = None

    def single(self) -> tuple[Any, ...]:
        if self._single is None:
            from entity_linking.pipeline_orchestrator import EntityLinkingPipelineOrchestrator
            from schema_retrieval.schema_enricher import SchemaEnricher
            from schema_retrieval.schema_retriever import SchemaRetriever
            from schema_retrieval.triple_retriever import TripleRetriever

            self._single = (
                EntityLinkingPipelineOrchestrator(kg_graph=self.graph),
                SchemaRetriever(graph=self.graph),
                SchemaEnricher(graph=self.graph),
                TripleRetriever(graph=self.graph),
            )
        return self._single

    def _mh_config(self, is_count: bool) -> Any:
        from multi_hop.config import MultiHopConfig

        return MultiHopConfig(
            ontology_path=OWL_PATH,
            cache_path=SYSTEM_DIR / "cache" / "class_properties.json",
            trace_dir=EVAL_DIR / "outputs" / "traces" / ("multihop_count" if is_count else "multihop"),
        )

    def multihop(self, is_count: bool) -> Any:
        if is_count:
            if self._mhc is None:
                from multi_hop.pipeline_count import MultiHopCountPipeline

                self._mhc = MultiHopCountPipeline(config=self._mh_config(True))
            return self._mhc
        if self._mh is None:
            from multi_hop.pipeline import MultiHopRetrievalPipeline

            self._mh = MultiHopRetrievalPipeline(config=self._mh_config(False))
        return self._mh


class _CachedLinker:
    """Lets test_pipeline_single_hop.run_entity_extractor_linker reuse one orchestrator payload (no 2nd run)."""

    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload

    def run(self, question: str) -> dict[str, Any]:  # noqa: ARG002
        return self.payload


def run_single_hop(svc: Services, question: str, qtype: str) -> dict[str, Any]:
    import test_pipeline_single_hop as tph
    from prompt_builder import build_prompt
    from sparql_generator import run_sparql_pipeline

    linker, schema_retriever, schema_enricher, triple_retriever = svc.single()
    payload = linker.run(question)
    entity_result = tph.run_entity_extractor_linker(question, _CachedLinker(payload))
    out: dict[str, Any] = {
        "anchor": dict(entity_result.anchor_entity or {}),
        "linked_entities": [
            {"uri": e.get("uri"), "label": e.get("label"), "node_type": e.get("node_type")}
            for e in (payload.get("final_entities") or []) if isinstance(e, dict)
        ],
        "filter_values": [e.get("uri") for e in (payload.get("filter_values") or []) if isinstance(e, dict)],
    }
    if entity_result.status == "failure":
        out.update(status="entity_linking_failure", sparql=None, answer=None)
        return out
    t0 = time.perf_counter()
    schema_candidates = tph.run_schema_retriever(question, entity_result, schema_retriever, schema_enricher)
    REC.stages["schema_retrieval"] += time.perf_counter() - t0
    t0 = time.perf_counter()
    triples = tph.run_triples_retriever(question, entity_result, schema_candidates, triple_retriever)
    REC.stages["triple_retrieval"] += time.perf_counter() - t0
    prompts = build_prompt(
        question=question, question_type=qtype, entity_result=entity_result,
        schema_candidates=schema_candidates, triples=triples,
    )
    t0 = time.perf_counter()
    res = run_sparql_pipeline(
        question=question, question_type=qtype, prompt_package=prompts, graph=svc.graph,
        anchor_uri=str(entity_result.anchor_entity.get("uri", "")).strip() or None, anchor_node_type=None,
    )
    REC.stages["sparql_pipeline"] += time.perf_counter() - t0
    out.update(
        status=res.get("status"), sparql=res.get("sparql"),
        answer=res.get("answer"), error=res.get("error"),
        n_schema_candidates=len(schema_candidates), n_triples=len(triples),
    )
    return out


def run_multi_hop(svc: Services, question: str, qid: str, is_count: bool) -> dict[str, Any]:
    if is_count:
        import multi_hop.pipeline_count as mod
    else:
        import multi_hop.pipeline as mod
    pipe = svc.multihop(is_count)
    mod.clear_pipeline_traces()
    ret = pipe.run_diagnostic(question=question, question_id=qid)
    trace = mod._all_traces[-1] if mod._all_traces else {}
    if trace.get("question_id") not in (None, qid):
        trace = {}
    anchor = ret.get("selected_initial_anchor")
    return {
        "anchor": {"uri": getattr(anchor, "uri", None), "label": getattr(anchor, "label", None)} if anchor else {},
        "linked_entities": trace.get("extracted_entities") or [],
        "selected_bundles": trace.get("selected_bundles"),
        "decomposition": trace.get("decomposition"),
        "class_anchor_fast_path": bool(trace.get("class_anchor_fast_path")),
        "n_retained_hops": len(trace.get("retained_chain") or []),
        "status": trace.get("sparql_status") or ret.get("status"),
        "sparql": trace.get("sparql_query"),
        "answer": trace.get("final_answer"),
        "error": trace.get("error") or ret.get("error"),
    }


# ─────────────────────────────────────────────────────────────── main ──
ROUTER_MODULES = {"v1": "question_type_detector_v1", "v2": "question_type_detector", "v3": "question_type_detector_v3", "v4": "question_type_detector_v4"}
ROUTER_VERSION = "v2"


def get_router() -> Any:
    """detect_question_type of the selected router: v1 = original (frozen copy), v2 = corrected (production)."""
    import importlib

    return importlib.import_module(ROUTER_MODULES[ROUTER_VERSION]).detect_question_type


def evaluate_one(svc: Services, item: dict[str, Any], oracle: bool) -> dict[str, Any]:
    detect_question_type = get_router()
    from sparql_generator import execute_sparql

    REC.reset()
    qid, question = str(item["id"]), str(item["question"])
    gtype = gold_type(item)
    t_total = time.perf_counter()
    t0 = time.perf_counter()
    detected, reason = detect_question_type(question)
    REC.stages["routing"] += time.perf_counter() - t0
    used = gtype if oracle else detected

    row: dict[str, Any] = {
        "id": qid, "category": item.get("category"), "question": question,
        "gold_type": gtype, "detected_type": detected, "routing_reason": reason, "router_version": ROUTER_VERSION,
        "routing_correct": detected == gtype, "pipeline_used": used, "oracle_routing": oracle,
    }
    try:
        if used.startswith("single_hop"):
            out = run_single_hop(svc, question, used)
        else:
            out = run_multi_hop(svc, question, qid, is_count=used.endswith("_count"))
    except Exception as exc:  # pipeline crash or decomposition ValueError → recorded, not fatal
        out = {"status": "exception", "sparql": None, "answer": None,
               "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc(limit=5)}
    status = str(out.get("status") or "")
    callers = [c["caller"] for c in REC.calls]

    # Predicted values: re-execute the final SPARQL locally (no API) to get structured bindings;
    # otherwise fall back to the textual answer returned by the pipeline.
    pred_values: list[str] = []
    pred_requested: list[str] | None = None
    if out.get("sparql") and status in {"success", "corrected", "fallback_count_template"}:
        ok, res, err = execute_sparql(out["sparql"], svc.graph, known_prefixes=prediction_prefixes(out["sparql"]))
        pred_values = result_to_values(res) if ok else []
        pred_requested = requested_column_values(res)[0] if ok else []
    elif out.get("answer") not in (None, ""):
        ans = out["answer"]
        pred_values = [str(ans)] if not isinstance(ans, list) else [str(a) for a in ans]

    # Scoring rule: ground truth = result of executing the reference SPARQL (with project prefixes) on
    # covid_inferred.ttl, not the stored answer string (the stored string is incomplete for Q069/Q070).
    gold_source = "reference_sparql_execution"
    gold_requested, gold_n_columns = None, 1
    try:
        gold_result = svc.graph.query(with_prefixes(item["sparql_query"]))
        gold_values = result_to_values(gold_result)
        gold_requested, gold_n_columns = requested_column_values(gold_result)
    except Exception as exc:  # noqa: BLE001 — fall back to the stored string, and say so
        gold_values, gold_source = split_gold(item.get("answer", "")), f"stored_answer (reference failed: {exc})"
    # Adjusted score (requested column only): differs from the raw score only when the reference projects several
    # columns; the prediction is then compared on its own last column as well.
    if gold_n_columns > 1 and gold_requested is not None:
        adj = score(pred_requested if pred_requested is not None else pred_values, gold_requested, svc.graph)
    else:
        adj = None
    row.update({
        "gold_source": gold_source,
        "label_flag": LABEL_FLAGS.get(qid),
        "anchor": out.get("anchor"),
        "linked_entities": out.get("linked_entities"),
        "filter_values": out.get("filter_values"),
        "selected_bundles": out.get("selected_bundles"),
        "decomposition": out.get("decomposition"),
        "class_anchor_fast_path": out.get("class_anchor_fast_path"),
        "n_retained_hops": out.get("n_retained_hops"),
        "generated_sparql": out.get("sparql"),
        "sparql_status": status,
        "sparql_executed": status in {"success", "corrected", "fallback_count_template"},
        "correction_used": status == "corrected"
            or any(c in {"correct_sparql", "correct_sparql_multihop", "correct_sparql_feedback"} for c in callers),
        "correction_after_empty_or_ungrounded": "correct_sparql_feedback" in callers,
        "generation_fixes": os.environ.get("KGQA_GENERATION_FIXES", "") == "1",
        "city_fixes": os.environ.get("KGQA_CITY_FIXES", "") == "1",
        "fallback_llm_general_knowledge": "fallback_llm_response" in callers,
        "fallback_chain_llm": "fallback_from_chain" in callers,
        "fallback_count_template": status == "fallback_count_template",
        "pipeline_answer_raw": None if out.get("answer") is None else str(out.get("answer"))[:2000],
        "predicted_values": pred_values[:200],
        "gold_answer": item.get("answer"),
        "gold_values": gold_values,
        "gold_sparql": item.get("sparql_query"),
        **score(pred_values, gold_values, svc.graph),
        "gold_n_columns": gold_n_columns,
        "error": out.get("error"),
        "traceback": out.get("traceback"),
        "llm_calls": REC.calls,
        "prompt_tokens": sum(c["prompt_tokens"] or 0 for c in REC.calls),
        "completion_tokens": sum(c["completion_tokens"] or 0 for c in REC.calls),
        "cost_usd": round(sum(call_cost_usd(c) for c in REC.calls), 6),
        "stage_latency_s": {k: round(v, 3) for k, v in REC.stages.items()},
        "total_latency_s": round(time.perf_counter() - t_total, 3),
    })
    row["exact_match_requested_column"] = adj["exact_match"] if adj else row["exact_match"]
    row["f1_requested_column"] = adj["f1"] if adj else row["f1"]
    return row


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def agg(rs: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rs)
        if not n:
            return {"n": 0}
        mean = lambda k: round(sum(float(r.get(k) or 0) for r in rs) / n, 4)  # noqa: E731
        return {
            "n": n,
            "routing_accuracy": mean("routing_correct"),
            "execution_rate": mean("sparql_executed"),
            "exact_match": mean("exact_match"),
            "exact_match_requested_column": mean("exact_match_requested_column"),
            "precision": mean("precision"), "recall": mean("recall"), "f1": mean("f1"),
            "correction_rate": mean("correction_used"),
            "correction_after_empty_or_ungrounded_rate": mean("correction_after_empty_or_ungrounded"),
            "fallback_general_knowledge_rate": mean("fallback_llm_general_knowledge"),
            "fallback_chain_rate": mean("fallback_chain_llm"),
            "fallback_count_template_rate": mean("fallback_count_template"),
            "mean_latency_s": mean("total_latency_s"),
            "mean_prompt_tokens": mean("prompt_tokens"), "mean_completion_tokens": mean("completion_tokens"),
            "status_counts": dict(Counter(r.get("sparql_status") for r in rs)),
        }

    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_cat[str(r.get("category"))].append(r)
    confusion = Counter((r["gold_type"], r["detected_type"]) for r in rows)
    return {
        "overall": agg(rows),
        "by_category": {k: agg(v) for k, v in sorted(by_cat.items())},
        "routing_confusion": [{"gold": g, "detected": d, "n": n} for (g, d), n in sorted(confusion.items())],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=None, help="process only the first N questions")
    ap.add_argument("--ids", type=str, default=None, help="comma-separated ids, e.g. Q001,Q061")
    ap.add_argument("--dry-run", action="store_true", help="routing only; any OpenAI call is blocked")
    ap.add_argument("--oracle-routing", action="store_true", help="dispatch on dataset labels (ablation)")
    ap.add_argument("--out", type=str, default=None, help="output directory (default eval/outputs/run_<ts>)")
    ap.add_argument("--router", choices=sorted(ROUTER_MODULES), default="v2",
                    help="v1 = original router (question_type_detector_v1), v2 = corrected router (default)")
    ap.add_argument("--city-fixes", action="store_true",
                    help="enable the city fixes v1 (sets KGQA_CITY_FIXES=1; see System/city_fixes.py)")
    ap.add_argument("--generation-fixes", action="store_true",
                    help="enable the generation fixes v1 (sets KGQA_GENERATION_FIXES=1; see System/sparql_guard.py)")
    ap.add_argument("--fewshot", choices=["default", "on", "off"], default="off",
                    help="multi-hop few-shot examples. off (default since 2026-12-03, Imane's decision) / on set "
                         "KGQA_ENABLE_FEWSHOT=false / true before any pipeline import; default = leave the environment "
                         "as it is (unset: on, the code default in multi_hop/config.py)")
    ap.add_argument("--v8-improvements", action="store_true",
                    help="enable the v8 improvements (sets KGQA_V8_IMPROVEMENTS=1; see System/v8_improvements.py)")
    ap.add_argument("--self-consistency", action="store_true",
                    help="with --v8-improvements: self-consistency n=3 (sets KGQA_V8_SELF_CONSISTENCY=1)")
    ap.add_argument("--sparql-model", type=str, default=None,
                    help="model of the SPARQL generation / correction calls only (sets KGQA_SPARQL_MODEL)")
    ap.add_argument("--dataset", type=str, default=None,
                    help="dataset JSON (default: original zip; e.g. '../dataset test/kgqa_eval_dataset_100_v2.json')")
    args = ap.parse_args()

    global ROUTER_VERSION
    ROUTER_VERSION = args.router
    if args.generation_fixes:
        os.environ["KGQA_GENERATION_FIXES"] = "1"
    if args.city_fixes:
        os.environ["KGQA_CITY_FIXES"] = "1"
    if args.fewshot != "default":
        os.environ["KGQA_ENABLE_FEWSHOT"] = "true" if args.fewshot == "on" else "false"
    if args.v8_improvements:
        os.environ["KGQA_V8_IMPROVEMENTS"] = "1"
    if args.self_consistency:
        assert args.v8_improvements, "--self-consistency requires --v8-improvements"
        os.environ["KGQA_V8_SELF_CONSISTENCY"] = "1"
    if args.sparql_model:
        os.environ["KGQA_SPARQL_MODEL"] = args.sparql_model
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    os.chdir(SYSTEM_DIR)  # production modules use paths relative to System/
    dataset_path = Path(args.dataset).resolve() if args.dataset else None
    data = ensure_dataset(dataset_path)
    if args.ids:
        wanted = {s.strip() for s in args.ids.split(",") if s.strip()}
        data = [d for d in data if d["id"] in wanted]
    if args.limit:
        data = data[: args.limit]

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    tag = ("dryrun" if args.dry_run else "oracle" if args.oracle_routing else "detector") + f"_router{args.router}"
    out_dir = Path(args.out) if args.out else EVAL_DIR / "outputs" / f"run_{tag}_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = out_dir / "results.jsonl"

    REC.install()
    if args.dry_run:
        REC.block_api = True
        detect_question_type = get_router()
        rows = []
        for item in data:
            d, reason = detect_question_type(item["question"])
            rows.append({"id": item["id"], "category": item["category"], "gold_type": gold_type(item),
                         "detected_type": d, "routing_reason": reason, "routing_correct": d == gold_type(item),
                         "router_version": ROUTER_VERSION})
        with jsonl.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[dry-run] {len(rows)} questions routed, accuracy="
              f"{sum(r['routing_correct'] for r in rows) / max(len(rows), 1):.2%}, openai_calls={len(REC.calls)}")
        print(f"[dry-run] wrote {jsonl}")
        return 0

    load_env_from_bat()
    if not os.environ.get("OPENAI_API_KEY"):
        print("OPENAI_API_KEY not set (System/set_env.bat)", file=sys.stderr)
        return 2
    from entity_linking.pipeline_orchestrator import EntityLinkingPipelineOrchestrator

    REC.time_method(EntityLinkingPipelineOrchestrator, "run", "entity_linking")
    svc = Services()
    meta = {
        "started_utc": ts, "n_questions": len(data), "oracle_routing": args.oracle_routing, "router": args.router,
        "chat_model_env": os.environ.get("OPENAI_CHAT_MODEL") or "gpt-4o (default)",
        "ontology": str(OWL_PATH), "dataset": str(dataset_path or DATASET_JSON), "python": sys.version,
        "generation_fixes": args.generation_fixes,
        "city_fixes": args.city_fixes,
        "fewshot_option": args.fewshot,
        "kgqa_enable_fewshot_env": os.environ.get("KGQA_ENABLE_FEWSHOT", "(unset: code default true)"),
        "v8_improvements": args.v8_improvements, "self_consistency": args.self_consistency,
        "sparql_model": os.environ.get("KGQA_SPARQL_MODEL") or "(unset: same as chat model)",
    }
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    rows = []
    consecutive_api_errors = 0
    stopped = None
    with jsonl.open("w", encoding="utf-8") as fh:
        for i, item in enumerate(data, 1):
            row = evaluate_one(svc, item, args.oracle_routing)
            rows.append(row)
            fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            fh.flush()
            print(f"[{i}/{len(data)}] {row['id']} gold={row['gold_type']} det={row['detected_type']} "
                  f"status={row['sparql_status']} EM={row['exact_match']} F1={row['f1']} "
                  f"({row['total_latency_s']}s, {len(row['llm_calls'])} LLM calls)", flush=True)
            calls = row["llm_calls"]
            consecutive_api_errors = consecutive_api_errors + 1 if calls and all(c.get("api_error") for c in calls) else 0
            projected = cost_usd(rows) / i * len(data)
            if consecutive_api_errors > MAX_CONSECUTIVE_API_ERRORS:
                stopped = f"stopped after {i} questions: {consecutive_api_errors} consecutive questions with API errors only"
            elif i >= MIN_QUESTIONS_FOR_PROJECTION and projected > MAX_PROJECTED_COST_USD:
                stopped = f"stopped after {i} questions: projected cost {projected:.2f} USD > {MAX_PROJECTED_COST_USD} USD"
            if stopped:
                print("[guard] " + stopped, flush=True)
                break
    meta.update({"finished_utc": datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S"), "n_done": len(rows),
                 "stopped": stopped, "cost_usd_at_assumed_price": round(cost_usd(rows), 4),
                 "model_prices_usd_per_m_tokens": MODEL_PRICES_USD_PER_M,
                 "assumed_price_usd_per_m_tokens": PRICE_USD_PER_M})
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    summary = summarize(rows)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary["overall"], indent=2))
    print(f"wrote {jsonl} and {out_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
