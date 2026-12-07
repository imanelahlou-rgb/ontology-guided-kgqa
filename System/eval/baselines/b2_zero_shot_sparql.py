"""Baseline B2: zero-shot text-to-SPARQL with GPT-4o (temperature 0).
The model receives the question, the prefixes and a short schema summary: the names of the classes and of the
properties of the knowledge graph, with no instance, no domain or range, no example and no pipeline component.
One query is generated and executed with rdflib on covid_inferred.ttl. There is no correction round.
Usage (from System/): venv_kgqa\\Scripts\\python.exe eval\\baselines\\b2_zero_shot_sparql.py <dataset.json> <out_name>
         --cap 0.50 [--model gpt-4o] [--limit N]
Writes eval/outputs/<out_name>/results.jsonl, summary.json, summary.md.
"""
from __future__ import annotations

import argparse
import re
import time
from typing import Any

import rdflib
from rdflib import OWL, RDF, RDFS

import common as c

TECHNICAL = ("http://www.w3.org/1999/02/22-rdf-syntax-ns#", "http://www.w3.org/2000/01/rdf-schema#",
             "http://www.w3.org/2002/07/owl#", "http://www.w3.org/2001/XMLSchema#")
SYSTEM_PROMPT = (
    "You translate a question into one SPARQL 1.1 query over an RDF knowledge graph about COVID-19 (persons, "
    "households, COVID tests, contacts, health states). Use only the prefixes and the class and property names given. "
    "Use ASK for a yes/no question and SELECT (COUNT(DISTINCT ?x) AS ?count) for a count. Return only the query, with "
    "no explanation and no code fence."
)
USER_TEMPLATE = "Prefixes:\n{prefixes}\n\nClasses:\n{classes}\n\nProperties:\n{properties}\n\nQuestion: {question}\nSPARQL:"
MAX_TOKENS = 400
RESERVE_USD = 0.012  # worst case per question at the gpt-4o list price (about 3,000 input and 400 output tokens)


def _qname(graph: rdflib.Graph, iri: rdflib.URIRef, prefixes: dict[str, str]) -> str | None:
    for p, ns in prefixes.items():
        if str(iri).startswith(ns) and re.fullmatch(r"[A-Za-z_][\w\-]*", str(iri)[len(ns):]):
            return f"{p}:{str(iri)[len(ns):]}"
    return None


def schema_summary(graph: rdflib.Graph, prefixes: dict[str, str]) -> tuple[list[str], list[str]]:
    """Class and property names only: declared classes and classes used as rdf:type objects; declared properties and
    predicates used in the graph. Technical RDF/RDFS/OWL terms are left out, except rdf:type and rdfs:label."""
    classes = {x for x in graph.subjects(RDF.type, OWL.Class) if isinstance(x, rdflib.URIRef)}
    classes |= {x for x in graph.objects(None, RDF.type) if isinstance(x, rdflib.URIRef)}
    props = set(graph.subjects(RDF.type, OWL.ObjectProperty)) | set(graph.subjects(RDF.type, OWL.DatatypeProperty))
    props |= set(graph.predicates())
    keep = lambda x: not str(x).startswith(TECHNICAL)  # noqa: E731
    cls = sorted({q for x in classes if keep(x) for q in [_qname(graph, x, prefixes)] if q})
    prp = sorted({q for x in props if keep(x) for q in [_qname(graph, x, prefixes)] if q} | {"rdf:type", "rdfs:label"})
    return cls, prp


def build_user_prompt(question: str, graph: rdflib.Graph) -> str:
    prefixes = c.h.PREFIXES
    cls, prp = schema_summary(graph, prefixes)
    return USER_TEMPLATE.format(prefixes="\n".join(f"PREFIX {k}: <{v}>" for k, v in prefixes.items()),
                                classes=", ".join(cls), properties=", ".join(prp), question=question)


def clean_query(text: str) -> str:
    text = re.sub(r"^```(?:sparql)?\s*|\s*```$", "", text.strip(), flags=re.I)
    return text.strip()


def make_answer_one(chat: c.Chat, graph: rdflib.Graph):
    user_cache: dict[str, str] = {}

    def answer_one(item: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        row: dict[str, Any] = {"id": item["id"], "category": item.get("category"), "question": item["question"],
                               "baseline": "B2_zero_shot_text_to_sparql"}
        pred: list[str] = []
        pred_req: list[str] | None = None
        try:
            if item["question"] not in user_cache:
                user_cache[item["question"]] = build_user_prompt(item["question"], graph)
            text, call = chat(SYSTEM_PROMPT, user_cache[item["question"]], MAX_TOKENS)
            row.update(llm_calls=[call], prompt_tokens=call["prompt_tokens"],
                       completion_tokens=call["completion_tokens"], cost_usd=call["cost_usd"])
            query = clean_query(text)
            row["generated_sparql"] = query
            try:
                res = graph.query(c.h.with_prefixes(query))
                pred = c.h.result_to_values(res)
                pred_req = c.h.requested_column_values(res)[0]
                row["sparql_status"] = "success"
            except Exception as exc:  # noqa: BLE001 — no correction round
                row.update(sparql_status="execution_error", error=f"{type(exc).__name__}: {str(exc)[:300]}")
        except Exception as exc:  # noqa: BLE001 — API failure: missing
            row.update(error=f"{type(exc).__name__}: {str(exc)[:300]}", cost_usd=row.get("cost_usd", 0.0))
        row["predicted_values"] = pred[:200]
        row.update(c.score_row(pred, pred_req, item, graph))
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
    c.h.load_env_from_bat()
    g = rdflib.Graph()
    g.parse(str(c.h.OWL_PATH), format="turtle")
    items = c.load_dataset(a.dataset)[: a.limit]
    summ = c.run("B2 zero-shot text-to-SPARQL", items, make_answer_one(c.Chat(a.model), g),
                 c.EVAL / "outputs" / a.out_name, a.cap, RESERVE_USD)
    print(c.summary_markdown("B2", summ))


if __name__ == "__main__":
    main()
