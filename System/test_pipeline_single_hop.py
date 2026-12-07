# Run: source venv_kgqa/bin/activate && python System/test_pipeline_single_hop.py

from __future__ import annotations

import importlib
import json
import logging
import sys
import traceback
from pathlib import Path
from typing import Any

import rdflib


SYSTEM_DIR = Path(__file__).resolve().parent
ROOT_DIR = SYSTEM_DIR.parent
EVAL_PATH = (Path(__file__).resolve().parent / "eval_set_1_sample_50.jsonl").resolve()
OWL_PATH = ROOT_DIR / "Application" / "ontology" / "covid_inferred.ttl"
OUTPUT_PATH = SYSTEM_DIR / "test_sparql_results.jsonl"
MAX_QUESTIONS = 10

if str(SYSTEM_DIR) not in sys.path:
    sys.path.insert(0, str(SYSTEM_DIR))

from entity_linking.pipeline_orchestrator import EntityLinkingPipelineOrchestrator
from schema_retrieval.schema_enricher import SchemaEnricher
from schema_retrieval.schema_retriever import SchemaRetriever
from schema_retrieval.triple_retriever import TripleRetriever

from prompt_builder import (
    EntityLinkingResult,
    PipelineStopException,
    SchemaCandidate,
    build_prompt,
)
from sparql_generator import run_sparql_pipeline
from question_type_detector import detect_question_type

log = logging.getLogger(__name__)


def _safe_call(module: Any, names: list[str], *args: Any, **kwargs: Any) -> Any:
    """Call the first callable found in `module` from `names`."""
    for name in names:
        fn = getattr(module, name, None)
        if callable(fn):
            return fn(*args, **kwargs)
    raise AttributeError(f"None of these callables exist in module {module.__name__}: {names}")


def run_entity_extractor_linker(
    question: str,
    linker: EntityLinkingPipelineOrchestrator,
) -> EntityLinkingResult:
    """Run entity_extractor_linker module if present, else use orchestrator fallback."""
    try:
        module = importlib.import_module("entity_extractor_linker")
        output = _safe_call(
            module,
            ["entity_extractor_linker", "extract_and_link_entities", "run", "process"],
            question,
        )
        if isinstance(output, EntityLinkingResult):
            return output
        if isinstance(output, dict):
            return EntityLinkingResult(
                status=str(output.get("status", "failure")),
                anchor_entity=dict(output.get("anchor_entity") or {}),
                other_entities=list(output.get("other_entities") or []),
            )
    except Exception:
        pass

    fallback = linker.run(question)
    anchor = dict(fallback.get("anchor_entity") or {})
    final_entities = list(fallback.get("final_entities") or [])

    other_entities: list[dict[str, Any]] = []
    anchor_uri = str(anchor.get("uri", "")).strip()
    for entity in final_entities:
        if not isinstance(entity, dict):
            continue
        uri = str(entity.get("uri", "")).strip()
        if not uri or uri == anchor_uri:
            continue
        other_entities.append(
            {
                "mention": entity.get("mention") or entity.get("span", ""),
                "uri": uri,
                "label": entity.get("label", ""),
            }
        )

    return EntityLinkingResult(
        status=str(fallback.get("status", "failure")),
        anchor_entity={
            "mention": anchor.get("mention") or anchor.get("span", ""),
            "uri": anchor.get("uri", ""),
            "label": anchor.get("label", ""),
        },
        other_entities=other_entities,
    )


def run_schema_retriever(
    question: str,
    entity_result: EntityLinkingResult,
    schema_retriever: SchemaRetriever,
    schema_enricher: SchemaEnricher,
) -> list[SchemaCandidate]:
    """Retrieve and enrich schema candidates, then normalize to SchemaCandidate dataclasses."""
    retriever_output = schema_retriever.retrieve_schema(
        question=question,
        anchor_entity=entity_result.anchor_entity,
        resolved_entities=[entity_result.anchor_entity, *entity_result.other_entities],
        top_k_dense=50,
        top_k_final=10,
    )
    enriched = schema_enricher.enrich(retriever_output)
    raw_candidates = list(enriched.get("schema_candidates") or [])

    candidates: list[SchemaCandidate] = []
    for item in raw_candidates:
        if not isinstance(item, dict):
            continue
        candidates.append(
            SchemaCandidate(
                uri=str(item.get("uri", "")),
                label=str(item.get("label", "")),
                item_type=str(item.get("item_type", "")),
                enrichment=dict(item.get("enrichment") or {}),
                comment=str(item.get("comment", "")),
            )
        )
    return candidates


def run_triples_retriever(
    question: str,
    entity_result: EntityLinkingResult,
    schema_candidates: list[SchemaCandidate],
    triple_retriever: TripleRetriever,
) -> list[str]:
    """Retrieve triples and format each as '<s> <p> <o>'."""
    anchor_uri = str(entity_result.anchor_entity.get("uri", "")).strip()
    schema_dict = {
        "properties": [c.uri for c in schema_candidates if c.item_type == "property"],
        "classes": [c.uri for c in schema_candidates if c.item_type == "class"],
    }
    payload = triple_retriever.retrieve(
        question=question,
        anchor_entities=[anchor_uri] if anchor_uri else [],
        schema_candidates=schema_dict,
    )
    triples = list(payload.get("filtered_triples") or [])
    return [f"<{s}> <{p}> <{o}>" for s, p, o in triples]


def load_first_10_qualifying_questions(eval_path: Path) -> list[dict[str, Any]]:
    """
    Load all rows, detect question type from text, and keep first 10 qualifying rows.

    Qualifying detected types: single_hop, single_hop_count.
    """
    selected: list[dict[str, Any]] = []
    with eval_path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            row = json.loads(line)
            question = str(row.get("question", "")).strip()
            if not question:
                continue
            detected_type, _routing_reason = detect_question_type(question)
            if detected_type not in {"single_hop", "single_hop_count"}:
                continue
            selected.append({"question": question, "detected_type": detected_type, "raw_row": row})
            if len(selected) >= MAX_QUESTIONS:
                break
    return selected


def _format_rdflib_results(results: Any) -> str:
    """Convert rdflib query results to readable text with one value per line."""
    lines: list[str] = []
    try:
        for row in results:
            if isinstance(row, (tuple, list)):
                for value in row:
                    lines.append(str(value))
            else:
                try:
                    for value in row:
                        lines.append(str(value))
                except TypeError:
                    lines.append(str(row))
    except Exception:
        return str(results)
    return "\n".join(lines)


def main() -> None:
    """Run full single-hop pipeline end-to-end for first 10 sample questions."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    if not EVAL_PATH.exists():
        raise FileNotFoundError(f"Missing eval set file: {EVAL_PATH}")
    if not OWL_PATH.exists():
        raise FileNotFoundError(f"Missing ontology file: {OWL_PATH}")

    graph = rdflib.Graph()
    graph.parse(str(OWL_PATH))

    linker = EntityLinkingPipelineOrchestrator(kg_graph=graph)
    schema_retriever = SchemaRetriever(graph=graph)
    schema_enricher = SchemaEnricher(graph=graph)
    triple_retriever = TripleRetriever(graph=graph)

    rows = load_first_10_qualifying_questions(EVAL_PATH)
    print(f"Loaded {len(rows)} qualifying questions from {EVAL_PATH.name}")
    print("=" * 100)
    OUTPUT_PATH.write_text("", encoding="utf-8")
    saved_count = 0

    for idx, row in enumerate(rows, start=1):
        question = str(row.get("question", "")).strip()
        result: dict[str, Any] = {"question": question}
        print(f"[{idx}/10] Question: {question}")

        try:
            question_type, routing_reason = detect_question_type(question)
            print(f"Detected question type: {question_type} ({routing_reason})")

            if question_type in ("multi_hop", "multi_hop_count"):
                log.info("[routing] rerouted to multi-hop: %r", routing_reason)
                result["routing_decision"] = {
                    "final_type": question_type,
                    "reason": routing_reason,
                    "status": "rerouted_skip",
                }
                with OUTPUT_PATH.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                print("Skipping: rerouted to multi-hop pipeline.")
                print("-" * 100)
                continue

            detected_type = question_type

            # 2) entity_extractor_linker
            entity_result = run_entity_extractor_linker(question, linker)
            anchor_uri = str(entity_result.anchor_entity.get("uri", "")).strip()
            print(
                "Entity linking:"
                f" status={entity_result.status}"
                f" | anchor_uri={anchor_uri or 'N/A'}"
                f" | other_entities={len(entity_result.other_entities)}"
            )

            # 3) schema_retriever
            schema_candidates = run_schema_retriever(
                question=question,
                entity_result=entity_result,
                schema_retriever=schema_retriever,
                schema_enricher=schema_enricher,
            )
            print(f"Schema candidates retrieved: {len(schema_candidates)}")

            # 4) triples_retriever
            triples = run_triples_retriever(
                question=question,
                entity_result=entity_result,
                schema_candidates=schema_candidates,
                triple_retriever=triple_retriever,
            )
            print(f"Triples retrieved: {len(triples)}")

            # 5) prompt_builder
            prompts = build_prompt(
                question=question,
                question_type=detected_type,
                entity_result=entity_result,
                schema_candidates=schema_candidates,
                triples=triples,
            )
            print("\n--- SYSTEM PROMPT ---")
            print(prompts["system"])
            print("\n--- USER PROMPT ---")
            print(prompts["user"])
            anchor_entity = entity_result.anchor_entity
            functional_type = str(
                anchor_entity.get("functional_type")
                or anchor_entity.get("node_type")
                or ""
            ).strip().lower()
            anchor_node_type = (
                "class"
                if functional_type == "class"
                else "instance"
                if functional_type
                else None
            )
            sparql_result = run_sparql_pipeline(
                question=question,
                question_type=detected_type,
                prompt_package=prompts,
                graph=graph,
                anchor_uri=anchor_uri or None,
                anchor_node_type=anchor_node_type,
            )
            result_status = str(sparql_result.get("status", "")).strip()
            result_sparql = sparql_result.get("sparql")
            result_answer_obj = sparql_result.get("answer")

            if result_status in {"success", "corrected", "fallback_count_template"}:
                result_answer = _format_rdflib_results(result_answer_obj)
                result_sparql_query = result_sparql
            elif result_status == "fallback":
                result_answer = str(result_answer_obj) if result_answer_obj is not None else None
                result_sparql_query = None
            else:
                result_answer = None
                result_sparql_query = None

            output_row = {
                "question_type": detected_type,
                "question": question,
                "system_prompt": prompts["system"],
                "user_prompt": prompts["user"],
                "sparql_query": result_sparql_query,
                "answer": result_answer,
            }
            with OUTPUT_PATH.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(output_row, ensure_ascii=False) + "\n")
            saved_count += 1

        except PipelineStopException as exc:
            print(f"[PipelineStopException] Question: {question}")
            print(f"Reason: {exc}")
        except Exception:
            print(f"[Exception] Question: {question}")
            traceback.print_exc()
        finally:
            print("-" * 100)

    print(f"Saved {saved_count} results to test_sparql_results.jsonl")


if __name__ == "__main__":
    main()
