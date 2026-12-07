"""COUNT question decomposition for the multi-hop pipeline (same packaging as ``query_decomposer``)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

from kgqa_decomposer.decomposition.llm_client import LlmClient
from kgqa_decomposer.models import Entity

_SYSTEM_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_BUNDLES = str(_SYSTEM_ROOT / "data" / "bundles.json")
_DEFAULT_TTL = str(_SYSTEM_ROOT / "Application" / "ontology" / "covid_inferred.ttl")
_DECOMPOSER_COUNT_PATH = _SYSTEM_ROOT / "kgqa_decomposer" / "decomposer_count.py"


def _load_decomposer_count_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "_kgqa_decomposer_count_impl",
        _DECOMPOSER_COUNT_PATH,
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module spec from {_DECOMPOSER_COUNT_PATH}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _entities_from_payload(raw: list[dict]) -> list[Entity]:
    out: list[Entity] = []
    for e in raw:
        mention = str(e.get("mention") or e.get("surface_form") or "").strip()
        uri = str(e.get("uri") or "").strip()
        if not mention or not uri:
            continue
        type_iri = str(e.get("type_iri") or "http://www.w3.org/2002/07/owl#NamedIndividual")
        out.append(Entity(surface=mention, iri=uri, type_iri=type_iri))
    return out


def decompose_question_count(
    question: str,
    entities: list[dict],
    selected_bundles: list[dict] | None = None,
) -> dict[str, Any]:
    """Decompose a COUNT question; return shape expected by ``pipeline_count.run_diagnostic``."""
    mod = _load_decomposer_count_module()
    DecomposerCount = mod.DecomposerCount
    bundles_path = _DEFAULT_BUNDLES
    ttl_path = _DEFAULT_TTL
    client = LlmClient()
    decomposer = DecomposerCount(bundles_path=bundles_path, ttl_path=ttl_path, llm_client=client)
    ents = _entities_from_payload(entities)
    if selected_bundles is not None:
        bundle_names = [
            str(b.get("name", "")).strip()
            for b in selected_bundles
            if str(b.get("name", "")).strip()
        ]
        decomp = decomposer._run_once_count(question, ents, bundle_names)
        decomposer._validate_decomposition_structure(decomp)
    else:
        decomp = decomposer.decompose_count(question, ents)
    subquestions = [
        {
            "text": step.sub_question,
            "entities": list(step.entities),
            "subject_change": step.subject_change,
            "count_target": step.count_target,
        }
        for step in decomp.decomposition
    ]
    decomposition_full = [
        {
            "step": step.step,
            "sub_question": step.sub_question,
            "entities": list(step.entities),
            "expected_anchor_type": step.expected_anchor_type,
            "expected_property_or_relation": step.expected_property_or_relation,
            "expected_tail_type": step.expected_tail_type,
            "subject_change": step.subject_change,
            "count_target": step.count_target,
            "notes": step.notes,
        }
        for step in decomp.decomposition
    ]
    return {
        "subquestions": subquestions,
        "subqueries": [str(sq["text"]).strip() for sq in subquestions],
        "decomposition": decomposition_full,
    }
