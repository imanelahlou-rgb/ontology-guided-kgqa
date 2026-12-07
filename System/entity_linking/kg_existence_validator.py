from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from rdflib import Graph, URIRef

from entity_linking.config import CrossEncoderRerankConfig
from entity_linking.dictionary_paths import KG_DICTIONARY_JSONL
from kg_config import KG_PATH, load_kg_graph

logger = logging.getLogger(__name__)

_ACTIVE_GRAPH_PATH: Path | None = None
_ACTIVE_GRAPH_SIGNATURE: str | None = None
_DICTIONARY_TYPE_BY_URI: dict[str, str] | None = None

_DICT_CLASS_VALUES = {"class", "owl_class", "rdfs_class"}
_DICT_PROPERTY_VALUES = {
    "property",
    "rdf_property",
    "object_property",
    "datatype_property",
    "annotation_property",
}
_SCHEMA_TYPES = _DICT_CLASS_VALUES.union(_DICT_PROPERTY_VALUES)


def _default_active_kg_path() -> Path | None:
    return KG_PATH


def _resolve_active_kg_path(config: CrossEncoderRerankConfig) -> Path | None:
    if config.active_kg_path:
        return Path(config.active_kg_path).expanduser().resolve()
    return _default_active_kg_path()


def _load_active_graph(config: CrossEncoderRerankConfig) -> tuple[Any | None, str | None, list[str]]:
    global _ACTIVE_GRAPH_PATH
    global _ACTIVE_GRAPH_SIGNATURE

    warnings: list[str] = []
    kg_path = _resolve_active_kg_path(config)
    if kg_path is None:
        warnings.append("active_kg_path_not_found")
        return None, None, warnings

    resolved_kg_path = kg_path.resolve()
    if resolved_kg_path != KG_PATH.resolve():
        warnings.append("active_kg_path_overridden_to_central_kg")
        if not resolved_kg_path.is_file():
            warnings.append("active_kg_path_not_found")
            return None, None, warnings
        graph = Graph()
        graph.parse(str(resolved_kg_path))
        signature = f"file://{resolved_kg_path}"
        _ACTIVE_GRAPH_PATH = resolved_kg_path
        _ACTIVE_GRAPH_SIGNATURE = signature
        return graph, signature, warnings

    try:
        graph, signature = load_kg_graph()
    except FileNotFoundError:
        warnings.append("active_kg_path_not_found")
        return None, None, warnings
    _ACTIVE_GRAPH_PATH = KG_PATH
    _ACTIVE_GRAPH_SIGNATURE = signature
    return graph, signature, warnings


def _uri_ref(value: Any) -> URIRef | None:
    text = str(value or "").strip()
    if not text:
        return None
    return URIRef(text)


def _canonicalize_type_text(value: Any) -> str:
    text = str(value or "").strip().lower()
    if not text:
        return ""
    return text.replace("-", "_")


def _load_dictionary_type_index() -> dict[str, str]:
    global _DICTIONARY_TYPE_BY_URI
    if _DICTIONARY_TYPE_BY_URI is not None:
        return _DICTIONARY_TYPE_BY_URI

    path = KG_DICTIONARY_JSONL
    index: dict[str, str] = {}
    if not path.is_file():
        _DICTIONARY_TYPE_BY_URI = index
        return index

    with path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            uri = str(row.get("uri", "")).strip()
            if not uri:
                continue
            raw_type = row.get("type")
            normalized = _canonicalize_type_text(raw_type)
            if normalized:
                index[uri] = normalized

    _DICTIONARY_TYPE_BY_URI = index
    return index


def _candidate_is_schema_term(candidate: dict[str, Any], dictionary_type: str | None) -> bool:
    if dictionary_type in _SCHEMA_TYPES:
        return True

    operational_type = str(candidate.get("operational_type", "")).strip().upper()
    if operational_type in {"CLASS", "PROPERTY", "DATATYPE_PROPERTY"}:
        return True

    raw_types = candidate.get("types")
    if isinstance(raw_types, (list, tuple, set)):
        values = raw_types
    elif raw_types is None:
        values = []
    else:
        values = [raw_types]

    for raw in values:
        normalized = _canonicalize_type_text(raw)
        if normalized in _SCHEMA_TYPES:
            return True
    return False


@dataclass(slots=True)
class CandidateKGValidation:
    uri: str
    validation_status: str
    exists_in_dictionary: bool
    dictionary_type: str | None
    exists_in_kg: bool
    subject_triple_count: int
    object_triple_count: int
    total_degree: int
    is_connected: bool
    kg_status: str
    kept_after_kg_validation: bool
    rejection_reason: str | None
    kg_version_coherent: bool


def validate_candidates_against_active_kg(
    *,
    candidates: list[dict[str, Any]],
    config: CrossEncoderRerankConfig,
) -> dict[str, Any]:
    trace: dict[str, Any] = {
        "kg_validation_applied": bool(config.kg_validation_enabled),
        "active_kg_version": None,
        "min_total_degree": config.min_total_degree,
        "allow_isolated_candidates": config.allow_isolated_candidates,
        "strict_kg_existence_check": config.strict_kg_existence_check,
        "warnings": [],
        "candidates_before_kg_validation": len(candidates),
        "candidates_after_kg_validation": 0,
        "candidate_validations": [],
    }
    if not config.kg_validation_enabled:
        trace["warnings"].append("kg_validation_disabled")
        trace["candidates_after_kg_validation"] = len(candidates)
        return {"candidates": list(candidates), "trace": trace}

    graph, kg_version, warnings = _load_active_graph(config)
    trace["warnings"].extend(warnings)
    trace["active_kg_version"] = kg_version
    if graph is None:
        trace["warnings"].append("kg_validation_skipped_no_active_graph")
        trace["candidates_after_kg_validation"] = len(candidates)
        return {"candidates": list(candidates), "trace": trace}

    dictionary_type_by_uri = _load_dictionary_type_index()
    kept: list[dict[str, Any]] = []
    for candidate in candidates:
        uri = str(candidate.get("uri", "")).strip()
        dictionary_type = dictionary_type_by_uri.get(uri)
        exists_in_dictionary = dictionary_type is not None
        is_schema_term = _candidate_is_schema_term(candidate, dictionary_type)

        uri_ref = _uri_ref(uri)
        subject_count = 0
        object_count = 0
        exists = False
        if uri_ref is not None:
            subject_count = sum(1 for _ in graph.triples((uri_ref, None, None)))
            object_count = sum(1 for _ in graph.triples((None, None, uri_ref)))
            exists = (subject_count + object_count) > 0
            if not exists and not config.strict_kg_existence_check:
                exists = uri_ref in graph.all_nodes()

        total_degree = subject_count + object_count
        is_connected = total_degree > 0
        status = "missing_from_kg"
        kept_after = False
        reason: str | None = None

        # Schema terms (classes/properties) are treated as connected if they either:
        # - have explicit schema triples as subject in the graph, or
        # - are dictionary-confirmed schema terms.
        # This avoids false negatives on instance-based ASK patterns.
        if is_schema_term and uri_ref is not None and subject_count > 0:
            exists = True
            is_connected = True
            status = "exists_and_connected"
            kept_after = True
        elif exists_in_dictionary and is_schema_term:
            logger.debug(
                "[KG_BYPASS] uri=%s dict_type=%s → bypassed",
                uri,
                dictionary_type,
            )
            exists = True
            is_connected = True
            status = "exists_and_connected"
            kept_after = True
        elif not exists:
            status = "missing_from_kg"
            reason = "missing_from_kg"
        elif not is_connected:
            status = "exists_but_isolated"
            kept_after = bool(config.allow_isolated_candidates)
            if not kept_after:
                reason = "isolated_candidate"
        elif total_degree < config.min_total_degree:
            status = "exists_but_weakly_connected"
            kept_after = True
        else:
            status = "exists_and_connected"
            kept_after = True

        candidate_version = candidate.get("kg_version")
        version_coherent = (
            candidate_version is None
            or str(candidate_version).strip() == ""
            or str(candidate_version).strip() == str(kg_version)
        )
        if not version_coherent:
            kept_after = False
            reason = "kg_version_mismatch"

        validation = CandidateKGValidation(
            uri=uri,
            validation_status=status,
            exists_in_dictionary=exists_in_dictionary,
            dictionary_type=dictionary_type,
            exists_in_kg=bool(exists),
            subject_triple_count=subject_count,
            object_triple_count=object_count,
            total_degree=total_degree,
            is_connected=is_connected,
            kg_status=status,
            kept_after_kg_validation=kept_after,
            rejection_reason=reason,
            kg_version_coherent=version_coherent,
        )
        trace["candidate_validations"].append(asdict(validation))
        if kept_after:
            kept.append(candidate)

    trace["candidates_after_kg_validation"] = len(kept)
    if not kept:
        trace["warnings"].append("no_candidates_survived_kg_validation")
    return {"candidates": kept, "trace": trace}
