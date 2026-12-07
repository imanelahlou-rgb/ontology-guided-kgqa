from __future__ import annotations

import logging
from typing import Any

from rdflib import URIRef
from rdflib.namespace import OWL, RDF, RDFS

from entity_linking.span_functional_typer import get_owl_type
from entity_linking.span_functional_typer import SpanFunctionalTyper
from kg_config import load_kg_graph

logger = logging.getLogger(__name__)
_DICT_CLASS_VALUES = {"class", "owl_class", "rdfs_class"}
_DICT_PROPERTY_VALUES = {
    "property",
    "rdf_property",
    "object_property",
    "annotation_property",
}
_DICT_NAMED_INDIVIDUAL_VALUES = {"named_individual", "namedindividual"}
_DICT_FILTER_VALUE_VALUES = {"filter_value"}
_DICT_INSTANCE_VALUES = {"instance", "individual", "entity"}


def _canonicalize_type_text(value: Any) -> str:
    text = str(value or "").strip().lower()
    if not text:
        return ""
    return text.replace("-", "_")


def _typing_from_dictionary(candidate: dict[str, Any]) -> tuple[str, str] | None:
    raw_values: list[Any] = []
    for key in ("real_rdf_type", "type", "uri_type", "type_hint"):
        if key in candidate and candidate.get(key) is not None:
            raw_values.append(candidate.get(key))
    types_field = candidate.get("types")
    if isinstance(types_field, (list, tuple, set)):
        raw_values.extend(types_field)
    elif types_field is not None:
        raw_values.append(types_field)

    for raw in raw_values:
        normalized = _canonicalize_type_text(raw)
        if normalized in _DICT_CLASS_VALUES:
            return "OWL_CLASS", "CLASS"
        if normalized in _DICT_PROPERTY_VALUES:
            return "RDF_PROPERTY", "PROPERTY"
        if normalized in _DICT_FILTER_VALUE_VALUES:
            return "FILTER_VALUE", "FILTER_VALUE"
        if normalized in _DICT_NAMED_INDIVIDUAL_VALUES:
            return "NAMED_INDIVIDUAL", "NAMED_INDIVIDUAL"
        if normalized in _DICT_INSTANCE_VALUES:
            return "INSTANCE", "INSTANCE"
    return None


def _typing_from_kg_uri(uri: str) -> tuple[str, str] | None:
    cleaned = str(uri or "").strip()
    if not cleaned:
        return None
    graph, _ = load_kg_graph()
    node = URIRef(cleaned)
    rdf_types = {str(obj) for obj in graph.objects(node, RDF.type)}

    if str(OWL.Class) in rdf_types or str(RDFS.Class) in rdf_types:
        return "OWL_CLASS", "CLASS"
    property_types = {str(RDF.Property), str(OWL.ObjectProperty), str(OWL.DatatypeProperty)}
    if rdf_types.intersection(property_types):
        return "RDF_PROPERTY", "PROPERTY"
    if rdf_types:
        return "INSTANCE", "INSTANCE"

    exists_as_subject = any(graph.triples((node, None, None)))
    exists_as_object = any(graph.triples((None, None, node)))
    if exists_as_subject or exists_as_object:
        return "INSTANCE", "INSTANCE"
    return None


def type_retained_candidates(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    typed: list[dict[str, Any]] = []
    for candidate in candidates:
        row = SpanFunctionalTyper.apply_chroma_candidate_typing(dict(candidate))
        if row.get("operational_type") == "filter_value":
            row["real_rdf_type"] = "FILTER_VALUE"
            row["type_functional"] = "filter_value"
            row["typing_source"] = "dictionary_filter_value"
            row["typing_warnings"] = []
            typed.append(row)
            continue
        if row.get("operational_type") == "named_individual":
            row["real_rdf_type"] = "NAMED_INDIVIDUAL"
            row["type_functional"] = "named_individual"
            row["typing_source"] = "chroma_named_individual"
            row["typing_warnings"] = []
            typed.append(row)
            continue
        warnings: list[str] = []
        uri = str(row.get("uri", "")).strip()
        dict_typing = _typing_from_dictionary(row)
        if dict_typing is not None:
            real_rdf_type, operational_type = dict_typing
            source = "dictionary"
            if operational_type == "FILTER_VALUE":
                row["operational_type"] = "filter_value"
                row["real_rdf_type"] = real_rdf_type
                row["type_functional"] = "filter_value"
                row["typing_source"] = source
                row["typing_warnings"] = warnings
                typed.append(row)
                continue
        else:
            kg_typing = _typing_from_kg_uri(uri)
            if kg_typing is not None:
                real_rdf_type, operational_type = kg_typing
                source = "kg"
            else:
                real_rdf_type, operational_type = "UNKNOWN", "UNKNOWN"
                source = "fallback"
                warnings.append("unable_to_determine_entity_type")

        if uri and operational_type == "INSTANCE":
            owl_type = get_owl_type(uri)
            if owl_type == "property":
                logger.warning(
                    "Type corrected: %s was 'instance' → now 'property' (OWL verification)",
                    uri,
                )
                real_rdf_type, operational_type = "RDF_PROPERTY", "PROPERTY"
                source = "owl_verification"
            elif owl_type == "class":
                logger.warning(
                    "Type corrected: %s was 'instance' → now 'class' (OWL verification)",
                    uri,
                )
                real_rdf_type, operational_type = "OWL_CLASS", "CLASS"
                source = "owl_verification"

        type_functional = {
            "INSTANCE": "instance",
            "CLASS": "class",
            "PROPERTY": "property",
            "NAMED_INDIVIDUAL": "named_individual",
            "FILTER_VALUE": "filter_value",
        }.get(operational_type, "unknown")

        row["real_rdf_type"] = real_rdf_type
        row["operational_type"] = operational_type
        row["type_functional"] = type_functional
        row["typing_source"] = source
        row["typing_warnings"] = warnings
        typed.append(row)
    return typed
