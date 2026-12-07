from __future__ import annotations

import json
import logging
import re
from collections import defaultdict
from dataclasses import dataclass
from enum import Enum
from typing import Any

from dictionnaire.lemmatization_shared import normalize_and_lemmatize_text
from dictionnaire.shared_normalize import normalize_text
from dictionnaire.question_span_prep import CandidateSpan
from rdflib import Graph, URIRef
from rdflib.namespace import OWL, RDF, RDFS

from entity_linking.dictionary_paths import KG_DICTIONARY_JSONL
from entity_linking.kg_dictionary_fields import iter_alias_surface_forms, label_normalized_from_row
from kg_config import load_kg_graph
from kg_span_extractor import DATE_EN, english_date_match_to_iso

logger = logging.getLogger(__name__)

OWL_OBJECT_PROPERTY = URIRef("http://www.w3.org/2002/07/owl#ObjectProperty")
OWL_DATATYPE_PROPERTY = URIRef("http://www.w3.org/2002/07/owl#DatatypeProperty")
OWL_ANNOTATION_PROPERTY = URIRef("http://www.w3.org/2002/07/owl#AnnotationProperty")
OWL_CLASS = URIRef("http://www.w3.org/2002/07/owl#Class")
RDFS_CLASS = URIRef("http://www.w3.org/2000/01/rdf-schema#Class")

_ONTOLOGY_GRAPH: Graph | None = None


def _get_ontology_graph() -> Graph:
    global _ONTOLOGY_GRAPH
    if _ONTOLOGY_GRAPH is None:
        graph, _ = load_kg_graph()
        _ONTOLOGY_GRAPH = graph
    return _ONTOLOGY_GRAPH


def get_owl_type(uri: str, ontology_graph: Graph | None = None) -> str:
    """
    Verify the OWL type of a URI in the ontology.
    Returns: 'property', 'class', 'named_individual', or 'instance'
    """
    ref = URIRef(uri)
    graph = ontology_graph or _get_ontology_graph()
    if (ref, RDF.type, OWL_OBJECT_PROPERTY) in graph:
        return "property"
    if (ref, RDF.type, OWL_DATATYPE_PROPERTY) in graph:
        return "property"
    if (ref, RDF.type, OWL_ANNOTATION_PROPERTY) in graph:
        return "property"
    if (ref, RDF.type, OWL_CLASS) in graph:
        return "class"
    if (ref, RDF.type, RDFS_CLASS) in graph:
        return "class"
    return "instance"


def _chroma_type_from_candidate(candidate: dict[str, Any]) -> str:
    meta = candidate.get("metadata")
    if isinstance(meta, dict):
        chroma_type = str(meta.get("type", "")).strip().lower()
        if chroma_type:
            return chroma_type
    types_field = candidate.get("types")
    if isinstance(types_field, (list, tuple)) and types_field:
        return str(types_field[0]).strip().lower()
    if candidate.get("type") is not None:
        return str(candidate.get("type", "")).strip().lower()
    return "instance"


def verify_chroma_candidate_type(candidate: dict[str, Any]) -> dict[str, Any]:
    """Apply OWL-verified type over Chroma metadata when they conflict."""
    row = dict(candidate)
    uri = str(row.get("uri", "")).strip()
    if not uri:
        return row

    chroma_type = _chroma_type_from_candidate(row)
    owl_type = get_owl_type(uri, _get_ontology_graph())

    if owl_type in ("property", "class") and chroma_type == "instance":
        logger.warning(
            "Type corrected: %s was '%s' → now '%s' (OWL verification)",
            uri,
            chroma_type,
            owl_type,
        )
        resolved = owl_type
    else:
        resolved = chroma_type or owl_type or "instance"

    row["type"] = resolved
    if isinstance(row.get("metadata"), dict):
        row["metadata"] = {**row["metadata"], "type": resolved}
    if isinstance(row.get("types"), list) and row["types"]:
        row["types"] = [resolved, *row["types"][1:]]
    elif resolved:
        row["types"] = [resolved]
    return row


class SpanFunctionalType(Enum):
    INSTANCE_CANDIDATE = "instance"
    CLASS_CANDIDATE = "class"
    PROPERTY_CANDIDATE = "property"
    NAMED_INDIVIDUAL_CANDIDATE = "named_individual"
    LITERAL_CONSTRAINT = "literal"


ID_PATTERNS = [
    re.compile(r"\bfamily\s+\d{4}\b", flags=re.IGNORECASE),
    re.compile(r"\bhousehold\s+\d{4}\b", flags=re.IGNORECASE),
    re.compile(r"\bcontact\s+\d{5}\b", flags=re.IGNORECASE),
    re.compile(r"\btest\s+visit\s+\d{5}\b", flags=re.IGNORECASE),
    re.compile(r"\bvaccination\s+course\s+\d{5}\b", flags=re.IGNORECASE),
    re.compile(r"\bperson\s+\w+\s+\w+\s+\d\b", flags=re.IGNORECASE),
    re.compile(r"\bresource[\s]item[\s]\d{5}\b", flags=re.IGNORECASE),
]

ADDRESS_ATTR = [
    re.compile(r"\bbuilding\s+(?:number\s+)?\d+\b", flags=re.IGNORECASE),
    re.compile(r"\bpostal\s+code\s+\d{4,6}\b", flags=re.IGNORECASE),
]

_ISO_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_DIGIT_RE = re.compile(r"\d+")
_BARE_NUMERIC_RE = re.compile(r"^\d{1,10}$")
_STREET_WITH_NAME_RE = re.compile(
    r"\b(?:rue|avenue|boulevard|chemin)\s+[a-z][a-z0-9\s\-]+",
    flags=re.IGNORECASE,
)

# Negation / symptom-free phrases reference boolean datatype properties (e.g. isFreeSymptom).
NEGATION_PROPERTY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^no\s+\S+", flags=re.IGNORECASE),
    re.compile(r"^without\s+\S+", flags=re.IGNORECASE),
    re.compile(r"^free\s+of\s+\S+", flags=re.IGNORECASE),
    re.compile(r"^has\s+no\s+\S+", flags=re.IGNORECASE),
    re.compile(r"^lacks?\s+\S+", flags=re.IGNORECASE),
    re.compile(r"^is\s+\S+-free$", flags=re.IGNORECASE),
    re.compile(r"^is\s+\S+\s+free$", flags=re.IGNORECASE),
)


@dataclass(slots=True)
class TypedSpanRecord:
    span: CandidateSpan
    functional_type: SpanFunctionalType
    literal_value: str | None
    typing_reason: str
    direct_match: dict[str, Any] | None = None


class SpanFunctionalTyper:
    def __init__(self) -> None:
        self._class_aliases: dict[str, dict[str, Any]] = {}
        self._property_aliases: dict[str, dict[str, Any]] = {}
        self._named_individual_aliases: dict[str, dict[str, Any]] = {}
        self._class_uri_aliases: dict[str, set[str]] = defaultdict(set)
        self._load_alias_index()

    def _load_alias_index(self) -> None:
        dictionary_path = KG_DICTIONARY_JSONL
        if not dictionary_path.is_file():
            return
        with dictionary_path.open("r", encoding="utf-8") as handle:
            for raw in handle:
                line = raw.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                typ = str(row.get("type", "")).strip().lower()
                if typ not in {"class", "property", "named_individual", "filter_value"}:
                    continue
                variants: set[str] = set()
                label_norm = label_normalized_from_row(row)
                if label_norm:
                    variants.add(label_norm)
                for _surface_raw, surface_norm in iter_alias_surface_forms(row):
                    if surface_norm:
                        variants.add(surface_norm)
                if typ == "class":
                    index = self._class_aliases
                elif typ == "property":
                    index = self._property_aliases
                else:
                    index = self._named_individual_aliases
                row_uri = str(row.get("uri", "")).strip()
                entry_payload = {
                    "uri": row.get("uri"),
                    "label": row.get("label"),
                    "type": typ,
                    "description": row.get("description"),
                    "property": row.get("property"),
                    "filter_role": row.get("filter_role"),
                }
                for key in variants:
                    index[key] = dict(entry_payload)
                    if typ == "class" and row_uri:
                        self._class_uri_aliases[row_uri].add(key)
                for alias in row.get("aliases") or []:
                    if not isinstance(alias, dict):
                        continue
                    lemma = str(alias.get("lemma_normalized", "")).strip()
                    if lemma and lemma not in index:
                        index[lemma] = dict(entry_payload)
                        if typ == "class" and row_uri:
                            self._class_uri_aliases[row_uri].add(lemma)

        # PersonPD: KG dictionary uses ``instance``; linking treats surface forms as schema anchors (R5).
        pd_row = {
            "uri": "http://ontology.eil.utoronto.ca/icity/Person/PersonPD",
            "label": "Person PD",
            "type": "instance",
            "description": "",
        }
        pd_uri = str(pd_row["uri"]).strip()
        for pd_norm in ("person pd", "personpd"):
            self._class_aliases.setdefault(pd_norm, pd_row)
            if pd_uri:
                self._class_uri_aliases[pd_uri].add(pd_norm)

    def type_spans(self, spans: list[CandidateSpan]) -> list[TypedSpanRecord]:
        typed: list[TypedSpanRecord] = []
        for span in spans:
            norm = normalize_text(span.normalized_text or span.text)
            text = span.text or ""

            if any(p.search(text) for p in ID_PATTERNS):
                typed.append(
                    TypedSpanRecord(
                        span=span,
                        functional_type=SpanFunctionalType.INSTANCE_CANDIDATE,
                        literal_value=None,
                        typing_reason="id_pattern_match",
                    )
                )
                continue

            if any(p.search(text) for p in ADDRESS_ATTR):
                if not self._is_pure_literal_constraint(text=text, normalized=norm):
                    # Mixed spans (attribute + named referent) must remain entity candidates.
                    typed.append(
                        TypedSpanRecord(
                            span=span,
                            functional_type=SpanFunctionalType.INSTANCE_CANDIDATE,
                            literal_value=None,
                            typing_reason="address_pattern_with_named_referent_fallback_instance",
                        )
                    )
                    continue
                typed.append(
                    TypedSpanRecord(
                        span=span,
                        functional_type=SpanFunctionalType.LITERAL_CONSTRAINT,
                        literal_value=self._extract_literal_value(text),
                        typing_reason="address_attribute_value",
                    )
                )
                continue

            if DATE_EN.search(text):
                if not self._is_pure_literal_constraint(text=text, normalized=norm):
                    typed.append(
                        TypedSpanRecord(
                            span=span,
                            functional_type=SpanFunctionalType.INSTANCE_CANDIDATE,
                            literal_value=None,
                            typing_reason="date_pattern_with_named_referent_fallback_instance",
                        )
                    )
                    continue
                typed.append(
                    TypedSpanRecord(
                        span=span,
                        functional_type=SpanFunctionalType.LITERAL_CONSTRAINT,
                        literal_value=self._extract_literal_value(text),
                        typing_reason="english_date_match",
                    )
                )
                continue

            class_exact = self._class_aliases.get(norm)
            if class_exact is not None:
                typed.append(
                    TypedSpanRecord(
                        span=span,
                        functional_type=SpanFunctionalType.CLASS_CANDIDATE,
                        literal_value=None,
                        typing_reason="exact_class_alias_match",
                        direct_match=class_exact,
                    )
                )
                continue

            prop_exact = self._property_aliases.get(norm)
            if prop_exact is not None:
                typed.append(
                    TypedSpanRecord(
                        span=span,
                        functional_type=SpanFunctionalType.PROPERTY_CANDIDATE,
                        literal_value=None,
                        typing_reason="exact_property_alias_match",
                        direct_match=prop_exact,
                    )
                )
                continue

            named_individual_exact = self._named_individual_aliases.get(norm)
            if named_individual_exact is not None:
                typed.append(
                    TypedSpanRecord(
                        span=span,
                        functional_type=SpanFunctionalType.NAMED_INDIVIDUAL_CANDIDATE,
                        literal_value=None,
                        typing_reason="exact_named_individual_alias_match",
                        direct_match=named_individual_exact,
                    )
                )
                continue

            lemma = normalize_and_lemmatize_text(text) or norm
            if lemma and lemma != norm:
                class_lemma = self._class_aliases.get(lemma)
                if class_lemma is not None:
                    typed.append(
                        TypedSpanRecord(
                            span=span,
                            functional_type=SpanFunctionalType.CLASS_CANDIDATE,
                            literal_value=None,
                            typing_reason="lemma_class_alias_match",
                            direct_match=class_lemma,
                        )
                    )
                    continue
                prop_lemma = self._property_aliases.get(lemma)
                if prop_lemma is not None:
                    typed.append(
                        TypedSpanRecord(
                            span=span,
                            functional_type=SpanFunctionalType.PROPERTY_CANDIDATE,
                            literal_value=None,
                            typing_reason="lemma_property_alias_match",
                            direct_match=prop_lemma,
                        )
                    )
                    continue
                named_lemma = self._named_individual_aliases.get(lemma)
                if named_lemma is not None:
                    typed.append(
                        TypedSpanRecord(
                            span=span,
                            functional_type=SpanFunctionalType.NAMED_INDIVIDUAL_CANDIDATE,
                            literal_value=None,
                            typing_reason="lemma_named_individual_alias_match",
                            direct_match=named_lemma,
                        )
                    )
                    continue

            if any(p.search(norm) for p in NEGATION_PROPERTY_PATTERNS):
                typed.append(
                    TypedSpanRecord(
                        span=span,
                        functional_type=SpanFunctionalType.PROPERTY_CANDIDATE,
                        literal_value=None,
                        typing_reason="negation_pattern_match",
                        direct_match=None,
                    )
                )
                continue

            typed.append(
                TypedSpanRecord(
                    span=span,
                    functional_type=SpanFunctionalType.INSTANCE_CANDIDATE,
                    literal_value=None,
                    typing_reason="default_instance",
                )
            )
        return typed

    def lookup_exact(self, *, text: str, functional_type: SpanFunctionalType) -> dict[str, Any] | None:
        norm = normalize_text(text)
        if functional_type == SpanFunctionalType.CLASS_CANDIDATE:
            return self._class_aliases.get(norm)
        if functional_type == SpanFunctionalType.PROPERTY_CANDIDATE:
            return self._property_aliases.get(norm)
        if functional_type == SpanFunctionalType.NAMED_INDIVIDUAL_CANDIDATE:
            return self._named_individual_aliases.get(norm)
        return None

    @staticmethod
    def apply_chroma_candidate_typing(candidate: dict[str, Any]) -> dict[str, Any]:
        """
        When Chroma metadata marks a hit as ``named_individual``, treat it as a filter value
        (not an anchor). Applies to female/male/Positive/Negative-style literals.
        OWL-verified types take priority over Chroma metadata when they conflict.
        """
        row = verify_chroma_candidate_type(dict(candidate))
        chroma_type = _chroma_type_from_candidate(row)
        if chroma_type == "filter_value":
            row["operational_type"] = "filter_value"
            row["role"] = "filter_value"
            row["type_functional"] = "filter_value"
        elif chroma_type == "named_individual":
            row["operational_type"] = "named_individual"
            row["role"] = "filter_value"
            row["type_functional"] = "named_individual"
        return row

    def span_is_exact_class_alias_for_uri(self, normalized_span: str, uri: str) -> bool:
        """
        True when ``normalized_span`` is among labels/aliases in kg_dictionary.jsonl for class ``uri``.
        Used to accept high-confidence class matches without cross-encoder scoring when Chroma's
        top hit agrees with the lexicon (covers duplicate-key collisions in the global alias map).
        """
        norm = normalize_text(normalized_span or "")
        uri_key = str(uri or "").strip()
        if not norm or not uri_key:
            return False
        aliases = self._class_uri_aliases.get(uri_key)
        if aliases and norm in aliases:
            return True
        hit = self._class_aliases.get(norm)
        return bool(hit and str(hit.get("uri", "")).strip() == uri_key)

    @staticmethod
    def _extract_literal_value(text: str) -> str | None:
        iso = _ISO_DATE_RE.search(text)
        if iso:
            return iso.group(0)
        dm = DATE_EN.search(text)
        if dm:
            return english_date_match_to_iso(dm)
        num = _DIGIT_RE.search(text)
        if num:
            return num.group(0)
        return normalize_text(text) or None

    @staticmethod
    def _is_pure_literal_constraint(*, text: str, normalized: str) -> bool:
        norm = (normalized or "").strip()
        if not norm:
            return False
        # Keep streets/locations as entity-bearing spans, not literals.
        if _STREET_WITH_NAME_RE.search(text):
            return False
        if _BARE_NUMERIC_RE.fullmatch(norm):
            return True
        if _ISO_DATE_RE.search(norm) or DATE_EN.search(norm):
            return True
        for pattern in ADDRESS_ATTR:
            if pattern.fullmatch(norm):
                return True
        return False
