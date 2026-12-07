#!/usr/bin/env python3
"""
Merge KG altLabels with LLM-generated aliases into a unified lemmatized JSONL dictionary.

This script reads entities from System/dictionnaire/kg_enriched.jsonl, enriches each entity
with rdfs:label/rdfs:comment/skos:altLabel data from Application/ontology/covidapplication.ttl,
normalizes and lemmatizes alias surfaces, applies quality filtering only to LLM aliases,
deduplicates by normalized surface, writes System/dictionnaire/kg_enriched_merged.jsonl, and
prints summary + validation checks.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from rdflib import Graph, Literal, RDFS, URIRef
from rdflib.namespace import SKOS
from tqdm import tqdm

from dictionnaire.lemmatization_shared import lemmatize_normalized_text
from dictionnaire.shared_normalize import normalize_text


QSTOP = {
    "how",
    "many",
    "much",
    "what",
    "which",
    "who",
    "whom",
    "whose",
    "where",
    "when",
    "why",
    "does",
    "do",
    "did",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "has",
    "have",
    "had",
    "can",
    "could",
    "will",
    "would",
    "should",
    "shall",
    "may",
    "might",
    "must",
    "the",
    "a",
    "an",
    "of",
    "for",
    "to",
    "from",
    "in",
    "on",
    "at",
    "by",
    "with",
    "as",
    "or",
    "and",
    "but",
    "not",
    "no",
    "any",
    "some",
    "this",
    "that",
    "these",
    "those",
    "than",
    "then",
    "so",
    "such",
    "if",
    "it",
    "its",
    "her",
    "his",
    "him",
    "she",
    "he",
    "they",
    "them",
    "their",
    "there",
    "here",
    "also",
    "ie",
    "eg",
    "given",
    "using",
    "based",
}

_GENERIC_SINGLE_TOKENS = {
    "has",
    "is",
    "with",
    "and",
    "or",
    "the",
    "a",
    "an",
    "of",
    "for",
    "state",
    "activity",
    "event",
    "person",
    "thing",
    "ontology",
    "time",
    "date",
    "instant",
    "duration",
    "description",
    "value",
    "base",
    "unit",
    "next",
    "first",
    "last",
    "result",
    "outcome",
    "case",
    "cases",
    "literal",
    "precondition",
    "general",
    "manifestation",
    "finding",
    "effect",
    "adverse",
    "free",
    "skin",
    "body",
    "non",
    "other",
    "less",
    "most",
    "common",
    "severe",
    "eight",
    "terminal",
    "beginning",
    "sex",
    "family",
    "covid",
    "test",
    "infection",
    "infected",
    "recovered",
    "recovery",
    "symptom",
    "symptomatic",
    "asymptomatic",
    "vaccine",
    "vaccinated",
    "vaccination",
    "shot",
    "spreader",
    "super",
    "contact",
    "resistant",
    "senior",
    "respiratory",
    "health",
    "death",
    "morocco",
    "positive",
    "negative",
    "risk",
    "breakthrough",
    "without",
    "target",
    "individual",
    "someone",
    "anyone",
    "everyone",
    "people",
    "everybody",
    "non-infected",
    "both",
    "exist",
    "exists",
    "existing",
    "experienced",
    "experience",
    "individuals",
    "currently",
    "different",
    "distinct",
    "unique",
    "various",
    "several",
    "considered",
    "classified",
    "identified",
    "associated",
    "located",
    "linked",
    "reachable",
    "accessible",
    "true",
    "false",
    "recorded",
}

_BOUNDARY_POLLUTANTS = {
    "me",
    "tell",
    "show",
    "list",
    "give",
    "find",
    "name",
    "report",
    "exist",
    "exists",
    "existing",
    "experienced",
    "experience",
    "currently",
    "classify",
    "classified",
    "classification",
    "identify",
    "identified",
    "identification",
    "consider",
    "considered",
    "consideration",
    "associate",
    "associated",
    "association",
    "linked",
    "link",
    "located",
    "locate",
    "location",
    "reach",
    "reachable",
    "reached",
    "perform",
    "performed",
    "performing",
    "performance",
    "conduct",
    "conducted",
    "conducting",
    "showing",
    "shown",
    "demonstrate",
    "demonstrated",
    "record",
    "records",
    "recorded",
    "true",
    "false",
    "both",
    "individuals",
    "count",
    "number",
    "amount",
    "total",
    "sum",
    "different",
    "distinct",
    "unique",
    "various",
    "several",
}

_TRUNCATED_SUFFIXES = ()
_KNOWN_TRUNCATED_WORDS = {"mohamme"}

_QUERY_PATTERNS = [
    r"^how many\b",
    r"^number of\b",
    r"^count of\b",
    r"^total\b",
    r"^list of\b",
    r"^classified as\b",
    r"\bcount$",
    r"^recorded\b",
    r"^at least\b",
    r"^less than\b",
    r"^more than\b",
    r"^greater than\b",
    r"^smaller than\b",
    r"^between\b",
    r"\b\d+\b",
]
_QUERY_RE = re.compile("|".join(_QUERY_PATTERNS), re.IGNORECASE)

_PURE_ID = re.compile(r"^\d+$")
_ALNUM_ID = re.compile(r"^[A-Za-z]{1,5}\d+$")
_ONLY_PUNCT = re.compile(r"^[^\w]+$")
_HAS_LETTER = re.compile(r"[A-Za-z]")
_WHITESPACE_RE = re.compile(r"\s+")
_HAS_DIGIT = re.compile(r"\d")
_DATE_8_RE = re.compile(r"\b\d{8}\b")
_YEAR_20_RE = re.compile(r"\b20\d{2}\b")
_UNDERSCORE_ID_RE = re.compile(r"_\d{3,}\b")

_INSTANCE_HEAD_NOUNS = {
    "record",
    "case",
    "entry",
    "patient",
    "person",
    "individual",
    "instance",
    "sample",
    "observation",
    "event",
    "state",
}
_INSTANCE_MARKERS = {
    "this",
    "that",
    "these",
    "those",
    "my",
    "your",
    "his",
    "her",
    "their",
    "our",
    "current",
    "specific",
    "particular",
    "certain",
    "today",
    "yesterday",
}

_SCHEMA_CONCEPTUAL_ALLOWLIST = {
    "infected person",
    "breakthrough infection person",
    "super spreader",
    "high transmission person",
    "contact person",
    "vaccinated person",
    "infected people",
    "health record",
    "infection record",
    "recovered state",
    "infected state",
    "non infected state",
    "asymptomatic infection",
    "symptomatic infection",
}
_SCHEMA_CONCEPTUAL_KEYWORDS = {
    "infected",
    "infection",
    "breakthrough",
    "super",
    "spreader",
    "transmission",
    "contact",
    "vaccinated",
    "vaccination",
    "health",
    "record",
    "recovered",
    "state",
    "asymptomatic",
    "symptomatic",
}
_SUSPICIOUS_CONTEXT_WORDS = {"state", "person", "manifestation", "household", "address", "record"}
_KG_FIRST_NAMES = {
    "adam",
    "amina",
    "hana",
    "hassan",
    "imane",
    "jalal",
    "layla",
    "mehdi",
    "nadia",
    "nora",
    "omar",
    "rachid",
    "reda",
    "salma",
    "samira",
    "soukaina",
    "tarik",
    "youssef",
    "zineb",
}
_KG_SURNAMES = {
    "amrani",
    "benjelloun",
    "bensaid",
    "berrada",
    "chami",
    "chraibi",
    "el",
    "fassi",
    "filali",
    "idrissi",
    "lahlou",
    "mouline",
    "qadiri",
    "rais",
    "slaoui",
    "tazi",
    "zerhouni",
}


def preprocess(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"[^\w\s'-]", " ", text)
    out = [tok for tok in lemmatize_normalized_text(text).split() if tok]
    out = [tok for tok in out if len(tok) > 1 and not tok.isdigit() and tok not in QSTOP]
    return out


def _has_bad_boundary_token(s: str) -> bool:
    """Reject n-grams that START or END with pure pollutant boundary tokens."""
    tokens = s.split()
    if not tokens:
        return False
    if len(tokens) == 1:
        return False
    first = tokens[0].lower()
    last = tokens[-1].lower()
    return first in _BOUNDARY_POLLUTANTS or last in _BOUNDARY_POLLUTANTS


def _has_truncated_word(s: str) -> bool:
    """Return True only if alias contains a clearly truncated known word."""
    for tok in s.split():
        tok_l = tok.lower().strip("'-")
        if tok_l in _KNOWN_TRUNCATED_WORDS:
            return True
    return False


def is_clean_alias(alias: str) -> tuple[bool, str]:
    s = (alias or "").strip()
    if not s:
        return (False, "empty")
    if len(s) < 3:
        return (False, "too_short")
    if _PURE_ID.match(s):
        return (False, "pure_id")
    if _ALNUM_ID.match(s):
        return (False, "alphanum_id")
    if _ONLY_PUNCT.match(s):
        return (False, "only_punct")
    if not _HAS_LETTER.search(s):
        return (False, "no_letter")
    if _QUERY_RE.search(s):
        return (False, "query_phrase")
    tokens = s.split()
    if len(tokens) >= 3 and all(len(t) <= 1 or t.isdigit() for t in tokens):
        return (False, "spaced_out_label")
    # NOTE: generic single token rejection disabled for the merger.
    # In enrich_aliases.py this rule filters dataset question
    # fragments, but in this dictionary merger context, single
    # tokens like "activity", "person", "vaccine" are valid
    # LLM-generated aliases for KG entity classes — often the
    # most natural way to refer to them. Filtering them out
    # was causing ~30% loss of useful aliases.
    # if len(tokens) == 1 and s.lower() in _GENERIC_SINGLE_TOKENS:
    #     return (False, "generic_single_token")
    if _has_bad_boundary_token(s):
        return (False, "bad_boundary_token")
    if _has_truncated_word(s):
        return (False, "truncated_word")
    return (True, "ok")


HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge KG altLabels and LLM aliases into a lemmatized JSONL dictionary."
    )
    parser.add_argument(
        "--kg-ttl",
        default="Application/ontology/covidapplication.ttl",
        help="Path to KG Turtle file.",
    )
    parser.add_argument(
        "--llm-jsonl-primary",
        default="System/dictionnaire/kg_enriched_v4.jsonl",
        help="Path to primary LLM-enriched JSONL file.",
    )
    parser.add_argument(
        "--llm-jsonl-fallback",
        default="System/dictionnaire/kg_enriched.jsonl",
        help="Path to fallback JSONL file used for URIs missing in primary.",
    )
    parser.add_argument(
        "--output",
        default="System/dictionnaire/kg_enriched_merged.jsonl",
        help="Path to output merged JSONL file.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process only first N entities.",
    )
    return parser.parse_args()


def resolve_repo_path(raw_path: str) -> Path:
    p = Path(raw_path)
    return p if p.is_absolute() else REPO / p


def load_jsonl_entities(path: Path, limit: int | None) -> list[dict[str, Any]]:
    entities: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entities.append(json.loads(line))
            if limit is not None and len(entities) >= limit:
                break
    return entities


def _clean_text_value(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def normalize_primary_entity(raw: dict[str, Any]) -> dict[str, Any] | None:
    uri = _clean_text_value(raw.get("uri"))
    if not uri:
        return None
    aliases = raw.get("aliases")
    if not isinstance(aliases, list):
        aliases = []
    return {
        "uri": uri,
        "label": _clean_text_value(raw.get("label")),
        "type": raw.get("type"),
        "parent_class_uri": raw.get("parent_class_uri"),
        "aliases": aliases,
        "description": _clean_text_value(raw.get("description")),
    }


def normalize_fallback_entity(raw: dict[str, Any]) -> dict[str, Any] | None:
    uri = _clean_text_value(raw.get("uri"))
    if not uri:
        return None
    aliases = raw.get("aliases")
    if not isinstance(aliases, list):
        aliases = []

    parent_classes = raw.get("parent_classes")
    parent_class_uri = None
    if isinstance(parent_classes, list) and parent_classes:
        parent_class_uri = parent_classes[0]

    best_description = _clean_text_value(raw.get("best_description"))
    description_from_kg = _clean_text_value(raw.get("description_from_kg"))
    description_llm = _clean_text_value(raw.get("description_llm"))
    description = best_description or description_from_kg or description_llm or ""

    return {
        "uri": uri,
        "label": _clean_text_value(raw.get("label")),
        "type": raw.get("uri_type"),
        "parent_class_uri": parent_class_uri,
        "aliases": aliases,
        "description": description,
    }


def load_merged_entities(
    primary_path: Path,
    fallback_path: Path,
    limit: int | None,
) -> tuple[list[dict[str, Any]], int, int, int, int]:
    primary_rows = load_jsonl_entities(primary_path, None)
    fallback_rows = load_jsonl_entities(fallback_path, None)

    merged_by_uri: dict[str, dict[str, Any]] = {}
    source_by_uri: dict[str, str] = {}
    primary_loaded = 0
    fallback_added = 0

    for row in primary_rows:
        normalized = normalize_primary_entity(row)
        if not normalized:
            continue
        uri = normalized["uri"]
        if uri not in merged_by_uri:
            merged_by_uri[uri] = normalized
            source_by_uri[uri] = "primary"
            primary_loaded += 1

    for row in fallback_rows:
        normalized = normalize_fallback_entity(row)
        if not normalized:
            continue
        uri = normalized["uri"]
        if uri in merged_by_uri:
            continue
        merged_by_uri[uri] = normalized
        source_by_uri[uri] = "fallback"
        fallback_added += 1

    entities = list(merged_by_uri.values())
    if limit is not None:
        entities = entities[:limit]

    source_primary = sum(1 for e in entities if source_by_uri.get(e["uri"]) == "primary")
    source_fallback = sum(1 for e in entities if source_by_uri.get(e["uri"]) == "fallback")
    return entities, primary_loaded, fallback_added, source_primary, source_fallback


def build_alias_obj(surface_raw: str, source: str) -> dict[str, str]:
    surface_normalized = normalize_text(surface_raw)
    surface_normalized = re.sub(r"[-_/]+", " ", surface_normalized)
    surface_normalized = _WHITESPACE_RE.sub(" ", surface_normalized).strip()
    lemma_normalized = lemmatize_normalized_text(surface_normalized)
    return {
        "surface_raw": surface_raw,
        "surface_normalized": surface_normalized,
        "lemma_normalized": lemma_normalized,
        "source": source,
    }


def is_instance_like_schema_alias(
    surface_raw: str,
    surface_normalized: str,
    lemma_normalized: str,
    label: str,
    uri: str,
    entity_type: str,
    source: str,
) -> tuple[bool, str]:
    """
    Return (True, reason) when a schema alias looks like a concrete instance mention.
    This function must only be applied to source=llm and type in {class, property}.
    """
    source_l = (source or "").strip().lower()
    entity_type_l = (entity_type or "").strip().lower()
    if source_l != "llm" or entity_type_l not in {"class", "property"}:
        return (False, "")

    alias_raw = (surface_raw or "").strip().lower()
    alias_norm = (surface_normalized or "").strip().lower()
    alias_lemma = (lemma_normalized or "").strip().lower()
    label_norm = normalize_text(label or "")
    label_lemma = lemmatize_normalized_text(label_norm)

    if not alias_norm:
        return (False, "")

    norm_compact = _WHITESPACE_RE.sub(" ", alias_norm).strip()
    if norm_compact in _SCHEMA_CONCEPTUAL_ALLOWLIST:
        return (False, "")

    raw_compact = _WHITESPACE_RE.sub(" ", alias_raw).strip()
    lemma_compact = _WHITESPACE_RE.sub(" ", alias_lemma).strip()
    all_forms = [raw_compact, norm_compact, lemma_compact]
    text_joined = " || ".join(all_forms)

    uri_fragments = [
        "http://",
        "https://",
        "ontology.eil.utoronto.ca",
        "icity/",
        "person/person",
        "person_",
        "household_",
        "family_",
        "record_",
        "manifestation_",
        "state_",
    ]
    for frag in uri_fragments:
        if frag in text_joined:
            return (True, f"uri_or_namespace_fragment:{frag}")
    if _UNDERSCORE_ID_RE.search(text_joined):
        return (True, "underscore_numeric_identifier")

    if _DATE_8_RE.search(text_joined):
        return (True, "contains_8_digit_date")
    if _YEAR_20_RE.search(text_joined):
        return (True, "contains_year_like_token")

    tokens = norm_compact.split()
    token_set = set(tokens)
    has_instance_head = any(tok in _INSTANCE_HEAD_NOUNS for tok in tokens)
    has_number = any(any(ch.isdigit() for ch in tok) for tok in tokens)
    if has_number and token_set.intersection(_SUSPICIOUS_CONTEXT_WORDS):
        return (True, "number_plus_instance_context_word")

    bad_prefixes = (
        "state person ",
        "non infected state of ",
        "infected state of ",
        "health manifestation ",
        "manifestation of ",
        "address of ",
        "household of ",
    )
    for pref in bad_prefixes:
        if norm_compact.startswith(pref) or lemma_compact.startswith(pref):
            return (True, f"instance_state_event_pattern:{pref.strip()}")
    if norm_compact.startswith("recovered state ") and _YEAR_20_RE.search(text_joined):
        return (True, "recovered_state_with_year")

    for i in range(len(tokens) - 1):
        t1, t2 = tokens[i], tokens[i + 1]
        if t1 in _KG_FIRST_NAMES and t2 in _KG_SURNAMES:
            if not token_set.intersection(_SCHEMA_CONCEPTUAL_KEYWORDS):
                return (True, "proper_name_like_alias")

    if has_instance_head:
        # Canonical failure mode: schema label + concrete head noun
        if label_norm and any(
            norm_compact == f"{label_norm} {head}" or norm_compact.startswith(f"{label_norm} {head} ")
            for head in _INSTANCE_HEAD_NOUNS
        ):
            if norm_compact not in _SCHEMA_CONCEPTUAL_ALLOWLIST:
                return (True, "label_plus_instance_head_noun")
        if label_lemma and any(
            lemma_compact == f"{label_lemma} {head}" or lemma_compact.startswith(f"{label_lemma} {head} ")
            for head in _INSTANCE_HEAD_NOUNS
        ):
            if norm_compact not in _SCHEMA_CONCEPTUAL_ALLOWLIST:
                return (True, "label_lemma_plus_instance_head_noun")

    if not has_instance_head:
        return (False, "")

    if label_norm and any(
        norm_compact == f"{label_norm} {head}" or norm_compact.startswith(f"{label_norm} {head} ")
        for head in _INSTANCE_HEAD_NOUNS
    ):
        return (True, "label_plus_instance_head_noun")
    if label_lemma and any(
        lemma_compact == f"{label_lemma} {head}" or lemma_compact.startswith(f"{label_lemma} {head} ")
        for head in _INSTANCE_HEAD_NOUNS
    ):
        return (True, "label_lemma_plus_instance_head_noun")

    if _HAS_DIGIT.search(norm_compact):
        return (True, "instance_head_with_numeric_marker")

    if token_set.intersection(_INSTANCE_MARKERS):
        return (True, "instance_head_with_deictic_marker")

    return (False, "")


def validate_output(
    input_entities: list[dict[str, Any]],
    output_entities: list[dict[str, Any]],
) -> None:
    input_uris = {str(row.get("uri", "")) for row in input_entities}
    output_uris = {str(row.get("uri", "")) for row in output_entities}

    check1 = input_uris.issubset(output_uris)
    check2 = all((row.get("aliases") or []) for row in output_entities)

    required_alias_fields = {"surface_raw", "surface_normalized", "lemma_normalized", "source"}
    check3 = True
    check4 = True
    for row in output_entities:
        for alias in row.get("aliases", []):
            if not required_alias_fields.issubset(alias.keys()):
                check3 = False
            if not str(alias.get("lemma_normalized", "")).strip():
                check4 = False

    print("\nValidation checks")
    print(f"[1] Every input entity present in output: {'PASS' if check1 else 'FAIL'}")
    print(f"[2] Every output entity has at least 1 alias: {'PASS' if check2 else 'FAIL'}")
    print(f"[3] Every alias has all 4 required fields: {'PASS' if check3 else 'FAIL'}")
    print(f"[4] Every lemma_normalized is non-empty: {'PASS' if check4 else 'FAIL'}")


def main() -> None:
    args = parse_args()
    kg_ttl = resolve_repo_path(args.kg_ttl)
    llm_jsonl_primary = resolve_repo_path(args.llm_jsonl_primary)
    llm_jsonl_fallback = resolve_repo_path(args.llm_jsonl_fallback)
    output_path = resolve_repo_path(args.output)

    if not kg_ttl.is_file():
        raise FileNotFoundError(f"KG TTL file not found: {kg_ttl}")
    if not llm_jsonl_primary.is_file():
        raise FileNotFoundError(f"Primary LLM JSONL file not found: {llm_jsonl_primary}")
    if not llm_jsonl_fallback.is_file():
        raise FileNotFoundError(f"Fallback LLM JSONL file not found: {llm_jsonl_fallback}")

    entities, primary_loaded, fallback_added, source_primary, source_fallback = load_merged_entities(
        llm_jsonl_primary,
        llm_jsonl_fallback,
        args.limit,
    )
    print(f"Entities loaded from primary: {primary_loaded}")
    print(f"Entities added from fallback: {fallback_added}")
    print(f"Total entities to process: {len(entities)}")
    graph = Graph()
    graph.parse(kg_ttl, format="turtle")

    output_rows: list[dict[str, Any]] = []
    rejection_path = output_path.parent / "schema_alias_instance_like_rejections.jsonl"
    llm_before_filter_total = 0
    kg_altlabel_before_filter_total = 0
    rejected_reasons_llm: Counter[str] = Counter()
    rejected_reasons_kg_altlabel: Counter[str] = Counter()
    schema_instance_like_rejections_by_reason: Counter[str] = Counter()
    schema_instance_like_rejections: list[dict[str, str]] = []
    suspicious_patterns = {
        "contains_http": re.compile(r"http://|https://", re.IGNORECASE),
        "contains_ontology_eil": re.compile(r"ontology\.eil", re.IGNORECASE),
        "contains_person_person": re.compile(r"person/person", re.IGNORECASE),
        "contains_8_digit_dates": re.compile(r"\b\d{8}\b"),
        "contains_state_person": re.compile(r"\bstate person\b", re.IGNORECASE),
        "contains_household_of": re.compile(r"\bhousehold of\b", re.IGNORECASE),
        "contains_address_of": re.compile(r"\baddress of\b", re.IGNORECASE),
        "contains_manifestation_of": re.compile(r"\bmanifestation of\b", re.IGNORECASE),
    }
    suspicious_remaining: dict[str, list[str]] = {k: [] for k in suspicious_patterns}
    total_aliases_before_filtering = 0
    total_aliases_after = 0
    unique_lemma_counts: list[int] = []
    entities_with_only_label_alias = 0

    for entity in tqdm(entities, desc="Merging entities"):
        uri = str(entity.get("uri", ""))
        subj = URIRef(uri)

        ttl_labels = [str(o) for o in graph.objects(subj, RDFS.label) if isinstance(o, Literal)]
        ttl_comments = [str(o) for o in graph.objects(subj, RDFS.comment) if isinstance(o, Literal)]
        ttl_alt_labels = [str(o) for o in graph.objects(subj, SKOS.altLabel) if isinstance(o, Literal)]

        label = ttl_labels[0] if ttl_labels else str(entity.get("label", ""))
        description_value = ttl_comments[0] if ttl_comments else entity.get("description")
        description = None if description_value is None else str(description_value)

        raw_candidates: list[tuple[str, str]] = [(label, "label")]
        raw_candidates.extend((alt, "kg_altLabel") for alt in ttl_alt_labels if alt and str(alt).strip())
        llm_aliases = [str(a) for a in (entity.get("aliases") or []) if str(a).strip()]
        raw_candidates.extend((alias, "llm") for alias in llm_aliases)
        total_aliases_before_filtering += len(raw_candidates)
        llm_before_filter_total += len(llm_aliases)
        kg_altlabel_before_filter_total += len(ttl_alt_labels)

        dedup_seen_surface: set[str] = set()
        aliases: list[dict[str, str]] = []
        entity_type = str(entity.get("type", ""))

        # We always keep source=label unfiltered.
        # We filter both source=llm and source=kg_altLabel with the same quality rules.
        for raw_surface, source in raw_candidates:
            if source in {"llm", "kg_altLabel"}:
                ok, reason = is_clean_alias(raw_surface)
                if not ok:
                    if source == "llm":
                        rejected_reasons_llm[reason] += 1
                    else:
                        rejected_reasons_kg_altlabel[reason] += 1
                    continue

            alias_obj = build_alias_obj(raw_surface, source)
            surface_norm = alias_obj["surface_normalized"]
            if not surface_norm:
                continue
            if not alias_obj["lemma_normalized"]:
                if source == "label":
                    # Keep labels even when lemmatization drops everything.
                    alias_obj["lemma_normalized"] = surface_norm
                else:
                    if source == "llm":
                        rejected_reasons_llm["empty_lemma_normalized"] += 1
                    elif source == "kg_altLabel":
                        rejected_reasons_kg_altlabel["empty_lemma_normalized"] += 1
                    continue

            should_reject, rejection_reason = is_instance_like_schema_alias(
                surface_raw=alias_obj["surface_raw"],
                surface_normalized=alias_obj["surface_normalized"],
                lemma_normalized=alias_obj["lemma_normalized"],
                label=label,
                uri=uri,
                entity_type=entity_type,
                source=source,
            )
            if should_reject:
                schema_instance_like_rejections_by_reason[rejection_reason] += 1
                schema_instance_like_rejections.append(
                    {
                        "uri": uri,
                        "label": label,
                        "type": entity_type,
                        "source": "llm",
                        "surface_raw": alias_obj["surface_raw"],
                        "surface_normalized": alias_obj["surface_normalized"],
                        "lemma_normalized": alias_obj["lemma_normalized"],
                        "rejection_reason": rejection_reason,
                    }
                )
                continue
            if surface_norm in dedup_seen_surface:
                continue
            dedup_seen_surface.add(surface_norm)
            aliases.append(alias_obj)

        if not aliases:
            aliases = [build_alias_obj(label, "label")]

        label_normalized = lemmatize_normalized_text(normalize_text(label))
        output_row = {
            "uri": uri,
            "label": label,
            "label_normalized": label_normalized,
            "type": entity.get("type"),
            "parent_class_uri": entity.get("parent_class_uri"),
            "description": description,
            "aliases": aliases,
        }
        output_rows.append(output_row)

        total_aliases_after += len(aliases)
        unique_lemmas = {a["lemma_normalized"] for a in aliases}
        unique_lemma_counts.append(len(unique_lemmas))
        if not any(a.get("source") != "label" for a in aliases):
            entities_with_only_label_alias += 1

    for row in output_rows:
        row_type = str(row.get("type", "")).lower()
        if row_type not in {"class", "property"}:
            continue
        row_uri = str(row.get("uri", ""))
        for alias in row.get("aliases", []):
            if str(alias.get("source", "")).lower() != "llm":
                continue
            forms = [
                str(alias.get("surface_raw", "")).lower(),
                str(alias.get("surface_normalized", "")).lower(),
                str(alias.get("lemma_normalized", "")).lower(),
            ]
            joined = " || ".join(forms)
            for key, pattern in suspicious_patterns.items():
                if pattern.search(joined):
                    suspicious_remaining[key].append(
                        f"{alias.get('surface_raw', '')} | uri={row_uri}"
                    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for row in output_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with rejection_path.open("w", encoding="utf-8") as f:
        for row in schema_instance_like_rejections:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    mean_lemmas = statistics.mean(unique_lemma_counts) if unique_lemma_counts else 0.0
    median_lemmas = statistics.median(unique_lemma_counts) if unique_lemma_counts else 0.0
    max_lemmas = max(unique_lemma_counts) if unique_lemma_counts else 0

    print("\nStatistics")
    print(f"Number of entities sourced from primary (v4): {source_primary}")
    print(f"Number of entities sourced from fallback (kg_enriched.jsonl): {source_fallback}")
    print(f"Total entities processed: {len(output_rows)}")
    print(f"Total aliases before filtering: {total_aliases_before_filtering}")
    print(f"Total aliases after filtering and dedup: {total_aliases_after}")
    print(
        "Rejected schema-instance-like LLM aliases count: "
        f"{len(schema_instance_like_rejections)}"
    )
    print("Schema-instance-like rejection counts by reason:")
    if schema_instance_like_rejections_by_reason:
        for reason, count in schema_instance_like_rejections_by_reason.most_common():
            print(f"  - {reason}: {count}")
    else:
        print("  - none")
    print("Top 30 rejected schema-instance-like LLM aliases:")
    if schema_instance_like_rejections:
        for item in schema_instance_like_rejections[:30]:
            print(
                "  - "
                f"{item['surface_raw']} | uri={item['uri']} | "
                f"reason={item['rejection_reason']}"
            )
    else:
        print("  - none")
    print("Remaining suspicious aliases for class/property LLM aliases:")
    for key in (
        "contains_http",
        "contains_ontology_eil",
        "contains_person_person",
        "contains_8_digit_dates",
        "contains_state_person",
        "contains_household_of",
        "contains_address_of",
        "contains_manifestation_of",
    ):
        items = suspicious_remaining[key]
        print(f"  - {key}: {len(items)}")
        for sample in items[:5]:
            print(f"    * {sample}")
    print(f"Total aliases before is_clean_alias filtering (LLM only): {llm_before_filter_total}")
    print(f"Total aliases before is_clean_alias filtering (kg_altLabel only): {kg_altlabel_before_filter_total}")
    print("Total aliases rejected by filtering (LLM), by reason:")
    if rejected_reasons_llm:
        for reason, count in rejected_reasons_llm.most_common():
            print(f"  - {reason}: {count}")
    else:
        print("  - none")
    print("Total aliases rejected by filtering (kg_altLabel), by reason:")
    if rejected_reasons_kg_altlabel:
        for reason, count in rejected_reasons_kg_altlabel.most_common():
            print(f"  - {reason}: {count}")
    else:
        print("  - none")
    print(
        "Distribution of unique lemmas per entity "
        f"(mean, median, max): {mean_lemmas:.2f}, {median_lemmas:.2f}, {max_lemmas}"
    )

    top_entities = sorted(
        (
            (row["uri"], len({a["lemma_normalized"] for a in row["aliases"]}))
            for row in output_rows
        ),
        key=lambda x: x[1],
        reverse=True,
    )[:10]
    print("Top 10 entities with most unique lemmas:")
    for uri, count in top_entities:
        print(f"  - {uri}: {count}")

    print(
        "Number of entities with zero aliases beyond their label: "
        f"{entities_with_only_label_alias}"
    )

    validate_output(entities, output_rows)


if __name__ == "__main__":
    main()
