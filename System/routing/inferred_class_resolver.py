"""Resolve inferred-class membership questions to a single rdf:type class URI."""

from __future__ import annotations

import re
from typing import Final

from dictionnaire.kgqa_whitelist import INFERRED_CLASSES, uri_local_name
from question_type_detector import (
    _CHAINING_PATTERN,
    _COUNT_PATTERN,
    _TEMPORAL_REIFICATION_PATTERN,
)

_COVID_NS = "http://ontology.eil.utoronto.ca/icity/COVID#"

# Longest phrases first so "vaccinated super spreader" wins over "vaccinated".
_KEYWORD_TO_LOCAL: Final[tuple[tuple[str, str], ...]] = (
    ("vaccinated super spreader", "VaccinatedSuperSpreader"),
    ("vaccinated super-spreader", "VaccinatedSuperSpreader"),
    ("breakthrough infection", "BreakThroughInfectionPerson"),
    ("super spreader", "SuperSpreader"),
    ("super-spreader", "SuperSpreader"),
    ("superspreader", "SuperSpreader"),
    ("at risk", "PersonAtRisk"),
    ("vaccinated", "VaccinatedPerson"),
    ("vaccination", "VaccinatedPerson"),
    ("breakthrough", "BreakThroughInfectionPerson"),
    ("resistant", "ResistantPerson"),
    ("senior", "SeniorPerson"),
    ("elderly", "SeniorPerson"),
    ("infected", "InfectedState"),
    ("recovered", "RecoveredState"),
)

_DETAIL_EXCLUSION_PATTERNS: Final = (
    _TEMPORAL_REIFICATION_PATTERN,
    _CHAINING_PATTERN,
    re.compile(r"\bwhich\s+vaccine\b", re.IGNORECASE),
    re.compile(r"\bwhat\s+date\b", re.IGNORECASE),
    re.compile(r"\bhow\s+many\s+doses?\b", re.IGNORECASE),
    re.compile(r"\bwhen\s+(?:was|did)\b", re.IGNORECASE),
    re.compile(r"\bat\s+what\s+date\b", re.IGNORECASE),
)

_MEMBERSHIP_SHELL: Final = re.compile(
    r"^\s*(?:is|was|are|were|does|did)\s+",
    re.IGNORECASE,
)
_QUALIFY_AS: Final = re.compile(r"\bqualify\s+as\b", re.IGNORECASE)
_A_AN: Final = re.compile(r"\b(?:a|an)\s+", re.IGNORECASE)
_WHICH_WHAT_PRODUCT: Final = re.compile(
    r"^\s*(?:which|what)\s+.+\b(?:vaccine|product|dose|shot)\b",
    re.IGNORECASE,
)


def _uri_for_local(local_name: str) -> str | None:
    for uri in INFERRED_CLASSES:
        if uri_local_name(uri) == local_name:
            return uri
    if local_name in {
        ln for _, ln in _KEYWORD_TO_LOCAL
    } or local_name in {uri_local_name(u) for u in INFERRED_CLASSES}:
        candidate = f"{_COVID_NS}{local_name}"
        if candidate in INFERRED_CLASSES:
            return candidate
    return None


def _keyword_to_uri_map() -> dict[str, str]:
    mapping: dict[str, str] = {}
    for phrase, local in _KEYWORD_TO_LOCAL:
        uri = _uri_for_local(local)
        if uri:
            mapping[phrase] = uri
    for uri in INFERRED_CLASSES:
        local = uri_local_name(uri)
        if local and local not in mapping.values():
            mapping[local.lower()] = uri
            spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", local).lower()
            mapping.setdefault(spaced, uri)
    return mapping


_KEYWORD_URI_MAP: Final = _keyword_to_uri_map()


def _is_detail_seeking(question: str) -> bool:
    text = (question or "").strip()
    if not text:
        return True
    if _WHICH_WHAT_PRODUCT.search(text):
        return True
    return any(p.search(text) for p in _DETAIL_EXCLUSION_PATTERNS)


def _has_membership_intent(question: str) -> bool:
    text = (question or "").strip()
    if not text:
        return False
    if _COUNT_PATTERN.search(text):
        return True
    if not _MEMBERSHIP_SHELL.search(text):
        return False
    if _QUALIFY_AS.search(text):
        return True
    if _A_AN.search(text):
        return True
    lowered = text.lower()
    for phrase, _local in _KEYWORD_TO_LOCAL:
        if phrase in lowered:
            return True
    for uri in INFERRED_CLASSES:
        local = uri_local_name(uri)
        if local and local.lower() in lowered:
            return True
        spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", local).lower()
        if spaced in lowered:
            return True
    return False


def _match_inferred_class_keyword(question: str) -> str | None:
    lowered = (question or "").lower()
    for phrase, uri in sorted(
        _KEYWORD_URI_MAP.items(), key=lambda item: len(item[0]), reverse=True
    ):
        if " " in phrase or "-" in phrase:
            if phrase in lowered:
                return uri
        elif re.search(rf"\b{re.escape(phrase)}\b", lowered):
            return uri
    return None


def resolve_inferred_class_membership(
    question: str,
    matched_keywords: list[str] | None = None,
    linked_entities: list[dict] | None = None,
) -> tuple[bool, str | None]:
    """
    Returns (is_membership_question, inferred_class_uri).
    inferred_class_uri is None when the question is not a membership
    question (e.g. it asks for a date, a product, an address, or any
    other property-chain detail), even if a bundle keyword matched.
    """
    del linked_entities  # reserved for future entity-aware disambiguation

    text = (question or "").strip()
    if not text:
        return False, None

    if _is_detail_seeking(text):
        return False, None

    if not _has_membership_intent(text):
        return False, None

    class_uri = _match_inferred_class_keyword(text)
    if class_uri is None and matched_keywords:
        for kw in matched_keywords:
            kw_lower = str(kw).strip().lower()
            if kw_lower in _KEYWORD_URI_MAP:
                class_uri = _KEYWORD_URI_MAP[kw_lower]
                break

    if class_uri is None:
        return False, None

    return True, class_uri
