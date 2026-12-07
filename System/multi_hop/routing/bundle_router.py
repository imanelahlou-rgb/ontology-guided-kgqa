"""Thin adapter that exposes per-question bundle routing to the multi-hop pipeline."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from kgqa_decomposer.routing.router import Router
from kgqa_decomposer.schema_bundles.registry import BundleRegistry
from reification_registry import attach_active_reification_patterns

# Bundles required for Person -> household -> address -> city traversal
_CITY_HOUSEHOLD_BUNDLES = ("household_membership", "address")


@lru_cache(maxsize=1)
def _get_router(bundles_path: str) -> Router:
    return Router(bundles_path=bundles_path)


@lru_cache(maxsize=1)
def _get_registry(bundles_path: str) -> BundleRegistry:
    p = Path(bundles_path)
    if not p.is_file():
        raise FileNotFoundError(
            f"bundles.json not found at resolved path: {p.resolve()}. "
            f"Refusing to fall back to canonical bundles."
        )
    return BundleRegistry(str(p))


@lru_cache(maxsize=4)
def _known_city_tokens(bundles_path: str) -> frozenset[str]:
    """City surface forms and local names from the address bundle named_individuals."""
    path = Path(bundles_path)
    if not path.is_file():
        return frozenset()
    try:
        bundles = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return frozenset()
    tokens: set[str] = set()
    for bundle in bundles:
        if bundle.get("name") != "address":
            continue
        for individual in bundle.get("named_individuals") or []:
            text = str(individual).strip()
            if not text:
                continue
            if "#" in text:
                local = text.rsplit("#", 1)[-1]
            elif "/" in text:
                local = text.rsplit("/", 1)[-1]
            else:
                local = text.split(":")[-1] if ":" in text else text
            if local and local.lower() != "morocco":
                tokens.add(local.lower())
        break
    return frozenset(tokens)


def _entity_signals_city(
    linked_entities: list[dict[str, Any]] | None,
    city_tokens: frozenset[str],
) -> bool:
    if not linked_entities or not city_tokens:
        return False
    for entity in linked_entities:
        surface = str(entity.get("surface_form") or entity.get("label") or "").strip().lower()
        if surface and surface in city_tokens:
            return True
        if entity.get("node_type") != "literal":
            continue
        uri = str(entity.get("uri") or "").strip()
        if "COVID#" in uri:
            for token in city_tokens:
                if token in uri.lower():
                    return True
    return False


def _question_signals_city(question: str, city_tokens: frozenset[str]) -> bool:
    if not question or not city_tokens:
        return False
    q = question.lower()
    for token in city_tokens:
        if re.search(rf"\b{re.escape(token)}\b", q):
            return True
    return False


def _inject_city_household_bundles(selected_names: list[str]) -> list[str]:
    names = list(selected_names)
    for bundle_name in _CITY_HOUSEHOLD_BUNDLES:
        if bundle_name not in names:
            names.append(bundle_name)
    return names


def route_question(
    question: str,
    entity_types: list[str],
    bundles_path: str,
    threshold: float = 0.35,
    max_selected: int = 5,
    linked_entities: list[dict[str, Any]] | None = None,
) -> list[dict]:
    """
    Route the full question to a list of bundle dicts. Returns the canonical
    bundle dicts (as in data/bundles.json), not the standalone Bundle objects.
    Each dict has at least keys: name, description, properties (list of {predicate, domain, range}).

    When a known city is detected in linked literals/entities or the question text,
    ``household_membership`` and ``address`` bundles are always included.
    """
    router = _get_router(bundles_path)
    registry = _get_registry(bundles_path)
    selected = router.select_bundles(
        question,
        entity_types,
        threshold=threshold,
        max_selected=max_selected,
    )
    selected_names = list(selected.names)
    city_tokens = _known_city_tokens(bundles_path)
    if _entity_signals_city(linked_entities, city_tokens) or _question_signals_city(
        question, city_tokens
    ):
        selected_names = _inject_city_household_bundles(selected_names)
    bundles = registry.load(selected_names)
    return [bundle.model_dump() for bundle in bundles]


__all__ = ["route_question", "attach_active_reification_patterns"]
