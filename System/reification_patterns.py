"""
Bundle-driven Active Reification Patterns for SPARQL prompt injection.

This module is the single source of truth for generating the
"### Active Reification Patterns" block. Pattern content is declared in
``data/bundles.json`` under each bundle's optional ``reification_pattern`` field.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BUNDLES_PATH = _REPO_ROOT / "data" / "bundles.json"

_SECTION_HEADER = "### Active Reification Patterns\n"


@dataclass(frozen=True, slots=True)
class BundleReificationPattern:
    """One reification pattern loaded from a schema bundle."""

    bundle_name: str
    pattern_name: str
    node_class: str
    anchor_property: str
    properties: tuple[str, ...]
    description: str
    sparql_snippet: str


def clear_bundle_cache() -> None:
    """Clear cached bundle loads (for tests)."""
    _load_bundles_by_name.cache_clear()


@lru_cache(maxsize=8)
def _load_bundles_by_name(bundles_path: str) -> dict[str, dict[str, Any]]:
    path = Path(bundles_path)
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(raw, list):
        return {}
    return {
        str(item.get("name", "")).strip(): item
        for item in raw
        if isinstance(item, dict) and str(item.get("name", "")).strip()
    }


def _bundle_predicates(bundle: dict[str, Any]) -> set[str]:
    preds: set[str] = set()
    for prop in bundle.get("properties") or []:
        if isinstance(prop, dict):
            pred = str(prop.get("predicate", "")).strip()
            if pred:
                preds.add(pred)
    return preds


def _normalize_properties(
    bundle: dict[str, Any],
    spec: dict[str, Any],
) -> tuple[str, ...]:
    """Keep only properties declared in the bundle (plus anchor), in bundle order."""
    declared = _bundle_predicates(bundle)
    anchor = str(spec.get("anchor_property", "")).strip()
    raw = spec.get("properties")
    if isinstance(raw, list) and raw:
        ordered = [str(p).strip() for p in raw if str(p).strip()]
    else:
        ordered = []
        anchor_range = ""
        for prop in bundle.get("properties") or []:
            if not isinstance(prop, dict):
                continue
            pred = str(prop.get("predicate", "")).strip()
            domain = str(prop.get("domain", "")).strip()
            if anchor and domain and anchor in declared:
                for p in bundle.get("properties") or []:
                    if isinstance(p, dict) and str(p.get("predicate", "")).strip() == anchor:
                        anchor_range = str(p.get("range", "")).strip()
                        break
            if pred and (domain == anchor_range or pred == anchor):
                ordered.append(pred)
    seen: set[str] = set()
    result: list[str] = []
    if anchor and anchor not in seen:
        seen.add(anchor)
        result.append(anchor)
    for pred in ordered:
        if pred in declared and pred not in seen:
            seen.add(pred)
            result.append(pred)
    return tuple(result)


def _pattern_from_bundle(
    bundle_name: str,
    bundle: dict[str, Any],
) -> BundleReificationPattern | None:
    spec = bundle.get("reification_pattern")
    if not isinstance(spec, dict):
        return None

    pattern_name = (
        str(spec.get("pattern_name", "")).strip()
        or str(spec.get("pattern_id", "")).strip()
    )
    anchor = str(spec.get("anchor_property", "")).strip()
    node_class = str(spec.get("node_class", "")).strip()
    properties = _normalize_properties(bundle, spec)
    sparql_snippet = str(spec.get("sparql_snippet", "")).strip()
    description = (
        str(spec.get("description", "")).strip()
        or str(spec.get("nl_description", "")).strip()
    )

    if not pattern_name or not anchor or not sparql_snippet or not properties:
        return None

    if not description:
        description = (
            f"{pattern_name}: reified node {node_class or '(see bundle)'}; "
            f"anchor {anchor}; properties: {', '.join(properties)}."
        )

    return BundleReificationPattern(
        bundle_name=bundle_name,
        pattern_name=pattern_name,
        node_class=node_class,
        anchor_property=anchor,
        properties=properties,
        description=description,
        sparql_snippet=sparql_snippet,
    )


def get_patterns_for_bundle_names(
    selected_bundle_names: list[str],
    bundles_path: str | Path | None = None,
) -> list[BundleReificationPattern]:
    """
    Return pattern objects for selected bundles that define ``reification_pattern``.

    Preserves router order; deduplicates by ``pattern_name``.
    """
    path = str(bundles_path or DEFAULT_BUNDLES_PATH)
    by_name = _load_bundles_by_name(path)
    patterns: list[BundleReificationPattern] = []
    seen_names: set[str] = set()

    for bundle_name in selected_bundle_names:
        key = str(bundle_name).strip()
        if not key or key not in by_name:
            continue
        pattern = _pattern_from_bundle(key, by_name[key])
        if pattern is None or pattern.pattern_name in seen_names:
            continue
        seen_names.add(pattern.pattern_name)
        patterns.append(pattern)

    return patterns


def format_reification_block(patterns: list[BundleReificationPattern]) -> str:
    """Format pattern objects as the Active Reification Patterns markdown block."""
    if not patterns:
        return ""

    lines = [_SECTION_HEADER]
    for pattern in patterns:
        lines.append(f"**{pattern.pattern_name}** (`{pattern.node_class}`)")
        lines.append(pattern.description)
        lines.append(
            "Properties on the reified node (from bundle): "
            + ", ".join(pattern.properties)
        )
        lines.append("SPARQL traversal snippet:")
        lines.append(f"```sparql\n{pattern.sparql_snippet.strip()}\n```")
        lines.append("")
    return "\n".join(lines)


def build_reification_patterns(
    selected_bundle_names: list[str],
    bundles_path: str | Path | None = None,
) -> str:
    """
    Build the complete Active Reification Patterns text for prompt injection.

    Returns an empty string when no selected bundle defines a pattern.
    Never raises for bundles without ``reification_pattern``.
    """
    patterns = get_patterns_for_bundle_names(
        selected_bundle_names,
        bundles_path=bundles_path,
    )
    return format_reification_block(patterns)


def pattern_names_for_bundles(
    selected_bundle_names: list[str],
    bundles_path: str | Path | None = None,
) -> list[str]:
    """Return pattern_name values for trace metadata (``active_reification_patterns``)."""
    return [
        p.pattern_name
        for p in get_patterns_for_bundle_names(
            selected_bundle_names,
            bundles_path=bundles_path,
        )
    ]
