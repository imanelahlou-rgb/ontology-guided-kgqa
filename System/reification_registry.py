"""Backward-compatible facade over ``reification_patterns`` (bundle-driven patterns)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from reification_patterns import (  # noqa: F401 — re-exported public API
    BundleReificationPattern,
    build_reification_patterns,
    clear_bundle_cache,
    format_reification_block,
    get_patterns_for_bundle_names,
    pattern_names_for_bundles,
)

__all__ = [
    "BundleReificationPattern",
    "ReificationPattern",
    "REIFICATION_REGISTRY",
    "attach_active_reification_patterns",
    "build_reification_patterns",
    "build_reification_section",
    "clear_pattern_lookup_cache",
    "get_patterns_for_bundles",
]


@dataclass(frozen=True, slots=True)
class ReificationPattern:
    """Legacy pattern shape used by older tests and trace adapters."""

    pattern_id: str
    reified_class_uri: str
    subject_property: str
    predicate_property: str
    object_property: str
    sparql_template: str
    nl_description: str
    properties: tuple[str, ...] = ()


# Empty — all production patterns come from bundles.json via reification_patterns.
REIFICATION_REGISTRY: dict[str, ReificationPattern] = {}


def _to_legacy(pattern: BundleReificationPattern) -> ReificationPattern:
    props = pattern.properties
    return ReificationPattern(
        pattern_id=pattern.pattern_name,
        reified_class_uri=pattern.node_class,
        subject_property=pattern.anchor_property,
        predicate_property=props[1] if len(props) > 1 else "",
        object_property=props[-1] if props else "",
        sparql_template=pattern.sparql_snippet,
        nl_description=pattern.description,
        properties=props,
    )


def get_patterns_for_bundles(
    active_bundles: list[str],
    bundles_path: str | None = None,
) -> list[ReificationPattern]:
    """Return legacy pattern objects for the given bundle names."""
    return [
        _to_legacy(p)
        for p in get_patterns_for_bundle_names(active_bundles, bundles_path=bundles_path)
    ]


def build_reification_section(active_patterns: list[ReificationPattern]) -> str:
    """Format legacy pattern objects (prefer ``build_reification_patterns`` for new code)."""
    if not active_patterns:
        return ""
    bundle_patterns = [
        BundleReificationPattern(
            bundle_name="",
            pattern_name=p.pattern_id,
            node_class=p.reified_class_uri,
            anchor_property=p.subject_property,
            properties=p.properties,
            description=p.nl_description,
            sparql_snippet=p.sparql_template,
        )
        for p in active_patterns
    ]
    return format_reification_block(bundle_patterns)


def attach_active_reification_patterns(
    router_output: dict[str, Any],
    bundles_path: str | None = None,
) -> dict[str, Any]:
    """Add ``active_reification_patterns`` (pattern names) from selected bundles."""
    active_bundles = router_output.get("selected_bundles") or []
    if active_bundles is None:
        active_bundles = []
    names = pattern_names_for_bundles(list(active_bundles), bundles_path=bundles_path)
    router_output["active_reification_patterns"] = names
    return router_output


def clear_pattern_lookup_cache() -> None:
    """Clear cached bundle loads (for tests)."""
    clear_bundle_cache()
