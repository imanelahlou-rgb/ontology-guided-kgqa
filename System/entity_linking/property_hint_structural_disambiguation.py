"""Resolve CE-ambiguous instance/class spans using concrete RDF edges for property hints."""

from __future__ import annotations

from typing import Any

from rdflib import Graph, URIRef


def candidate_has_outgoing_property_edge(graph: Graph, candidate_uri: str, property_uri: str) -> bool:
    """True iff the graph contains at least one triple (C, P, ?o) with exact P match."""
    subj = URIRef(str(candidate_uri).strip())
    pred = URIRef(str(property_uri).strip())
    if not str(subj) or not str(pred):
        return False
    for _o in graph.objects(subj, pred):
        return True
    return False


def _instance_or_class_row(row: dict[str, Any], functional_type: str | None) -> bool:
    ftype = str(functional_type or "").strip().lower()
    if ftype in {"instance", "class"}:
        return True
    types_raw = row.get("types") or []
    if isinstance(types_raw, str):
        types_raw = [types_raw]
    lowered = {str(t).strip().lower() for t in types_raw if str(t).strip()}
    if "property" in lowered and not (lowered & {"instance", "class", "individual"}):
        return False
    return bool(lowered & {"instance", "class", "individual", "owl_class", "rdfs_class"})


def _tie_band_rows(
    reranked: list[dict[str, Any]],
    *,
    top1_score: float,
    ambiguity_margin_threshold: float,
) -> list[dict[str, Any]]:
    """Rows whose final_score is within the ambiguity margin of the top score (near-tie band)."""
    band: list[dict[str, Any]] = []
    for row in reranked:
        score = float(row.get("final_score", float("-inf")))
        if top1_score - score <= float(ambiguity_margin_threshold) + 1e-9:
            band.append(row)
    return band


def compute_tie_band_candidates(
    reranked: list[dict[str, Any]],
    *,
    top1_score: float,
    ambiguity_margin_threshold: float,
) -> list[dict[str, Any]]:
    """Public alias for tie-band extraction (diagnostics / reranker)."""
    return _tie_band_rows(
        reranked,
        top1_score=top1_score,
        ambiguity_margin_threshold=ambiguity_margin_threshold,
    )


def resolve_ambiguous_anchor_with_property_hint(
    *,
    reranked: list[dict[str, Any]],
    graph: Graph,
    validated_property_hint_uris: list[str],
    ambiguity_margin_threshold: float,
    functional_type: str | None,
) -> dict[str, Any]:
    """
    When CE marks a span ambiguous, use outgoing property edges on candidates to break ties.

    Returns a dict with:
      - status: "no_op" | "validated"
      - validated_candidates_for_kg: non-empty only when status == "validated"
      - trace: serializable diagnostics
    """
    empty: dict[str, Any] = {
        "status": "no_op",
        "validated_candidates_for_kg": [],
        "trace": {
            "applied": False,
            "reason": "preconditions_not_met",
        },
    }

    if not reranked or not validated_property_hint_uris or graph is None:
        return empty

    hints = [str(h).strip() for h in validated_property_hint_uris if str(h).strip()]
    if not hints:
        return empty

    top1_score = float(reranked[0].get("final_score", float("-inf")))
    tie_band = _tie_band_rows(
        reranked,
        top1_score=top1_score,
        ambiguity_margin_threshold=ambiguity_margin_threshold,
    )
    tie_band = [r for r in tie_band if _instance_or_class_row(r, functional_type)]
    if len(tie_band) < 2:
        return {
            "status": "no_op",
            "validated_candidates_for_kg": [],
            "trace": {
                "applied": False,
                "reason": "tie_band_smaller_than_two",
                "tie_band_size": len(tie_band),
            },
        }

    supported: list[dict[str, Any]] = []
    support_by_uri: dict[str, list[str]] = {}
    for row in tie_band:
        uri = str(row.get("uri", "")).strip()
        if not uri:
            continue
        matched_props: list[str] = []
        for p in hints:
            if candidate_has_outgoing_property_edge(graph, uri, p):
                matched_props.append(p)
        if matched_props:
            supported.append(dict(row))
            support_by_uri[uri] = matched_props

    trace: dict[str, Any] = {
        "applied": False,
        "property_hints_checked": hints,
        "tie_band_uris": [str(r.get("uri", "")).strip() for r in tie_band],
        "supported_uris": list(support_by_uri.keys()),
        "support_by_uri": support_by_uri,
    }

    if not supported:
        return {
            "status": "no_op",
            "validated_candidates_for_kg": [],
            "trace": {**trace, "reason": "no_candidate_has_hint_edge"},
        }

    supported.sort(key=lambda r: str(r.get("uri", "")))
    trace["applied"] = True
    trace["reason"] = (
        "multiple_structurally_supported_candidates"
        if len(supported) > 1
        else "single_structurally_supported_candidate"
    )
    trace["deterministic_order"] = "sorted_uri_ascending"

    return {
        "status": "validated",
        "validated_candidates_for_kg": [dict(r) for r in supported],
        "trace": trace,
        "decision_reason": "property_hint_structural_tiebreak",
    }
