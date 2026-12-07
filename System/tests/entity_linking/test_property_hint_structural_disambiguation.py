"""Unit tests for property-hint structural disambiguation (Q19-style CE ties)."""

from __future__ import annotations

import pytest
from rdflib import Graph, Literal, URIRef

from entity_linking.property_hint_structural_disambiguation import (
    candidate_has_outgoing_property_edge,
    resolve_ambiguous_anchor_with_property_hint,
)


@pytest.fixture()
def birthdate_uri() -> str:
    return "http://schema.org/birthDate"


def test_candidate_has_outgoing_property_edge(birthdate_uri: str) -> None:
    g = Graph()
    c = URIRef("http://example.org/c1")
    g.add((c, URIRef(birthdate_uri), Literal("2020-01-01")))
    assert candidate_has_outgoing_property_edge(g, str(c), birthdate_uri) is True
    assert candidate_has_outgoing_property_edge(g, "http://example.org/c2", birthdate_uri) is False


def test_resolve_single_structural_winner(birthdate_uri: str) -> None:
    g = Graph()
    c1 = URIRef("http://example.org/c1")
    c2 = URIRef("http://example.org/c2")
    g.add((c1, URIRef(birthdate_uri), URIRef("http://example.org/stamp1")))
    reranked = [
        {"uri": str(c1), "label": "A", "final_score": -2.0, "types": ["instance"], "source": "chroma"},
        {"uri": str(c2), "label": "B", "final_score": -2.0, "types": ["instance"], "source": "chroma"},
    ]
    out = resolve_ambiguous_anchor_with_property_hint(
        reranked=reranked,
        graph=g,
        validated_property_hint_uris=[birthdate_uri],
        ambiguity_margin_threshold=0.04,
        functional_type="instance",
    )
    assert out["status"] == "validated"
    assert len(out["validated_candidates_for_kg"]) == 1
    assert out["validated_candidates_for_kg"][0]["uri"] == str(c1)


def test_resolve_multiple_structural_support_keeps_both(birthdate_uri: str) -> None:
    g = Graph()
    c1 = URIRef("http://example.org/c1")
    c2 = URIRef("http://example.org/c2")
    g.add((c1, URIRef(birthdate_uri), URIRef("http://example.org/stamp1")))
    g.add((c2, URIRef(birthdate_uri), URIRef("http://example.org/stamp2")))
    reranked = [
        {"uri": str(c2), "label": "B", "final_score": -2.0, "types": ["instance"], "source": "chroma"},
        {"uri": str(c1), "label": "A", "final_score": -2.0, "types": ["instance"], "source": "chroma"},
    ]
    out = resolve_ambiguous_anchor_with_property_hint(
        reranked=reranked,
        graph=g,
        validated_property_hint_uris=[birthdate_uri],
        ambiguity_margin_threshold=0.04,
        functional_type="instance",
    )
    assert out["status"] == "validated"
    uris = sorted(row["uri"] for row in out["validated_candidates_for_kg"])
    assert uris == sorted([str(c1), str(c2)])


def test_resolve_no_structural_evidence_returns_no_op(birthdate_uri: str) -> None:
    g = Graph()
    c1 = URIRef("http://example.org/c1")
    c2 = URIRef("http://example.org/c2")
    g.add((c1, URIRef("http://example.org/otherProp"), Literal("x")))
    reranked = [
        {"uri": str(c1), "label": "A", "final_score": -2.0, "types": ["instance"], "source": "chroma"},
        {"uri": str(c2), "label": "B", "final_score": -2.0, "types": ["instance"], "source": "chroma"},
    ]
    out = resolve_ambiguous_anchor_with_property_hint(
        reranked=reranked,
        graph=g,
        validated_property_hint_uris=[birthdate_uri],
        ambiguity_margin_threshold=0.04,
        functional_type="instance",
    )
    assert out["status"] == "no_op"


def test_covid_graph_mehdi_ambiguity_both_support_birthdate(birthdate_uri: str) -> None:
    """Uses packaged covid_inferred.ttl (no Chroma / cross-encoder)."""
    from kg_config import load_kg_graph

    g, _ = load_kg_graph()
    u1 = "http://ontology.eil.utoronto.ca/icity/COVID#person_mehdi_mouline"
    u2 = "http://ontology.eil.utoronto.ca/icity/Person/person_mehdi_mouline_2"
    reranked = [
        {"uri": u1, "label": "Mehdi Mouline", "final_score": -2.23, "types": ["instance"], "source": "chroma"},
        {"uri": u2, "label": "Mehdi Mouline", "final_score": -2.23, "types": ["instance"], "source": "chroma"},
    ]
    out = resolve_ambiguous_anchor_with_property_hint(
        reranked=reranked,
        graph=g,
        validated_property_hint_uris=[birthdate_uri],
        ambiguity_margin_threshold=0.04,
        functional_type="instance",
    )
    assert out["status"] == "validated"
    uris = {row["uri"] for row in out["validated_candidates_for_kg"]}
    assert uris == {u1, u2}
