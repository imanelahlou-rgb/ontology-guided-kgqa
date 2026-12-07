from __future__ import annotations

import rdflib
from rdflib.namespace import RDFS

from multi_hop.path_verbalizer import verbalize_chain, verbalize_triple


def test_outgoing_path_order() -> None:
    graph = rdflib.Graph()
    head = rdflib.URIRef("http://example.org/A")
    prop = rdflib.URIRef("http://example.org/locatedIn")
    tail = rdflib.URIRef("http://example.org/B")
    graph.add((head, RDFS.label, rdflib.Literal("University")))
    graph.add((tail, RDFS.label, rdflib.Literal("Cambridge")))
    graph.add((prop, RDFS.label, rdflib.Literal("located in")))
    assert verbalize_triple(head, prop, tail, "outgoing", graph) == "University located in Cambridge"


def test_incoming_path_order() -> None:
    graph = rdflib.Graph()
    head = rdflib.URIRef("http://example.org/A")
    prop = rdflib.URIRef("http://example.org/isAlmaMaterOf")
    tail = rdflib.URIRef("http://example.org/B")
    graph.add((head, RDFS.label, rdflib.Literal("University")))
    graph.add((tail, RDFS.label, rdflib.Literal("Newton")))
    graph.add((prop, RDFS.label, rdflib.Literal("is alma mater of")))
    assert verbalize_triple(head, prop, tail, "incoming", graph) == "Newton is alma mater of University"


def test_literal_tail_and_property_fallback() -> None:
    graph = rdflib.Graph()
    head = rdflib.URIRef("http://example.org/A")
    prop = rdflib.URIRef("http://example.org/hasPostalCode")
    tail = rdflib.Literal("90000")
    graph.add((head, RDFS.label, rdflib.Literal("Address X")))
    assert verbalize_triple(head, prop, tail, "outgoing", graph) == "Address X has postal code 90000"


def test_chain_verbalization_separator() -> None:
    graph = rdflib.Graph()
    u = rdflib.URIRef("http://example.org/U")
    c = rdflib.URIRef("http://example.org/C")
    r = rdflib.URIRef("http://example.org/R")
    p1 = rdflib.URIRef("http://example.org/locatedIn")
    p2 = rdflib.URIRef("http://example.org/traversedBy")
    graph.add((u, RDFS.label, rdflib.Literal("university")))
    graph.add((c, RDFS.label, rdflib.Literal("cambridge")))
    graph.add((r, RDFS.label, rdflib.Literal("river cam")))
    graph.add((p1, RDFS.label, rdflib.Literal("located in")))
    graph.add((p2, RDFS.label, rdflib.Literal("traversed by")))
    text = verbalize_chain(
        retained_chain=[(u, p1, c, "outgoing")],
        candidate_triple=(c, p2, r, "outgoing"),
        graph=graph,
    )
    assert text == "university located in cambridge, then cambridge traversed by river cam"
