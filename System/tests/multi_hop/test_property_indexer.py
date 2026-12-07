from __future__ import annotations

import rdflib
from rdflib.namespace import RDFS, SKOS

from multi_hop.property_indexer import build_property_index_text


def test_build_property_index_text_full_fields() -> None:
    graph = rdflib.Graph()
    prop = rdflib.URIRef("http://example.org/manifestationOf")
    domain = rdflib.URIRef("http://example.org/PersonHealthStateCovid")
    range_uri = rdflib.URIRef("http://example.org/HealthCondition")
    graph.add((prop, RDFS.label, rdflib.Literal("is a manifestation of")))
    graph.add((prop, RDFS.comment, rdflib.Literal("relation between state and condition")))
    graph.add((prop, RDFS.domain, domain))
    graph.add((domain, RDFS.label, rdflib.Literal("PersonHealthStateCovid")))
    graph.add((prop, RDFS.range, range_uri))
    graph.add((range_uri, RDFS.label, rdflib.Literal("HealthCondition")))
    graph.add((prop, SKOS.altLabel, rdflib.Literal("manifests")))
    graph.add((prop, SKOS.altLabel, rdflib.Literal("expresses")))

    text = build_property_index_text(prop, graph)
    assert text == (
        "is a manifestation of. relation between state and condition. "
        "applies to: PersonHealthStateCovid. value type: HealthCondition. "
        "also known as: manifests, expresses"
    )


def test_build_property_index_text_label_fallback() -> None:
    graph = rdflib.Graph()
    prop = rdflib.URIRef("http://example.org/hasPostalCode")
    text = build_property_index_text(prop, graph)
    assert text == "has postal code"
