from __future__ import annotations

import rdflib
from rdflib.namespace import OWL, RDF, RDFS

from multi_hop.node_classifier import classify_node


def test_classify_node_literal() -> None:
    graph = rdflib.Graph()
    node = rdflib.Literal("67")
    assert classify_node(node, graph) == "literal"


def test_classify_node_class_owl() -> None:
    graph = rdflib.Graph()
    class_uri = rdflib.URIRef("http://example.org/Person")
    graph.add((class_uri, RDF.type, OWL.Class))
    assert classify_node(class_uri, graph) == "class"


def test_classify_node_class_rdfs() -> None:
    graph = rdflib.Graph()
    class_uri = rdflib.URIRef("http://example.org/City")
    graph.add((class_uri, RDF.type, RDFS.Class))
    assert classify_node(class_uri, graph) == "class"


def test_classify_node_instance_default() -> None:
    graph = rdflib.Graph()
    instance_uri = rdflib.URIRef("http://example.org/Alice")
    graph.add((instance_uri, RDF.type, rdflib.URIRef("http://example.org/Person")))
    assert classify_node(instance_uri, graph) == "instance"
