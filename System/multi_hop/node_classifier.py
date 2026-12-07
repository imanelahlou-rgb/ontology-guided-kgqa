"""Node classification utilities for multi-hop retrieval."""

from __future__ import annotations

from typing import Literal

import rdflib
from rdflib.namespace import OWL, RDF, RDFS
from rdflib.term import URIRef

from dictionnaire.kgqa_whitelist import is_person_class_anchor


def classify_node(uri: URIRef, graph: rdflib.Graph) -> Literal["instance", "class", "literal"]:
    """Classify an RDF node as instance, class, or literal.

    Args:
        uri: RDF node to classify.
        graph: RDF graph used to inspect ``rdf:type`` assertions.

    Returns:
        ``"literal"`` if ``uri`` is an ``rdflib.Literal``.
        ``"class"`` if ``rdf:type`` includes ``owl:Class`` or ``rdfs:Class``.
        ``"instance"`` otherwise.

    Raises:
        None.

    I/O side effects:
        None.
    """
    if isinstance(uri, rdflib.Literal):
        return "literal"
    if is_person_class_anchor(str(uri)):
        return "class"
    types = set(graph.objects(uri, RDF.type))
    if OWL.Class in types or RDFS.Class in types:
        return "class"
    return "instance"
