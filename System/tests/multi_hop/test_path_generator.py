from __future__ import annotations

import rdflib

from multi_hop.path_generator import generate_paths


def test_generate_paths_deterministic_tail_selection() -> None:
    graph = rdflib.Graph()
    a = rdflib.URIRef("http://example.org/A")
    p_out = rdflib.URIRef("http://example.org/locatedIn")
    p_in = rdflib.URIRef("http://example.org/isHomeOf")
    b = rdflib.URIRef("http://example.org/B")
    c = rdflib.URIRef("http://example.org/C")
    z = rdflib.URIRef("http://example.org/Z")
    graph.add((a, p_out, c))
    graph.add((a, p_out, b))
    graph.add((z, p_in, a))
    graph.add((b, p_in, a))

    top_properties = [
        {"prop_uri": str(p_out), "direction": "outgoing", "score": 0.9},
        {"prop_uri": str(p_in), "direction": "incoming", "score": 0.8},
    ]
    paths = generate_paths(graph, a, top_properties)
    assert len(paths) == 2
    assert str(paths[0].tail) == "http://example.org/B"
    assert str(paths[1].tail) == "http://example.org/B"
