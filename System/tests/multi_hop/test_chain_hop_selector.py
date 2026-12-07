from __future__ import annotations

import logging
from typing import Any

import rdflib
from rdflib.namespace import RDF

from multi_hop.chain_hop_selector import (
    discover_answer_outgoing_paths,
    is_event_activity_node,
    is_terminal_value,
    select_terminal_hop_path_index,
    supplement_terminal_event_hop,
    try_extend_chain_last_hop,
    validate_chain_direction,
)
from multi_hop.path_generator import GeneratedPath


def _path(direction: str, prop: str, tail: str, ce: float) -> tuple[GeneratedPath, float]:
    head = rdflib.URIRef("http://example.org/A")
    p = rdflib.URIRef(prop)
    t = rdflib.URIRef(tail)
    return GeneratedPath(head=head, property_uri=p, tail=t, direction=direction, bi_encoder_score=ce), ce


def test_terminal_hop_prefers_outgoing_over_incoming() -> None:
    p_in, s_in = _path("incoming", "http://example.org/pIn", "http://example.org/intermediate", 0.9)
    p_out, s_out = _path("outgoing", "http://example.org/pOut", "http://example.org/answer", 0.5)
    generated = [p_in, p_out]
    ce_scores = [s_in, s_out]
    bi_scores = [0.1, 0.1]

    best_idx, overridden = select_terminal_hop_path_index(
        generated, ce_scores, bi_scores, is_terminal_hop=True
    )
    assert overridden is True
    assert generated[best_idx].direction == "outgoing"
    assert str(generated[best_idx].tail).endswith("answer")


def test_terminal_hop_keeps_outgoing_when_ce_already_outgoing() -> None:
    p_out, s_out = _path("outgoing", "http://example.org/pOut", "http://example.org/answer", 0.9)
    p_in, s_in = _path("incoming", "http://example.org/pIn", "http://example.org/intermediate", 0.5)
    generated = [p_out, p_in]
    ce_scores = [s_out, s_in]
    bi_scores = [0.1, 0.1]

    best_idx, overridden = select_terminal_hop_path_index(
        generated, ce_scores, bi_scores, is_terminal_hop=True
    )
    assert overridden is False
    assert generated[best_idx].direction == "outgoing"


def test_non_terminal_hop_does_not_override() -> None:
    p_in, s_in = _path("incoming", "http://example.org/pIn", "http://example.org/intermediate", 0.9)
    p_out, s_out = _path("outgoing", "http://example.org/pOut", "http://example.org/answer", 0.5)
    generated = [p_in, p_out]
    ce_scores = [s_in, s_out]
    bi_scores = [0.1, 0.1]

    best_idx, overridden = select_terminal_hop_path_index(
        generated, ce_scores, bi_scores, is_terminal_hop=False
    )
    assert overridden is False
    assert generated[best_idx].direction == "incoming"


def test_extend_chain_from_contact_person_to_person() -> None:
    graph = rdflib.Graph()
    person = rdflib.URIRef("http://ontology.eil.utoronto.ca/icity/Person#Person1")
    contact = rdflib.URIRef("http://example.org/contact_link_1")
    contact_class = rdflib.URIRef(
        "http://ontology.eil.utoronto.ca/icity/COVID#ContactPerson"
    )
    has_contact_with = rdflib.URIRef(
        "http://ontology.eil.utoronto.ca/icity/COVID#hasContactWith"
    )
    person_type = rdflib.URIRef("http://ontology.eil.utoronto.ca/icity/Person#Person")

    graph.add((contact, RDF.type, contact_class))
    graph.add((person, RDF.type, person_type))
    graph.add((contact, has_contact_with, person))

    def _candidates(_anchor: Any) -> list[dict[str, str]]:
        return [{"prop_uri": str(has_contact_with), "direction": "outgoing"}]

    chain = [
        (
            rdflib.URIRef("http://example.org/p1"),
            rdflib.URIRef("http://example.org/hasContact"),
            contact,
            "outgoing",
        )
    ]
    extended, meta = try_extend_chain_last_hop(graph, chain, _candidates)
    assert meta is not None
    assert len(extended) == 2
    assert str(extended[-1][2]) == str(person)


def test_validate_chain_direction_logs_warnings(caplog) -> None:
    caplog.set_level(logging.WARNING)
    validate_chain_direction(
        [
            {
                "direction": "incoming",
                "tail_uri": "http://ontology.eil.utoronto.ca/icity/COVID#ContactPerson/x",
            }
        ]
    )
    assert any("[ChainValidator]" in rec.message for rec in caplog.records)


def test_is_terminal_value_literal_and_leaf() -> None:
    graph = rdflib.Graph()
    lit = rdflib.Literal("yes")
    leaf = rdflib.URIRef("http://example.org/covid:Positive")
    graph.add((leaf, RDF.type, rdflib.URIRef("http://example.org/NamedIndividual")))
    assert is_terminal_value(lit, graph) is True
    assert is_terminal_value(leaf, graph) is True


def test_discover_answer_outgoing_includes_non_whitelisted_has_result() -> None:
    graph = rdflib.Graph()
    test = rdflib.URIRef("http://ontology.eil.utoronto.ca/icity/COVID#covid_test_visit_00001")
    positive = rdflib.URIRef("http://ontology.eil.utoronto.ca/icity/COVID#Positive")
    has_result = rdflib.URIRef("http://ontology.eil.utoronto.ca/icity/COVID#hasResult")
    covid_test_class = rdflib.URIRef("http://ontology.eil.utoronto.ca/icity/COVID#CovidTest")

    graph.add((test, RDF.type, covid_test_class))
    graph.add((test, has_result, positive))
    graph.add((positive, RDF.type, rdflib.URIRef("http://www.w3.org/2002/07/owl#NamedIndividual")))

    paths = discover_answer_outgoing_paths(graph, test)
    prop_uris = {str(path.property_uri) for path in paths}
    assert str(has_result) in prop_uris
    assert any(str(path.tail).endswith("Positive") for path in paths)


def test_supplement_terminal_event_hop_adds_missing_answer_path() -> None:
    graph = rdflib.Graph()
    anchor = rdflib.URIRef("http://ontology.eil.utoronto.ca/icity/COVID#covid_test_visit_00001")
    positive = rdflib.URIRef("http://ontology.eil.utoronto.ca/icity/COVID#Positive")
    has_result = rdflib.URIRef("http://ontology.eil.utoronto.ca/icity/COVID#hasResult")
    begin_of = rdflib.URIRef("http://ontology.eil.utoronto.ca/icity/Activity/beginOf")
    calendar = rdflib.URIRef("http://ontology.eil.utoronto.ca/icity/COVID#calendar_day_1")
    covid_test_class = rdflib.URIRef("http://ontology.eil.utoronto.ca/icity/COVID#CovidTest")

    graph.add((anchor, RDF.type, covid_test_class))
    graph.add((anchor, has_result, positive))
    graph.add((anchor, begin_of, calendar))

    generated = [
        GeneratedPath(
            head=anchor,
            property_uri=begin_of,
            tail=calendar,
            direction="outgoing",
            bi_encoder_score=0.5,
        )
    ]
    merged = supplement_terminal_event_hop(graph, anchor, generated, is_terminal_hop=True)
    prop_uris = {str(path.property_uri) for path in merged}
    assert str(has_result) in prop_uris


def test_terminal_hop_prefers_named_individual_outgoing_with_graph() -> None:
    graph = rdflib.Graph()
    positive = rdflib.URIRef("http://example.org/Positive")
    calendar = rdflib.URIRef("http://example.org/calendar")
    has_result = rdflib.URIRef("http://example.org/hasResult")
    begin_of = rdflib.URIRef("http://example.org/beginOf")

    graph.add((positive, RDF.type, rdflib.URIRef("http://www.w3.org/2002/07/owl#NamedIndividual")))

    p_begin, s_begin = _path("outgoing", str(begin_of), str(calendar), 0.92)
    p_result, s_result = _path("outgoing", str(has_result), str(positive), 0.91)
    generated = [p_begin, p_result]
    ce_scores = [s_begin, s_result]
    bi_scores = [0.1, 0.1]

    best_idx, overridden = select_terminal_hop_path_index(
        generated, ce_scores, bi_scores, is_terminal_hop=True, graph=graph
    )
    assert overridden is True
    assert str(generated[best_idx].property_uri) == str(has_result)


def test_is_event_activity_node_by_type() -> None:
    graph = rdflib.Graph()
    node = rdflib.URIRef("http://example.org/cp1")
    graph.add(
        (
            node,
            RDF.type,
            rdflib.URIRef("http://ontology.eil.utoronto.ca/icity/COVID#ContactPerson"),
        )
    )
    assert is_event_activity_node(node, graph) is True
