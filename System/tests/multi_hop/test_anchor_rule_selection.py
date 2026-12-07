from __future__ import annotations

import rdflib
from rdflib.namespace import OWL, RDF

from multi_hop.pipeline import MultiHopRetrievalPipeline


def _build_pipeline_stub() -> MultiHopRetrievalPipeline:
    pipe = MultiHopRetrievalPipeline.__new__(MultiHopRetrievalPipeline)
    pipe.graph = rdflib.Graph()
    birth = rdflib.URIRef("http://example.org/birthDate")
    pipe.graph.add((birth, RDF.type, RDF.Property))
    pipe.graph.add((birth, RDF.type, OWL.DatatypeProperty))
    return pipe


def test_explicit_anchor_beats_propagated_anchor() -> None:
    pipe = _build_pipeline_stub()
    result = pipe._select_anchor_for_subquestion(  # noqa: SLF001
        linked_entities=[
            {
                "surface_form": "address 101",
                "surface_form_normalized": "address 101",
                "uri": "http://example.org/address_101",
                "label": "Address 101",
                "linker_score": 0.9,
                "node_type": "instance",
            },
            {
                "surface_form": "street name",
                "surface_form_normalized": "street name",
                "uri": "http://example.org/streetName",
                "label": "street name",
                "linker_score": 0.5,
                "node_type": "property",
            },
        ],
        propagated_anchor=rdflib.URIRef("http://example.org/household_0023"),
        global_backup_candidates=[],
        is_first_subquestion=False,
    )
    assert str(result["selected_anchor"]) == "http://example.org/address_101"
    assert result["selection_reason"] == "explicit_subquestion_anchor"
    assert len(result["target_property_hints"]) == 1


def test_fallback_to_propagated_anchor() -> None:
    pipe = _build_pipeline_stub()
    result = pipe._select_anchor_for_subquestion(  # noqa: SLF001
        linked_entities=[],
        propagated_anchor=rdflib.URIRef("http://example.org/person_001"),
        global_backup_candidates=[],
        is_first_subquestion=False,
    )
    assert str(result["selected_anchor"]) == "http://example.org/person_001"
    assert result["selection_reason"] == "fallback_to_propagated_anchor"


def test_no_fallback_to_propagated_property() -> None:
    pipe = _build_pipeline_stub()
    result = pipe._select_anchor_for_subquestion(  # noqa: SLF001
        linked_entities=[],
        propagated_anchor=rdflib.URIRef("http://example.org/birthDate"),
        global_backup_candidates=[],
        is_first_subquestion=False,
    )
    assert result["selected_anchor"] is None
    assert "No valid instance/class anchor found for subquestion" in result["selection_reason"]


def test_type_constraint_uses_class_uri_anchor() -> None:
    pipe = _build_pipeline_stub()
    senior_class = "http://example.org/covid/SeniorPerson"
    result = pipe._select_anchor_for_subquestion(  # noqa: SLF001
        linked_entities=[
            {
                "surface_form": "senior person",
                "surface_form_normalized": "senior person",
                "uri": senior_class,
                "label": "SeniorPerson",
                "linker_score": 0.7,
                "node_type": "class",
            },
            {
                "surface_form": "person 001",
                "surface_form_normalized": "person 001",
                "uri": "http://example.org/person_001",
                "label": "Person 001",
                "linker_score": 0.95,
                "node_type": "instance",
            },
        ],
        propagated_anchor=None,
        global_backup_candidates=[
            {
                "surface_form": "person 001",
                "surface_form_normalized": "person 001",
                "uri": "http://example.org/person_001",
                "label": "Person 001",
                "linker_score": 0.95,
                "node_type": "instance",
            }
        ],
        is_first_subquestion=True,
        question="How many senior persons are infected?",
        is_type_constraint=True,
        type_constraint_class_uri=senior_class,
    )
    assert str(result["selected_anchor"]) == senior_class
    assert result["selection_reason"] == "class_level_question_anchor"


def test_fallback_to_global_backup_anchor() -> None:
    pipe = _build_pipeline_stub()
    result = pipe._select_anchor_for_subquestion(  # noqa: SLF001
        linked_entities=[],
        propagated_anchor=None,
        global_backup_candidates=[
            {
                "surface_form": "address 101",
                "surface_form_normalized": "address 101",
                "uri": "http://example.org/address_101",
                "label": "Address 101",
                "linker_score": 0.8,
                "node_type": "instance",
            }
        ],
        is_first_subquestion=False,
    )
    assert str(result["selected_anchor"]) == "http://example.org/address_101"
    assert result["selection_reason"] == "fallback_to_global_backup_anchor"
