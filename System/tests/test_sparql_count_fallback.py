"""Tests for COUNT SPARQL template fallback and mandatory W3C prefixes."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import rdflib

from prompt_builder import ensure_w3c_prefixes, extract_prefixes
from sparql_generator import (
    execute_sparql,
    fallback_count_from_template,
    run_sparql_pipeline,
)

ROOT = Path(__file__).resolve().parents[2]
OWL_PATH = ROOT / "Application" / "ontology" / "covid_inferred.ttl"
PERSON_AT_RISK = "http://ontology.eil.utoronto.ca/icity/COVID#PersonAtRisk"


def test_ensure_w3c_prefixes_adds_rdf_rdfs():
    prefixes = ensure_w3c_prefixes({"covid": "http://ontology.eil.utoronto.ca/icity/COVID#"})
    assert prefixes["rdf"] == "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
    assert prefixes["rdfs"] == "http://www.w3.org/2000/01/rdf-schema#"


def test_extract_prefixes_includes_w3c_prefixes():
    prefixes = extract_prefixes([PERSON_AT_RISK])
    assert "rdf" in prefixes
    assert "rdfs" in prefixes


def test_fallback_count_from_template_person_at_risk():
    sparql = fallback_count_from_template(PERSON_AT_RISK, "class")
    assert sparql is not None
    assert "PREFIX rdf:" in sparql
    assert "rdf:type" in sparql
    assert PERSON_AT_RISK in sparql

    graph = rdflib.Graph()
    graph.parse(str(OWL_PATH))
    success, results, error = execute_sparql(sparql, graph)
    assert success, error
    count = None
    for row in results:
        for val in row:
            count = int(val)
            break
    assert count == 23


@patch("sparql_generator.generate_sparql", return_value="SELECT ?x WHERE { BAD ")
@patch("sparql_generator.correct_sparql", return_value="SELECT ?x WHERE { STILL_BAD ")
def test_run_sparql_pipeline_count_fallback(_mock_correct, _mock_generate):
    graph = rdflib.Graph()
    graph.parse(str(OWL_PATH))

    result = run_sparql_pipeline(
        question="How many persons at risk are recorded?",
        question_type="single_hop_count",
        prompt_package={"system": "", "user": ""},
        graph=graph,
        anchor_uri=PERSON_AT_RISK,
        anchor_node_type="class",
    )

    assert result["status"] == "fallback_count_template"
    assert result["sparql"] is not None
    assert "PREFIX rdf:" in str(result["sparql"])
    assert "rdf:type" in str(result["sparql"])
