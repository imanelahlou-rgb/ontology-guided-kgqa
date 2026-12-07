"""Tests for SPARQL PREFIX validation and repair."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

SYSTEM_DIR = Path(__file__).resolve().parents[1]
if str(SYSTEM_DIR) not in sys.path:
    sys.path.insert(0, str(SYSTEM_DIR))

from sparql_postprocess import is_valid_prefix_uri, postprocess_sparql
from prompt_builder import extract_prefixes

_MALFORMED_P0 = (
    "http://ontology.eil.utoronto.ca/icity/COVID#State_"
    "http://ontology.eil.utoronto.ca/icity/Person/"
)
_GOOD_PREFIXES = {
    "covid": "http://ontology.eil.utoronto.ca/icity/COVID#",
    "person": "http://ontology.eil.utoronto.ca/icity/Person/",
    "xsd": "http://www.w3.org/2001/XMLSchema#",
}


def test_is_valid_prefix_uri_rejects_glued_namespaces() -> None:
    assert not is_valid_prefix_uri(_MALFORMED_P0)
    assert is_valid_prefix_uri("http://ontology.eil.utoronto.ca/icity/COVID#")
    assert not is_valid_prefix_uri("http://a.example/ http://b.example/")


def test_postprocess_removes_malformed_prefix_line() -> None:
    sparql = f"""PREFIX p0: <{_MALFORMED_P0}>
PREFIX covid: <http://ontology.eil.utoronto.ca/icity/COVID#>

SELECT ?label WHERE {{
  ?x a covid:SeniorPerson .
}}"""
    cleaned = postprocess_sparql(sparql, fallback_prefixes=_GOOD_PREFIXES)
    assert "p0:" not in cleaned.split("WHERE", maxsplit=1)[0]
    assert "PREFIX p0:" not in cleaned
    assert "PREFIX covid:" in cleaned
    assert "covid:SeniorPerson" in cleaned


def test_postprocess_repairs_p0_qname_in_where_clause() -> None:
    local = "person_reda_benjelloun_2_RecoveredStateAsymptomaticWithoutTest_20210718"
    sparql = f"""PREFIX p0: <{_MALFORMED_P0}>
PREFIX covid: <http://ontology.eil.utoronto.ca/icity/COVID#>

SELECT ?label WHERE {{
  ?x covid:hasState p0:{local} .
}}"""
    cleaned = postprocess_sparql(sparql, fallback_prefixes=_GOOD_PREFIXES)
    assert f"p0:{local}" not in cleaned
    assert f"<{_MALFORMED_P0}{local}>" in cleaned


def test_postprocess_prefers_valid_fallback_prefix_for_qname() -> None:
    sparql = f"""PREFIX p0: <{_MALFORMED_P0}>
PREFIX covid: <http://ontology.eil.utoronto.ca/icity/COVID#>

SELECT ?x WHERE {{
  ?x a p0:SeniorPerson .
}}"""
    cleaned = postprocess_sparql(sparql, fallback_prefixes=_GOOD_PREFIXES)
    assert "p0:SeniorPerson" not in cleaned
    assert "covid:SeniorPerson" in cleaned


def test_extract_prefixes_skips_malformed_instance_namespace() -> None:
    bad_tail = (
        "http://ontology.eil.utoronto.ca/icity/COVID#State_http://"
        "ontology.eil.utoronto.ca/icity/Person/person_reda_benjelloun_2_"
        "RecoveredStateAsymptomaticWithoutTest_20210718"
    )
    prefixes = extract_prefixes(
        [
            "http://ontology.eil.utoronto.ca/icity/Person/person_reda_benjelloun_2",
            bad_tail,
            "http://ontology.eil.utoronto.ca/icity/COVID#hasState",
        ]
    )
    assert "p0" not in prefixes
    assert prefixes.get("person") == "http://ontology.eil.utoronto.ca/icity/Person/"
    assert prefixes.get("covid") == "http://ontology.eil.utoronto.ca/icity/COVID#"
