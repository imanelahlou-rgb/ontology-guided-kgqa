from __future__ import annotations

import json
from pathlib import Path

import pytest

from multi_hop.class_property_cache import ClassPropertyCache


@pytest.fixture()
def ontology_ttl() -> str:
    return """@prefix ex: <http://example.org/> .
@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

ex:Person a owl:Class .
ex:City a owl:Class .
ex:Alice a ex:Person .
ex:Bob a ex:Person .
ex:Paris a ex:City .
ex:livesIn a rdf:Property .
ex:friendOf a rdf:Property .
ex:isResidentOf a rdf:Property .
ex:Alice ex:livesIn ex:Paris .
ex:Alice ex:friendOf ex:Bob .
ex:Paris ex:isResidentOf ex:Alice .
"""


def _write_ontology(path: Path, ttl_text: str) -> None:
    path.write_text(ttl_text, encoding="utf-8")


def test_cache_miss_computes_writes_and_returns(tmp_path: Path, ontology_ttl: str) -> None:
    ontology_path = tmp_path / "covid_inferred.ttl"
    cache_path = tmp_path / "cache" / "class_properties.json"
    _write_ontology(ontology_path, ontology_ttl)

    cache = ClassPropertyCache(cache_path=cache_path, ontology_path=ontology_path)
    result = cache.get("http://example.org/Person")

    assert result == {
        "outgoing": [
            "http://example.org/friendOf",
            "http://example.org/livesIn",
            "http://www.w3.org/1999/02/22-rdf-syntax-ns#type",
        ],
        "incoming": ["http://example.org/friendOf", "http://example.org/isResidentOf"],
    }
    assert cache.stats() == {"hits": 0, "misses": 1}
    assert cache_path.exists()

    persisted = json.loads(cache_path.read_text(encoding="utf-8"))
    entry = persisted["http://example.org/Person"]
    assert entry["outgoing"] == [
        "http://example.org/friendOf",
        "http://example.org/livesIn",
        "http://www.w3.org/1999/02/22-rdf-syntax-ns#type",
    ]
    assert entry["incoming"] == ["http://example.org/friendOf", "http://example.org/isResidentOf"]
    assert "computed_at" in entry and entry["computed_at"].endswith("Z")
    assert "ontology_hash" in entry and entry["ontology_hash"]


def test_cache_hit_does_not_trigger_sparql(tmp_path: Path, ontology_ttl: str, monkeypatch: pytest.MonkeyPatch) -> None:
    ontology_path = tmp_path / "covid_inferred.ttl"
    cache_path = tmp_path / "cache" / "class_properties.json"
    _write_ontology(ontology_path, ontology_ttl)

    cache = ClassPropertyCache(cache_path=cache_path, ontology_path=ontology_path)
    first = cache.get("http://example.org/Person")
    assert first["outgoing"]

    def _fail_if_called(_: str) -> dict[str, list[str]]:
        raise AssertionError("SPARQL should not be called on cache hit")

    monkeypatch.setattr(cache, "_compute_class_properties", _fail_if_called)
    second = cache.get("http://example.org/Person")

    assert second == first
    assert cache.stats() == {"hits": 1, "misses": 1}


def test_cross_session_persistence(tmp_path: Path, ontology_ttl: str, monkeypatch: pytest.MonkeyPatch) -> None:
    ontology_path = tmp_path / "covid_inferred.ttl"
    cache_path = tmp_path / "cache" / "class_properties.json"
    _write_ontology(ontology_path, ontology_ttl)

    first_session = ClassPropertyCache(cache_path=cache_path, ontology_path=ontology_path)
    expected = first_session.get("http://example.org/Person")

    second_session = ClassPropertyCache(cache_path=cache_path, ontology_path=ontology_path)

    def _fail_if_called(_: str) -> dict[str, list[str]]:
        raise AssertionError("Second session should reuse persisted cache without SPARQL")

    monkeypatch.setattr(second_session, "_compute_class_properties", _fail_if_called)
    actual = second_session.get("http://example.org/Person")

    assert actual == expected
    assert second_session.stats() == {"hits": 1, "misses": 0}


def test_ontology_hash_change_invalidates_cache(tmp_path: Path, ontology_ttl: str) -> None:
    ontology_path = tmp_path / "covid_inferred.ttl"
    cache_path = tmp_path / "cache" / "class_properties.json"
    _write_ontology(ontology_path, ontology_ttl)

    first_session = ClassPropertyCache(cache_path=cache_path, ontology_path=ontology_path)
    first_session.get("http://example.org/Person")
    persisted_before = json.loads(cache_path.read_text(encoding="utf-8"))
    assert persisted_before

    modified_ontology = ontology_ttl + "\nex:Charlie a ex:Person .\n"
    _write_ontology(ontology_path, modified_ontology)

    second_session = ClassPropertyCache(cache_path=cache_path, ontology_path=ontology_path)
    persisted_after_init = json.loads(cache_path.read_text(encoding="utf-8"))
    assert persisted_after_init == {}

    recomputed = second_session.get("http://example.org/Person")
    assert "http://example.org/livesIn" in recomputed["outgoing"]
    assert second_session.stats() == {"hits": 0, "misses": 1}
