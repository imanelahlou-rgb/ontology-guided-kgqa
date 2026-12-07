from __future__ import annotations

import json
from pathlib import Path

import rdflib

from multi_hop.config import MultiHopConfig
from multi_hop.pipeline import MultiHopRetrievalPipeline


def _write_ttl(path: Path) -> None:
    path.write_text(
        """@prefix ex: <http://example.org/> .
@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
ex:University a owl:Class .
ex:City a owl:Class .
ex:River a owl:Class .
ex:UniversityOfCambridge a ex:University ; ex:locatedIn ex:Cambridge ; ex:foundedBy ex:Henry .
ex:UniversityOfCambridge ex:p1 ex:Cambridge ; ex:p2 ex:Cambridge ; ex:p3 ex:Cambridge ; ex:p4 ex:Cambridge ; ex:p5 ex:Cambridge .
ex:Cambridge a ex:City ; ex:traversedBy ex:RiverCam ; ex:population "1000" ; ex:p6 ex:RiverCam .
ex:RiverCam a ex:River .
ex:RiverCam ex:flowsThrough ex:Cambridge .
ex:Cambridge ex:isHomeOf ex:UniversityOfCambridge .
ex:UniversityOfCambridge ex:hasPostalCode "CB2" .
ex:locatedIn a rdf:Property ; rdfs:label "located in" .
ex:foundedBy a rdf:Property ; rdfs:label "founded by" .
ex:traversedBy a rdf:Property ; rdfs:label "traversed by" .
ex:flowsThrough a rdf:Property ; rdfs:label "flows through" .
ex:isHomeOf a rdf:Property ; rdfs:label "is home of" .
ex:population a rdf:Property ; rdfs:label "population" .
ex:hasPostalCode a rdf:Property ; rdfs:label "has postal code" .
ex:p1 a rdf:Property ; rdfs:label "p1" .
ex:p2 a rdf:Property ; rdfs:label "p2" .
ex:p3 a rdf:Property ; rdfs:label "p3" .
ex:p4 a rdf:Property ; rdfs:label "p4" .
ex:p5 a rdf:Property ; rdfs:label "p5" .
ex:p6 a rdf:Property ; rdfs:label "p6" .
""",
        encoding="utf-8",
    )


class _DummyEL:
    def run(self, question: str):
        q = question.lower()
        if "population" in q:
            return {
                "final_entities": [
                    {"mention": "Cambridge", "uri": "http://example.org/Cambridge", "label": "Cambridge", "final_score": 0.9}
                ]
            }
        return {
            "final_entities": [
                {
                    "mention": "University of Cambridge",
                    "uri": "http://example.org/UniversityOfCambridge",
                    "label": "University of Cambridge",
                    "final_score": 0.95,
                }
            ]
        }


class _DummyBi:
    def __init__(self, _config):
        pass

    def rank_properties(self, sq_i, candidates, graph, top_k=5):
        ordered = sorted(candidates, key=lambda c: (c["prop_uri"], c["direction"]))[:top_k]
        return [
            {"prop_uri": c["prop_uri"], "direction": c["direction"], "score": float(top_k - idx), "index_text": c["prop_uri"]}
            for idx, c in enumerate(ordered)
        ]


class _DummyCross:
    def __init__(self, _config):
        pass

    def rank_paths(self, sq_i, verbalized_paths, bi_encoder_scores):
        if "population" in sq_i:
            for i, v in enumerate(verbalized_paths):
                if "population" in v:
                    return i, [0.1] * len(verbalized_paths), False
        return 0, [0.5] * len(verbalized_paths), False


def _patch_pipeline(monkeypatch):
    monkeypatch.setattr("multi_hop.pipeline.BiEncoderRanker", _DummyBi)
    monkeypatch.setattr("multi_hop.pipeline.CrossEncoderRanker", _DummyCross)
    monkeypatch.setattr("multi_hop.pipeline.is_allowed_property", lambda _uri: True)
    real_import_module = __import__("importlib").import_module

    class _DummyModule:
        EntityLinkingPipelineOrchestrator = _DummyEL

    def _fake_import(name, package=None):
        if name == "entity_linking.pipeline_orchestrator":
            return _DummyModule
        return real_import_module(name, package)

    monkeypatch.setattr("multi_hop.pipeline.importlib.import_module", _fake_import)


def test_pipeline_returns_retrieval_object(monkeypatch, tmp_path: Path) -> None:
    _patch_pipeline(monkeypatch)
    ttl_path = tmp_path / "covid_inferred.ttl"
    _write_ttl(ttl_path)
    monkeypatch.setattr(
        "multi_hop.pipeline.decompose_question",
        lambda question, entities: {"question_type": "factoid", "subqueries": ["where is university of cambridge located", "what river traverses that city"]},
    )
    config = MultiHopConfig(
        ontology_path=ttl_path,
        cache_path=tmp_path / "cache.json",
        trace_dir=tmp_path / "traces",
        top_k_properties=1,
    )
    pipe = MultiHopRetrievalPipeline(config)
    result = pipe.run("What river traverses the city where University of Cambridge is located?", question_id="q_1")
    assert result.retained_chain
    assert result.candidate_properties
    assert result.top5_properties
    assert result.candidate_paths
    assert result.best_path_per_subquestion
    assert result.next_anchor_chaining
    assert result.trace_files


def test_pipeline_literal_mid_chain(monkeypatch, tmp_path: Path) -> None:
    _patch_pipeline(monkeypatch)
    ttl_path = tmp_path / "covid_inferred.ttl"
    _write_ttl(ttl_path)
    monkeypatch.setattr(
        "multi_hop.pipeline.decompose_question",
        lambda question, entities: {"question_type": "factoid", "subqueries": ["what is postal code of university of cambridge", "what is population of that city"]},
    )
    config = MultiHopConfig(
        ontology_path=ttl_path,
        cache_path=tmp_path / "cache.json",
        trace_dir=tmp_path / "traces",
        top_k_properties=1,
    )
    pipe = MultiHopRetrievalPipeline(config)
    result = pipe.run("Q", question_id="q_lit")
    assert result.trace_files
    lines = Path(result.trace_files[0]).read_text(encoding="utf-8").strip().splitlines()
    assert lines


def test_no_named_individual_in_traces(monkeypatch, tmp_path: Path) -> None:
    _patch_pipeline(monkeypatch)
    ttl_path = tmp_path / "covid_inferred.ttl"
    _write_ttl(ttl_path)
    monkeypatch.setattr(
        "multi_hop.pipeline.decompose_question",
        lambda question, entities: {"question_type": "factoid", "subqueries": ["where is university of cambridge located"]},
    )
    config = MultiHopConfig(
        ontology_path=ttl_path,
        cache_path=tmp_path / "cache.json",
        trace_dir=tmp_path / "traces",
        top_k_properties=1,
    )
    pipe = MultiHopRetrievalPipeline(config)
    result = pipe.run("Q", question_id="q_nonamed")
    trace_text = Path(result.trace_files[0]).read_text(encoding="utf-8")
    assert "owl:NamedIndividual" not in trace_text
