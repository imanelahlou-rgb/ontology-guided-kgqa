from __future__ import annotations

import rdflib
import pytest

from multi_hop.config import MultiHopConfig
from multi_hop.bi_encoder_ranker import BiEncoderRanker


def test_rank_properties_top_k(monkeypatch) -> None:
    class DummyModel:
        def encode(self, value, convert_to_tensor=True):
            return value

    def fake_cos_sim(query, passages):
        class Dummy:
            def __getitem__(self, idx):
                class DummyList:
                    def tolist(self):
                        return [0.1, 0.9, 0.4]

                return DummyList()

        return Dummy()

    monkeypatch.setattr("multi_hop.bi_encoder_ranker.SentenceTransformer", lambda _: DummyModel())
    monkeypatch.setattr("multi_hop.bi_encoder_ranker.util.cos_sim", fake_cos_sim)

    ranker = BiEncoderRanker(MultiHopConfig())
    graph = rdflib.Graph()
    candidates = [
        {"prop_uri": rdflib.URIRef("http://example.org/p1"), "direction": "outgoing"},
        {"prop_uri": rdflib.URIRef("http://example.org/p2"), "direction": "incoming"},
        {"prop_uri": rdflib.URIRef("http://example.org/p3"), "direction": "outgoing"},
    ]
    result = ranker.rank_properties("q", candidates, graph, top_k=2)
    assert len(result) == 2
    assert result[0].prop_uri == "http://example.org/p2"


def test_hint_bonus_exact_uri(monkeypatch) -> None:
    class DummyModel:
        def encode(self, value, convert_to_tensor=True):
            return value

    def fake_cos_sim(query, passages):
        class Dummy:
            def __getitem__(self, idx):
                class DummyList:
                    def tolist(self):
                        return [0.1]

                return DummyList()

        return Dummy()

    monkeypatch.setattr("multi_hop.bi_encoder_ranker.SentenceTransformer", lambda _: DummyModel())
    monkeypatch.setattr("multi_hop.bi_encoder_ranker.util.cos_sim", fake_cos_sim)
    ranker = BiEncoderRanker(MultiHopConfig())
    result = ranker.rank_properties(
        "q",
        [{"prop_uri": rdflib.URIRef("http://example.org/birthDate"), "direction": "outgoing"}],
        rdflib.Graph(),
        top_k=1,
        target_property_hints=[{"uri": "http://example.org/birthDate", "label": "birth date", "mention": "birth date"}],
    )
    assert result[0].hint_bonus == pytest.approx(0.2)
    assert result[0].match_type == "exact_uri"


def test_hint_bonus_textual_and_ordering(monkeypatch) -> None:
    class DummyModel:
        def encode(self, value, convert_to_tensor=True):
            return value

    def fake_cos_sim(query, passages):
        class Dummy:
            def __getitem__(self, idx):
                class DummyList:
                    def tolist(self):
                        return [0.5, 0.45]

                return DummyList()

        return Dummy()

    monkeypatch.setattr("multi_hop.bi_encoder_ranker.SentenceTransformer", lambda _: DummyModel())
    monkeypatch.setattr("multi_hop.bi_encoder_ranker.util.cos_sim", fake_cos_sim)
    ranker = BiEncoderRanker(MultiHopConfig())
    result = ranker.rank_properties(
        "q",
        [
            {"prop_uri": rdflib.URIRef("http://example.org/hasAge"), "direction": "outgoing"},
            {"prop_uri": rdflib.URIRef("http://example.org/streetName"), "direction": "outgoing"},
        ],
        rdflib.Graph(),
        top_k=2,
        target_property_hints=[{"uri": "http://example.org/none", "label": "street name", "mention": "street name"}],
    )
    assert result[0].prop_uri == "http://example.org/streetName"
    assert result[0].hint_bonus == pytest.approx(0.1)
    assert result[0].match_type == "textual"
    assert result[1].hint_bonus == 0.0
