from __future__ import annotations

from multi_hop.config import MultiHopConfig
from multi_hop.cross_encoder_ranker import CrossEncoderRanker


def test_rank_paths_tie_breaker(monkeypatch) -> None:
    class DummyCE:
        def predict(self, pairs):
            return [0.7, 0.7, 0.1]

    monkeypatch.setattr("multi_hop.cross_encoder_ranker.CrossEncoder", lambda _: DummyCE())
    ranker = CrossEncoderRanker(MultiHopConfig())
    idx, scores, tie_breaker_used = ranker.rank_paths("sq", ["a", "b", "c"], [0.2, 0.8, 0.1])
    assert scores == [0.7, 0.7, 0.1]
    assert idx == 1
    assert tie_breaker_used is True
