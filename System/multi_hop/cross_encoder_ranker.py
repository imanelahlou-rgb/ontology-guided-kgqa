"""Cross-encoder path ranking with deterministic tie-break."""

from __future__ import annotations

from sentence_transformers import CrossEncoder

from multi_hop.config import MultiHopConfig


class CrossEncoderRanker:
    """Thin wrapper around shared cross-encoder model."""

    def __init__(self, config: MultiHopConfig) -> None:
        self._model = CrossEncoder(config.cross_encoder_model)

    def rank_paths(self, sq_i: str, verbalized_paths: list[str], bi_encoder_scores: list[float]) -> tuple[int, list[float], bool]:
        """Return best path index with tie-break by bi-encoder score.

        Args:
            sq_i: Sub-question.
            verbalized_paths: Candidate path verbalizations.
            bi_encoder_scores: Per-candidate bi-encoder scores aligned by index.

        Returns:
            Tuple of ``(best_index, ce_scores, tie_breaker_used)``.
        """
        ce_scores = [float(v) for v in self._model.predict([(sq_i, vp) for vp in verbalized_paths])]
        max_ce = max(ce_scores)
        tied_indices = [i for i, score in enumerate(ce_scores) if score == max_ce]
        if len(tied_indices) == 1:
            return tied_indices[0], ce_scores, False
        best = max(tied_indices, key=lambda i: bi_encoder_scores[i])
        return best, ce_scores, True
