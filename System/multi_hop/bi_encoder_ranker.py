"""Bi-encoder property ranking wrapper."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from rapidfuzz import fuzz
from sentence_transformers import SentenceTransformer, util

from config import EMBEDDING_MODEL_NAME
from multi_hop.config import MultiHopConfig
from multi_hop.property_indexer import build_property_index_text

RRF_K = 60


@dataclass(slots=True)
class ScoredProperty:
    prop_uri: str
    score: float
    bi_encoder_score: float
    final_property_score: float
    rank_dense: int
    rank_lexical: int
    lexical_score: float
    score_rrf: float
    exact_uri_override: bool
    matched_target_property_hint: dict[str, Any] | None
    direction: str
    index_text: str


class BiEncoderRanker:
    """Thin wrapper around the shared bi-encoder model loader."""

    def __init__(self, config: MultiHopConfig) -> None:
        """Load bi-encoder model from config.

        Args:
            config: Multi-hop configuration object.
        """
        if config.bi_encoder_model != EMBEDDING_MODEL_NAME:
            raise RuntimeError(
                f"bi_encoder_model mismatch: config has {config.bi_encoder_model!r}, "
                f"expected {EMBEDDING_MODEL_NAME!r} from config.py"
            )
        self._model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    @staticmethod
    def _exact_uri_hint_match(
        candidate: dict[str, Any],
        target_property_hints: list[dict[str, Any]],
    ) -> tuple[bool, dict[str, Any] | None]:
        prop_uri = str(candidate.get("prop_uri", "")).strip()
        if not prop_uri:
            return False, None
        for hint in target_property_hints:
            hint_uri = str(hint.get("uri", "")).strip()
            if hint_uri and hint_uri == prop_uri:
                return True, hint
        return False, None

    @staticmethod
    def _rank_by_score(scores: list[float], descending: bool = True) -> list[int]:
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=descending)
        ranks = [0] * len(scores)
        for rank, index in enumerate(order, start=1):
            ranks[index] = rank
        return ranks

    def rank_properties(
        self,
        sq_i: str,
        candidates: list[dict[str, Any]],
        graph: Any,
        top_k: int = 5,
        target_property_hints: list[dict[str, Any]] | None = None,
        bundle_context: str | None = None,
    ) -> list[ScoredProperty]:
        """Rank candidate properties and return strict top-k results.

        Args:
            sq_i: Sub-question text.
            candidates: Candidate property dicts containing ``prop_uri`` and ``direction``.
            graph: RDF graph for index text extraction.
            top_k: Number of returned properties.

        Returns:
            Top-k scored property objects sorted by descending RRF score.
        """
        if not candidates:
            return []
        index_texts = [build_property_index_text(candidate["prop_uri"], graph) for candidate in candidates]
        if bundle_context:
            query_text = f"[CONTEXT: {bundle_context}]\n\nQuestion: {sq_i}"
        else:
            query_text = sq_i
        query_embedding = self._model.encode(query_text, convert_to_tensor=True)
        passages_embedding = self._model.encode(index_texts, convert_to_tensor=True)
        bi_scores = [float(v) for v in util.cos_sim(query_embedding, passages_embedding)[0].tolist()]
        lexical_scores = [float(fuzz.ratio(query_text, index_text)) for index_text in index_texts]
        rank_dense = self._rank_by_score(bi_scores)
        rank_lexical = self._rank_by_score(lexical_scores)
        hints = target_property_hints or []
        scored_rows: list[dict[str, Any]] = []
        for candidate, index_text, bi_score, lexical_score, dense_rank, lexical_rank in zip(
            candidates, index_texts, bi_scores, lexical_scores, rank_dense, rank_lexical
        ):
            score_rrf = 1.0 / (RRF_K + dense_rank) + 1.0 / (RRF_K + lexical_rank)
            exact_uri_override, matched_hint = self._exact_uri_hint_match(candidate, hints)
            scored_rows.append(
                {
                    "candidate": candidate,
                    "index_text": index_text,
                    "bi_score": bi_score,
                    "lexical_score": lexical_score,
                    "rank_dense": dense_rank,
                    "rank_lexical": lexical_rank,
                    "score_rrf": score_rrf,
                    "exact_uri_override": exact_uri_override,
                    "matched_hint": matched_hint,
                }
            )
        ranked = sorted(
            scored_rows,
            key=lambda row: (not row["exact_uri_override"], -row["score_rrf"]),
        )[:top_k]
        return [
            ScoredProperty(
                prop_uri=str(row["candidate"]["prop_uri"]),
                direction=str(row["candidate"]["direction"]),
                score=row["score_rrf"],
                bi_encoder_score=row["bi_score"],
                final_property_score=row["score_rrf"],
                rank_dense=row["rank_dense"],
                rank_lexical=row["rank_lexical"],
                lexical_score=row["lexical_score"],
                score_rrf=row["score_rrf"],
                exact_uri_override=row["exact_uri_override"],
                matched_target_property_hint=row["matched_hint"],
                index_text=row["index_text"],
            )
            for row in ranked
        ]
