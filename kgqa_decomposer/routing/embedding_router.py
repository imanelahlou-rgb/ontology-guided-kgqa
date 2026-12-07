"""Embedding-based routing signal."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from kgqa_decomposer.models import Bundle

_SYSTEM_ROOT = Path(__file__).resolve().parents[2] / "System"
if str(_SYSTEM_ROOT) not in sys.path:
    sys.path.insert(0, str(_SYSTEM_ROOT))

from dictionnaire.embedding_config import EMBEDDING_MODEL_NAME, load_embedding_model


class EmbeddingRouter:
    """Compute and cache bundle embeddings, then score questions by cosine."""

    def __init__(self, bundles: list[Bundle], cache_path: str | Path):
        self.bundles = bundles
        self.cache_path = Path(cache_path)
        self.model = load_embedding_model()
        self.model_name = EMBEDDING_MODEL_NAME
        self._bundle_embeddings = self._load_or_build_embeddings()

    def score(self, question: str) -> dict[str, float]:
        query_vec = self.model.encode([question], normalize_embeddings=True)[0]
        scores: dict[str, float] = {}
        for idx, bundle in enumerate(self.bundles):
            cosine = float(np.dot(query_vec, self._bundle_embeddings[idx]))
            scores[bundle.name] = max(0.0, min(1.0, cosine))
        return scores

    def _load_or_build_embeddings(self) -> np.ndarray:
        if self.cache_path.exists():
            return np.load(self.cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        texts = [f"{bundle.description} {' '.join(bundle.keywords)}" for bundle in self.bundles]
        matrix = self.model.encode(texts, normalize_embeddings=True)
        np.save(self.cache_path, matrix)
        return matrix
