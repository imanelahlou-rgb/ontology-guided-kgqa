from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from kg_config import ensure_kg_file_exists

# Cross-encoder scores are raw logits and often differ by entity type.
CE_THRESHOLDS = {
    "instance": -6.0,
    "class": -10.0,
    "property": -7.0,
}
CE_MIN_SCORE_INSTANCE = CE_THRESHOLDS["instance"]
CE_MIN_SCORE_CLASS = CE_THRESHOLDS["class"]
CE_MIN_SCORE_PROPERTY = CE_THRESHOLDS["property"]
CE_MIN_SCORE_DIRECT_CLASS = -8.0
CE_MIN_SCORE_DIRECT_PROPERTY = -8.0
# ID fragments / URI-local matches score like instances but need a permissive CE floor.
CE_MIN_SCORE_ID_VARIANT_URI_LOCAL = -9.0

@dataclass(frozen=True, slots=True)
class CrossEncoderRerankConfig:
    model_name: str
    device: str
    max_length: int
    batch_size: int
    combine_mode: str
    cross_encoder_weight: float
    chroma_weight: float
    ambiguity_margin_threshold: float
    use_normalized_question: bool
    verbose: bool
    kg_validation_enabled: bool
    active_kg_path: str | None
    min_total_degree: int
    allow_isolated_candidates: bool
    strict_kg_existence_check: bool
    minimum_top1_confidence: float
    ce_min_score_instance: float
    ce_min_score_class: float
    ce_min_score_property: float
    ce_min_score_direct_class: float
    ce_min_score_direct_property: float
    ce_min_score_id_variant_uri_local: float
    structural_disambiguation_enabled: bool
    structural_cache_path: Path
    structural_alpha: float
    structural_beta: float
    structural_community_weight: float
    structural_centrality_weight: float
    structural_degree_weight: float
    structural_betweenness_weight: float
    structural_pagerank_weight: float
    structural_missing_data_penalty: float
    structural_isolated_node_penalty: float


def load_cross_encoder_rerank_config() -> CrossEncoderRerankConfig:
    ensure_kg_file_exists()
    default_structural_cache_path = (
        Path(__file__).resolve().parent / "louvain_centrality_cache_2026-12-02.json"
    )
    return CrossEncoderRerankConfig(
        model_name=os.environ.get(
            "KGQA_CROSS_ENCODER_MODEL_NAME",
            "cross-encoder/ms-marco-MiniLM-L-6-v2",
        ),
        device=os.environ.get("KGQA_CROSS_ENCODER_DEVICE", "cpu"),
        max_length=int(os.environ.get("KGQA_CROSS_ENCODER_MAX_LENGTH", "256")),
        batch_size=max(1, int(os.environ.get("KGQA_CROSS_ENCODER_BATCH_SIZE", "16"))),
        combine_mode=os.environ.get("KGQA_RERANK_COMBINE_MODE", "cross_encoder_only"),
        cross_encoder_weight=float(os.environ.get("KGQA_CROSS_ENCODER_WEIGHT", "1.0")),
        chroma_weight=float(os.environ.get("KGQA_CHROMA_WEIGHT", "0.0")),
        ambiguity_margin_threshold=float(
            os.environ.get("KGQA_AMBIGUITY_MARGIN_THRESHOLD", "0.04")
        ),
        use_normalized_question=os.environ.get(
            "KGQA_RERANK_USE_NORMALIZED_QUESTION", "true"
        ).lower()
        in ("1", "true", "yes"),
        verbose=os.environ.get("KGQA_RERANK_VERBOSE", "false").lower()
        in ("1", "true", "yes"),
        kg_validation_enabled=os.environ.get("KGQA_ENABLE_KG_VALIDATION", "true").lower()
        in ("1", "true", "yes"),
        active_kg_path=(os.environ.get("KGQA_ACTIVE_KG_PATH") or "").strip() or None,
        min_total_degree=max(1, int(os.environ.get("KGQA_MIN_TOTAL_DEGREE", "1"))),
        allow_isolated_candidates=os.environ.get(
            "KGQA_ALLOW_ISOLATED_CANDIDATES", "false"
        ).lower()
        in ("1", "true", "yes"),
        strict_kg_existence_check=os.environ.get(
            "KGQA_STRICT_KG_EXISTENCE_CHECK", "true"
        ).lower()
        in ("1", "true", "yes"),
        minimum_top1_confidence=float(os.environ.get("KGQA_MINIMUM_TOP1_CONFIDENCE", "-6.0")),
        ce_min_score_instance=float(
            os.environ.get("KGQA_CE_MIN_SCORE_INSTANCE", str(CE_MIN_SCORE_INSTANCE))
        ),
        ce_min_score_class=float(
            os.environ.get("KGQA_CE_MIN_SCORE_CLASS", str(CE_MIN_SCORE_CLASS))
        ),
        ce_min_score_property=float(
            os.environ.get("KGQA_CE_MIN_SCORE_PROPERTY", str(CE_MIN_SCORE_PROPERTY))
        ),
        ce_min_score_direct_class=float(
            os.environ.get("KGQA_CE_MIN_SCORE_DIRECT_CLASS", str(CE_MIN_SCORE_DIRECT_CLASS))
        ),
        ce_min_score_direct_property=float(
            os.environ.get(
                "KGQA_CE_MIN_SCORE_DIRECT_PROPERTY",
                str(CE_MIN_SCORE_DIRECT_PROPERTY),
            )
        ),
        ce_min_score_id_variant_uri_local=float(
            os.environ.get(
                "KGQA_CE_MIN_SCORE_ID_VARIANT_URI_LOCAL",
                str(CE_MIN_SCORE_ID_VARIANT_URI_LOCAL),
            )
        ),
        structural_disambiguation_enabled=os.environ.get(
            "KGQA_ENABLE_STRUCTURAL_DISAMBIGUATION", "true"
        ).lower()
        in ("1", "true", "yes"),
        structural_cache_path=Path(
            os.environ.get("KGQA_STRUCTURAL_CACHE_PATH", str(default_structural_cache_path))
        )
        .expanduser()
        .resolve(),
        structural_alpha=float(os.environ.get("KGQA_STRUCTURAL_ALPHA", "0.70")),
        structural_beta=float(os.environ.get("KGQA_STRUCTURAL_BETA", "0.30")),
        structural_community_weight=float(os.environ.get("KGQA_STRUCTURAL_COMMUNITY_WEIGHT", "0.60")),
        structural_centrality_weight=float(os.environ.get("KGQA_STRUCTURAL_CENTRALITY_WEIGHT", "0.40")),
        structural_degree_weight=float(os.environ.get("KGQA_STRUCTURAL_DEGREE_WEIGHT", "0.60")),
        structural_betweenness_weight=float(os.environ.get("KGQA_STRUCTURAL_BETWEENNESS_WEIGHT", "0.20")),
        structural_pagerank_weight=float(os.environ.get("KGQA_STRUCTURAL_PAGERANK_WEIGHT", "0.20")),
        structural_missing_data_penalty=float(
            os.environ.get("KGQA_STRUCTURAL_MISSING_DATA_PENALTY", "0.05")
        ),
        structural_isolated_node_penalty=float(
            os.environ.get("KGQA_STRUCTURAL_ISOLATED_NODE_PENALTY", "0.05")
        ),
    )
