"""Configuration for the multi-hop retrieval branch."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from config import EMBEDDING_MODEL_NAME

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BUNDLES_PATH = str(_REPO_ROOT / "data" / "bundles.json")

ENABLE_FEWSHOT: bool = os.environ.get("KGQA_ENABLE_FEWSHOT", "true").lower() not in (
    "0",
    "false",
    "no",
)


@dataclass(slots=True)
class MultiHopConfig:
    """Centralized paths and parameters for multi-hop retrieval."""

    ontology_path: Path = Path("..") / "Application" / "ontology" / "covid_inferred.ttl"
    cache_path: Path = Path("cache") / "class_properties.json"
    trace_dir: Path = Path("traces") / "multihop"
    whitelist_path: Path = Path("data") / "property_whitelist.json"
    top_k_properties: int = 5
    bi_encoder_pool_k: int = 10
    bi_encoder_model: str = EMBEDDING_MODEL_NAME
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    max_hops: int = 5
    raise_on_invalid_decomposition: bool = True
    bundles_path: str = DEFAULT_BUNDLES_PATH
    enable_fewshot: bool = ENABLE_FEWSHOT
