"""
System-wide configuration constants.

Single source of truth for values shared across indexation, query, and
retrieval pipelines.
"""

from __future__ import annotations

# Single source of truth for embedding model
EMBEDDING_MODEL_NAME: str = "multi-qa-MiniLM-L6-cos-v1"

# Embedding dimensionality of the configured model. Update when changing model.
EMBEDDING_MODEL_DIM: int = 384
