"""Canonical runtime path for the unified KG dictionary JSONL."""

from __future__ import annotations

from pathlib import Path

KG_DICTIONARY_JSONL = (
    Path(__file__).resolve().parent.parent / "dictionnaire" / "kg_dictionary.jsonl"
)
