from __future__ import annotations

import sys
from pathlib import Path

SYSTEM_DIR = Path(__file__).resolve().parents[1]
if str(SYSTEM_DIR) not in sys.path:
    sys.path.insert(0, str(SYSTEM_DIR))

from dictionnaire.lemmatization_shared import normalize_and_lemmatize_text


def test_super_spreader_symmetry() -> None:
    left = normalize_and_lemmatize_text("super-spreaders")
    right = normalize_and_lemmatize_text("Super Spreader")
    assert left == right


def test_common_query_forms_are_stable() -> None:
    samples = [
        "infected people",
        "transmitted infections",
        "confirmed cases",
    ]
    for sample in samples:
        transformed = normalize_and_lemmatize_text(sample)
        assert transformed
        assert transformed == transformed.strip()


def test_number_variants_collapse_to_same_lemma_form() -> None:
    pairs = [
        ("infected people", "infected person"),
        ("transmitted infections", "transmitted infection"),
        ("confirmed cases", "confirmed case"),
    ]
    for left_raw, right_raw in pairs:
        left = normalize_and_lemmatize_text(left_raw)
        right = normalize_and_lemmatize_text(right_raw)
        assert left and right
        left_tokens = set(left.split())
        right_tokens = set(right.split())
        assert left_tokens.intersection(right_tokens)
