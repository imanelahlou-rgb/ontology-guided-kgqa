"""Sub-question normalization via single-hop shared normalizer."""

from __future__ import annotations

from dictionnaire.shared_normalize import normalize_text


def normalize_subquestion(text: str) -> str:
    """Normalize a sub-question using the shared single-hop normalizer.

    Args:
        text: Raw sub-question text.

    Returns:
        Normalized text.

    Raises:
        None.

    I/O side effects:
        None.
    """
    return normalize_text(text)
