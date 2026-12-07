"""Anchor validation for first sub-question."""

from __future__ import annotations

from dataclasses import dataclass

from multi_hop.subquestion_normalizer import normalize_subquestion


@dataclass(slots=True)
class Anchor:
    """Linked anchor candidate."""

    surface_form: str
    surface_form_normalized: str
    uri: str
    label: str
    linker_score: float


def validate_sq1_anchor(sq_1: str, all_anchors_in_q: list[Anchor]) -> Anchor:
    """Return anchor from full question present in sq_1, else raise ValueError.

    Args:
        sq_1: First sub-question text.
        all_anchors_in_q: Anchors extracted from the full question.

    Returns:
        The matching anchor with highest linker score.

    Raises:
        ValueError: If no full-question anchor appears in ``sq_1``.

    I/O side effects:
        None.
    """
    sq_1_normalized = normalize_subquestion(sq_1)
    matches = [a for a in all_anchors_in_q if a.surface_form_normalized in sq_1_normalized]
    if not matches:
        raise ValueError(
            f"sq_1 does not contain any anchor from the full question. "
            f"sq_1={sq_1!r}, anchors={[a.surface_form for a in all_anchors_in_q]}"
        )
    return max(matches, key=lambda a: a.linker_score)
