from __future__ import annotations

import pytest

from multi_hop.anchor_validator import Anchor, validate_sq1_anchor


def test_sq1_contains_anchor_returns_anchor() -> None:
    anchors = [
        Anchor("cambridge", "cambridge", "u1", "Cambridge", 0.8),
        Anchor("oxford", "oxford", "u2", "Oxford", 0.2),
    ]
    selected = validate_sq1_anchor("which river crosses cambridge", anchors)
    assert selected.uri == "u1"


def test_sq1_contains_no_anchor_raises() -> None:
    anchors = [Anchor("cambridge", "cambridge", "u1", "Cambridge", 0.8)]
    with pytest.raises(ValueError):
        validate_sq1_anchor("which river crosses london", anchors)


def test_sq1_multiple_anchors_returns_highest_score() -> None:
    anchors = [
        Anchor("cambridge", "cambridge", "u1", "Cambridge", 0.7),
        Anchor("cam", "cam", "u2", "Cam", 0.9),
    ]
    selected = validate_sq1_anchor("does cambridge include cam", anchors)
    assert selected.uri == "u2"
