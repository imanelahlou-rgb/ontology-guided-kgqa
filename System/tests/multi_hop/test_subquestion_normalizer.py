from __future__ import annotations

from multi_hop.subquestion_normalizer import normalize_subquestion


def test_normalize_subquestion() -> None:
    assert normalize_subquestion("  HéLLo   WORLD ") == "héllo world"
