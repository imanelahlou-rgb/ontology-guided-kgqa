"""Rules for deriving the next anchor in multi-hop retrieval."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import rdflib


@dataclass(slots=True)
class NextAnchorDecision:
    next_anchor: Any | None
    answer_literal: rdflib.Literal | None
    requires_reextract_next_sq: bool
    derivation: str
    intermediate_literal_result: dict[str, str] | None


def derive_next_anchor(best_path_tail: Any, subquestion_index: int, total_subquestions: int) -> NextAnchorDecision:
    """Apply §11 rules to derive the next anchor or final literal answer.

    Args:
        best_path_tail: Tail node from selected best path.
        subquestion_index: 1-based current sub-question index.
        total_subquestions: Total number of sub-questions.

    Returns:
        Decision object describing anchor propagation behavior.
    """
    if isinstance(best_path_tail, rdflib.Literal):
        if subquestion_index == total_subquestions:
            return NextAnchorDecision(
                next_anchor=None,
                answer_literal=best_path_tail,
                requires_reextract_next_sq=False,
                derivation="final_literal_answer",
                intermediate_literal_result=None,
            )
        return NextAnchorDecision(
            next_anchor=None,
            answer_literal=None,
            requires_reextract_next_sq=True,
            derivation="re_extracted_from_next_subquestion",
            intermediate_literal_result={
                "value": str(best_path_tail),
                "datatype": str(best_path_tail.datatype) if best_path_tail.datatype else "",
            },
        )
    return NextAnchorDecision(
        next_anchor=best_path_tail,
        answer_literal=None,
        requires_reextract_next_sq=False,
        derivation="best_path_tail",
        intermediate_literal_result=None,
    )
