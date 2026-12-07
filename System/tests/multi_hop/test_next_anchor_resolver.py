from __future__ import annotations

import rdflib

from multi_hop.next_anchor_resolver import derive_next_anchor


def test_standard_uri_tail_returns_next_anchor() -> None:
    tail = rdflib.URIRef("http://example.org/Cambridge")
    decision = derive_next_anchor(tail, subquestion_index=1, total_subquestions=2)
    assert str(decision.next_anchor) == str(tail)
    assert decision.derivation == "best_path_tail"


def test_literal_tail_at_end_returns_final_answer() -> None:
    literal = rdflib.Literal("67")
    decision = derive_next_anchor(literal, subquestion_index=2, total_subquestions=2)
    assert str(decision.answer_literal) == "67"
    assert decision.derivation == "final_literal_answer"


def test_literal_mid_chain_requires_reextract() -> None:
    literal = rdflib.Literal("67", datatype=rdflib.URIRef("http://www.w3.org/2001/XMLSchema#integer"))
    decision = derive_next_anchor(literal, subquestion_index=1, total_subquestions=2)
    assert decision.requires_reextract_next_sq is True
    assert decision.derivation == "re_extracted_from_next_subquestion"
    assert decision.intermediate_literal_result is not None
