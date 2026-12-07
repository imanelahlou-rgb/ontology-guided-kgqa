from __future__ import annotations

from kgqa_decomposer.routing.keyword_router import KeywordRouter
from kgqa_decomposer.routing.router import Router


class FakeEmbeddingRouter:
    def score(self, question: str) -> dict[str, float]:
        q = question.lower()
        scores = {
            "address": 0.1,
            "person_identity": 0.1,
            "household_membership": 0.0,
            "health_state": 0.1,
            "covid_test": 0.1,
            "vaccination": 0.1,
            "contact": 0.1,
            "symptoms": 0.1,
            "inferred_classes": 0.1,
        }
        if "street" in q or "address" in q or "building" in q:
            scores["address"] = 0.9
        if "vaccinated" in q or "vaccine" in q:
            scores["vaccination"] = 0.9
        if "infected" in q or "health" in q:
            scores["health_state"] = 0.9
        if "super-spreader" in q or "super spreader" in q:
            scores["inferred_classes"] = 0.9
        return scores


def build_router() -> Router:
    return Router(
        bundles_path="data/bundles.json",
        keyword_router=KeywordRouter(),
        embedding_router=FakeEmbeddingRouter(),
    )


def test_household_address_question_selects_address_core():
    router = build_router()
    result = router.select_bundles(
        question="What is the street name of household family 0018?",
        entity_types=["gci-shelters-owl:Household"],
    )
    assert result.names == ["address", "core"]
    assert "C1" in result.applied_rules


def test_person_address_question_selects_address_membership_core():
    router = build_router()
    result = router.select_bundles(
        question="What is the address of person Amina Bennani?",
        entity_types=["person:Person"],
    )
    assert result.names == ["address", "household_membership", "core"]
    assert "C2" in result.applied_rules


def test_super_spreader_question_includes_inferred_classes():
    router = build_router()
    result = router.select_bundles(
        question="Is Adam Qadiri a super-spreader?",
        entity_types=["person:Person"],
    )
    assert "inferred_classes" in result.names
    assert "C4" in result.applied_rules


def test_vaccinated_and_infected_includes_multi_bundle():
    router = build_router()
    result = router.select_bundles(
        question="Was Adam Qadiri vaccinated and is he infected?",
        entity_types=["person:Person"],
    )
    assert "vaccination" in result.names
    assert "health_state" in result.names


def test_weak_signal_fallback_top_two_smoke():
    router = build_router()
    result = router.select_bundles(
        question="What is the meaning of life?",
        entity_types=[],
    )
    assert result.weak_signal is True
    assert result.names[-1] == "core"
    assert len(result.names) == 3

