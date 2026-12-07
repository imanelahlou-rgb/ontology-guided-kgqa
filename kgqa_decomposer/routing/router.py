"""Main bundle selection logic."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from kgqa_decomposer.config import ROOT_DIR
from kgqa_decomposer.models import Bundle, SelectedBundles
from kgqa_decomposer.routing.keyword_router import KeywordRouter, normalize_text
from kgqa_decomposer.schema_bundles.registry import BundleRegistry

if TYPE_CHECKING:
    from kgqa_decomposer.routing.embedding_router import EmbeddingRouter

ADDRESS_KEYWORDS = {
    "address",
    "street",
    "building",
    "postal",
    "zip",
    "city",
    "country",
    "unit",
    "lives",
    "where",
    "located",
    "reside",
    "resides",
    "residence",
}
HEALTH_KEYWORDS = {
    "infected",
    "recovered",
    "state",
    "sick",
    "ill",
    "asymptomatic",
    "symptomatic",
    "status",
    "health",
    "outcome",
    "result",
    "positive",
    "negative",
}
IDENTITY_LICENSE_KEYWORDS = {"driver", "license", "licensed", "driving"}
INFERRED_KEYWORDS = {
    "super-spreader",
    "super spreader",
    "superspreader",
    "at risk",
    "breakthrough",
    "senior",
    "elderly",
    "old",
}


@dataclass(frozen=True)
class BundleScore:
    name: str
    keyword_score: int
    embedding_score: float
    combined_score: float


class Router:
    """Bundle selection based on keyword/embedding fusion plus type rules."""

    def __init__(
        self,
        bundles_path: str | Path,
        embedding_cache_path: str | Path | None = None,
        keyword_router: KeywordRouter | None = None,
        embedding_router: "EmbeddingRouter | None" = None,
    ):
        self.registry = BundleRegistry(bundles_path)
        all_bundles = self.registry.load()
        self.core_bundle = next(bundle for bundle in all_bundles if bundle.name == "core")
        self.non_core_bundles = [bundle for bundle in all_bundles if bundle.name != "core"]
        self.keyword_router = keyword_router or KeywordRouter()
        cache = embedding_cache_path or (ROOT_DIR / "data" / "bundle_embeddings.npy")
        if embedding_router is None:
            from kgqa_decomposer.routing.embedding_router import EmbeddingRouter

            self.embedding_router = EmbeddingRouter(self.non_core_bundles, cache)
        else:
            self.embedding_router = embedding_router

    def select_bundles(
        self,
        question: str,
        entity_types: list[str],
        threshold: float = 0.35,
        max_selected: int = 3,
    ) -> SelectedBundles:
        scored = self._score_bundles(question)
        selected, weak_signal = self._primary_selection(scored, threshold=threshold, max_selected=max_selected)
        applied_rules = self._apply_entity_rules(question, entity_types, selected, scored)
        ordered = self._order_selected(selected, entity_types, applied_rules)

        names = [bundle.name for bundle in ordered]
        names.append("core")
        scores = {bundle.name: bundle.combined_score for bundle in selected.values()}
        return SelectedBundles(names=names, scores=scores, weak_signal=weak_signal, applied_rules=applied_rules)

    def _score_bundles(self, question: str) -> dict[str, BundleScore]:
        keyword_scores = self.keyword_router.score(question, self.non_core_bundles)
        embedding_scores = self.embedding_router.score(question)
        scored: dict[str, BundleScore] = {}
        for bundle in self.non_core_bundles:
            keyword_score = keyword_scores[bundle.name]
            embedding_score = embedding_scores[bundle.name]
            normalized_keyword = min(keyword_score / 3.0, 1.0)
            combined = (0.5 * normalized_keyword) + (0.5 * embedding_score)
            scored[bundle.name] = BundleScore(
                name=bundle.name,
                keyword_score=keyword_score,
                embedding_score=embedding_score,
                combined_score=combined,
            )
        return scored

    @staticmethod
    def _primary_selection(
        scored: dict[str, BundleScore],
        threshold: float,
        max_selected: int,
    ) -> tuple[dict[str, BundleScore], bool]:
        ranked = sorted(scored.values(), key=lambda s: s.combined_score, reverse=True)
        qualifying = [item for item in ranked if item.combined_score >= threshold]
        if qualifying:
            picked = qualifying[:max_selected]
            return {item.name: item for item in picked}, False
        fallback = ranked[:2]
        return {item.name: item for item in fallback}, True

    def _apply_entity_rules(
        self,
        question: str,
        entity_types: list[str],
        selected: dict[str, BundleScore],
        scored: dict[str, BundleScore],
    ) -> list[str]:
        normalized_question = normalize_text(question)
        applied_rules: list[str] = []

        def has_any(keywords: set[str]) -> bool:
            question_tokens = normalized_question.split()
            for keyword in keywords:
                normalized_keyword = normalize_text(keyword)
                if not normalized_keyword:
                    continue
                keyword_tokens = normalized_keyword.split()
                token_count = len(keyword_tokens)
                for start in range(0, max(len(question_tokens) - token_count + 1, 0)):
                    if question_tokens[start : start + token_count] == keyword_tokens:
                        return True
            return False

        if "gci-shelters-owl:Household" in entity_types and has_any(ADDRESS_KEYWORDS):
            self._ensure_bundle("address", selected, scored)
            applied_rules.append("C1")
            if "person:Person" not in entity_types and "household_membership" in selected:
                selected.pop("household_membership")

        if "person:Person" in entity_types and has_any(ADDRESS_KEYWORDS):
            self._ensure_bundle("address", selected, scored)
            self._ensure_bundle("household_membership", selected, scored)
            applied_rules.append("C2")

        if "person:Person" in entity_types and has_any(HEALTH_KEYWORDS):
            self._ensure_bundle("health_state", selected, scored)
            applied_rules.append("C3")

        if "person:Person" in entity_types and has_any(IDENTITY_LICENSE_KEYWORDS):
            self._ensure_bundle("person_identity", selected, scored)
            applied_rules.append("C5")

        if has_any(INFERRED_KEYWORDS):
            self._ensure_bundle("inferred_classes", selected, scored)
            applied_rules.append("C4")

        return applied_rules

    def _ensure_bundle(self, name: str, selected: dict[str, BundleScore], scored: dict[str, BundleScore]) -> None:
        if name in selected:
            return
        selected[name] = scored[name]

    def _order_selected(self, selected: dict[str, BundleScore], entity_types: list[str], applied_rules: list[str]) -> list[BundleScore]:
        bundle_lookup: dict[str, Bundle] = {bundle.name: bundle for bundle in self.non_core_bundles}
        matching: list[BundleScore] = []
        non_matching: list[BundleScore] = []
        for score in selected.values():
            bundle = bundle_lookup[score.name]
            if any(entity_type in bundle.classes for entity_type in entity_types):
                matching.append(score)
            else:
                non_matching.append(score)
        matching.sort(key=lambda s: s.combined_score, reverse=True)
        non_matching.sort(key=lambda s: s.combined_score, reverse=True)
        ordered = matching + non_matching
        if "C2" in applied_rules:
            by_name = {score.name: score for score in ordered}
            front: list[BundleScore] = []
            if "address" in by_name:
                front.append(by_name.pop("address"))
            if "household_membership" in by_name:
                front.append(by_name.pop("household_membership"))
            remainder = [score for score in ordered if score.name in by_name]
            return front + remainder
        return ordered

