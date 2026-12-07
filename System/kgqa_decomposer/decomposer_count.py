"""End-to-end decomposition orchestration."""

from __future__ import annotations

import json
import logging

from kgqa_decomposer.decomposition.prompt_builder_count import build_prompt_count
from kgqa_decomposer.models import Decomposition, Entity, SubQuestion
from kgqa_decomposer.routing.router import Router
from kgqa_decomposer.schema_bundles.registry import BundleRegistry

logger = logging.getLogger(__name__)


def _validate_decomposition_steps_raw(steps: list[dict]) -> None:
    """Structural checks on raw LLM JSON steps before Pydantic validation."""
    if not steps:
        raise ValueError("Decomposition has no steps.")
    for i, step in enumerate(steps):
        if not isinstance(step, dict):
            raise ValueError(f"step {i + 1} must be an object, got {type(step).__name__}.")
        if "subject_change" not in step:
            raise ValueError(f"step {i + 1} missing subject_change field")
        if not isinstance(step["subject_change"], bool):
            raise ValueError(f"step {i + 1} subject_change must be a boolean")
        if "count_target" not in step:
            raise ValueError(f"step {i + 1} missing count_target field")
        if not isinstance(step["count_target"], bool):
            raise ValueError(f"step {i + 1} count_target must be a boolean")
        if step["count_target"] and i != len(steps) - 1:
            raise ValueError(
                f"count_target=true is only allowed on the last step, "
                f"found on step {i + 1}"
            )
        sub_question = str(step.get("sub_question", "")).strip()
        if sub_question.upper().startswith("COUNT") and step["subject_change"]:
            raise ValueError(f"COUNT step {i + 1} must have subject_change=false")


class DecomposerCount:
    def __init__(self, bundles_path: str, ttl_path: str, llm_client, router: Router | None = None):
        _ = ttl_path
        self.registry = BundleRegistry(bundles_path)
        self.router = router or Router(bundles_path=bundles_path)
        self.llm_client = llm_client

    def _validate_decomposition_structure(self, decomp: Decomposition) -> None:
        """Structural checks only (no SPARQL ASK on intermediate predicates)."""
        steps: list[SubQuestion] = decomp.decomposition
        if not steps:
            raise ValueError("Decomposition has no steps.")
        for i, step in enumerate(steps, start=1):
            if not isinstance(step.step, int):
                raise ValueError(f"Step {i}: step must be an integer, got {type(step.step).__name__}.")
            if not str(step.sub_question).strip():
                raise ValueError(f"Step {i}: sub_question is empty.")
            if not isinstance(step.entities, list):
                raise ValueError(f"Step {i}: entities must be a list.")
            if not str(step.expected_anchor_type).strip():
                raise ValueError(f"Step {i}: expected_anchor_type is empty.")
            if not str(step.expected_property_or_relation).strip():
                raise ValueError(f"Step {i}: expected_property_or_relation is empty.")
            if not str(step.expected_tail_type).strip():
                raise ValueError(f"Step {i}: expected_tail_type is empty.")
        last = steps[-1]
        if not last.sub_question.strip().upper().startswith("COUNT"):
            raise ValueError(
                f"COUNT sub-question must be last. Got: '{last.sub_question[:120]}'"
            )
        for j, step in enumerate(steps[:-1], start=1):
            if step.sub_question.strip().upper().startswith("COUNT"):
                raise ValueError(
                    f"Non-terminal step {j} starts with COUNT: '{step.sub_question[:120]}'"
                )
        if last.expected_property_or_relation.strip().upper() != "COUNT DISTINCT":
            raise ValueError(
                "Last step expected_property_or_relation must be 'COUNT DISTINCT'. "
                f"Got: '{last.expected_property_or_relation}'"
            )
        if last.expected_tail_type.strip() != "xsd:integer":
            raise ValueError(
                f"Last step expected_tail_type must be 'xsd:integer'. Got: '{last.expected_tail_type}'"
            )

    def decompose_count(self, question: str, entities: list[Entity]) -> Decomposition:
        entity_types = [entity.type_iri for entity in entities]
        selected = self.router.select_bundles(question, entity_types, threshold=0.35, max_selected=3)
        decomp = self._run_once_count(question, entities, selected.names)
        try:
            self._validate_decomposition_structure(decomp)
            return decomp
        except ValueError:
            expanded = self.router.select_bundles(question, entity_types, threshold=0.20, max_selected=5)
            decomp_retry = self._run_once_count(question, entities, expanded.names)
            self._validate_decomposition_structure(decomp_retry)
            return decomp_retry

    def _run_once_count(self, question: str, entities: list[Entity], bundle_names: list[str]) -> Decomposition:
        bundles = self.registry.load(bundle_names)
        prompt = build_prompt_count(question, entities, bundles)
        raw = self.llm_client.complete(prompt, temperature=0.0)
        payload = json.loads(raw)
        steps_raw = payload.get("decomposition")
        if not isinstance(steps_raw, list):
            raise ValueError("decomposition must be a list")
        _validate_decomposition_steps_raw(steps_raw)
        # Log parsed JSON from GPT-4o before Pydantic / COUNT-shape validation (each router attempt).
        raw_response = dict(payload)
        print("=== RAW GPT-4o OUTPUT ===")
        print(json.dumps(raw_response, indent=2, ensure_ascii=False))
        print("=========================")
        logger.info("RAW GPT-4o JSON printed to stdout (%d top-level keys).", len(raw_response))
        payload["question"] = question
        payload["bundles_used"] = bundle_names
        return Decomposition.model_validate(payload)
