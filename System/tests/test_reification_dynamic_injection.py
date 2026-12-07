"""Unit and integration tests for dynamic reification pattern injection."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

SYSTEM_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = SYSTEM_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(SYSTEM_DIR) not in sys.path:
    sys.path.insert(0, str(SYSTEM_DIR))

from multi_hop.prompt_builder_multihop import (
    build_prompt_multihop,
    build_system_prompt_multihop,
)
from reification_patterns import build_reification_patterns, clear_bundle_cache
from reification_registry import attach_active_reification_patterns

_FIXTURE_BUNDLES = Path(__file__).resolve().parent / "data" / "reification_test_bundles.json"
_CODO = "https://w3id.org/codo#"
_COVID = "http://ontology.eil.utoronto.ca/icity/COVID#"
_HAS_BEEN_VACCINATED = f"{_COVID}hasBeenVaccinated"


@pytest.fixture(autouse=True)
def _clear_reification_cache() -> None:
    clear_bundle_cache()


def test_vaccination_bundle_returns_vaccination_pattern_only() -> None:
    section = build_reification_patterns(["vaccination", "core"])
    assert "VaccinationPattern" in section
    assert "ContactPattern" not in section


def test_no_reification_bundles_returns_empty_section() -> None:
    assert build_reification_patterns(["core", "inferred_classes"]) == ""


def test_system_prompt_is_identical_across_diverse_questions() -> None:
    """System prompt hash is constant across 10 eval_set_1-style questions."""
    eval_path = SYSTEM_DIR / "eval_set_1.jsonl"
    assert eval_path.is_file(), f"Missing eval set: {eval_path}"

    hashes: set[str] = set()
    with eval_path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle):
            if line_number >= 10:
                break
            record = json.loads(line)
            question = str(record.get("cleaned_question") or record.get("raw_question") or "")
            retained_chain = [
                {
                    "hop": 1,
                    "head": "http://ontology.eil.utoronto.ca/icity/COVID#person_imane_idrissi_2",
                    "property_uri": _HAS_BEEN_VACCINATED,
                    "tail": "http://ontology.eil.utoronto.ca/icity/COVID#vaccination_1",
                    "direction": "outgoing",
                },
                {
                    "hop": 2,
                    "head": "http://ontology.eil.utoronto.ca/icity/COVID#vaccination_1",
                    "property_uri": "http://ontology.eil.utoronto.ca/icity/Activity/beginOf",
                    "tail": "http://ontology.eil.utoronto.ca/icity/Activity/time_1",
                    "direction": "outgoing",
                },
            ]
            prompt_package = build_prompt_multihop(
                question=question,
                question_type="multi_hop",
                retained_chain=retained_chain,
                entities=[{"uri": retained_chain[0]["head"], "label": "person"}],
                tail_node_type="literal",
                selected_bundle_names=["vaccination"],
            )
            prompt_hash = hashlib.sha256(
                prompt_package["system"].encode("utf-8")
            ).hexdigest()
            hashes.add(prompt_hash)

    assert len(hashes) == 1
    assert hashes.pop() == hashlib.sha256(
        build_system_prompt_multihop().encode("utf-8")
    ).hexdigest()


def test_observation_fixture_pattern_block() -> None:
    section = build_reification_patterns(
        ["observation_fixture"],
        bundles_path=_FIXTURE_BUNDLES,
    )
    assert "ObservationPattern" in section
    assert "codo:Observation" in section
    assert "codo:hasPatient" in section
    assert "```sparql" in section


def test_bundle_router_enriches_output_with_active_patterns() -> None:
    router_output = attach_active_reification_patterns(
        {"selected_bundles": ["vaccination"]}
    )
    assert router_output["active_reification_patterns"] == ["VaccinationPattern"]


def test_health_state_bundle_returns_health_state_pattern() -> None:
    section = build_reification_patterns(["health_state"])
    assert "covid:hasOutcomeTest" in section
    assert "covid:hasState" in section
    assert "HealthStatePattern" in section


def test_covid_test_pattern_includes_has_outcome_test() -> None:
    section = build_reification_patterns(["covid_test"])
    assert "covid:hasOutcomeTest" in section
    assert "CovidTestPattern" in section


def test_contact_pattern_includes_has_contact_with() -> None:
    section = build_reification_patterns(["contact"])
    assert "covid:hasContactWith" in section
    assert "covid:hasContact" in section
    assert "ContactPattern" in section


def test_vaccination_pattern_includes_begin_of() -> None:
    section = build_reification_patterns(["vaccination"])
    assert "activity:beginOf" in section


def test_empty_bundles_returns_empty_string() -> None:
    assert build_reification_patterns([]) == ""


def test_core_bundle_returns_empty_string() -> None:
    assert build_reification_patterns(["core"]) == ""
