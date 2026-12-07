"""Tests for bundle-driven ``build_reification_patterns`` (definitions-driven)."""

from __future__ import annotations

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

from reification_patterns import (
    build_reification_patterns,
    clear_bundle_cache,
    get_patterns_for_bundle_names,
)

BUNDLES_PATH = ROOT_DIR / "data" / "bundles.json"
FIXTURE_PATH = Path(__file__).resolve().parent / "data" / "reification_test_bundles.json"


@pytest.fixture(autouse=True)
def _clear_cache() -> None:
    clear_bundle_cache()


def _bundles_with_reification() -> list[dict]:
    raw = json.loads(BUNDLES_PATH.read_text(encoding="utf-8"))
    result: list[dict] = []
    for bundle in raw:
        if isinstance(bundle, dict) and bundle.get("reification_pattern"):
            result.append(bundle)
    return result


def _declared_predicates(bundle: dict) -> set[str]:
    return {
        str(p.get("predicate", "")).strip()
        for p in bundle.get("properties") or []
        if isinstance(p, dict) and str(p.get("predicate", "")).strip()
    }


@pytest.mark.parametrize("bundle", _bundles_with_reification(), ids=lambda b: b["name"])
def test_each_reified_bundle_includes_anchor_and_all_properties(bundle: dict) -> None:
    """Each bundle with reification_pattern exposes anchor and declared properties in output."""
    name = str(bundle["name"])
    spec = bundle["reification_pattern"]
    anchor = str(spec["anchor_property"])
    expected_props = [str(p) for p in spec["properties"]]

    section = build_reification_patterns([name])
    assert section != ""
    assert str(spec["pattern_name"]) in section
    assert anchor in section
    for prop in expected_props:
        assert prop in section

    pattern = get_patterns_for_bundle_names([name])[0]
    assert pattern.anchor_property == anchor
    assert set(pattern.properties) <= _declared_predicates(bundle) | {anchor}


def test_multiple_bundles_include_all_patterns() -> None:
    names = ["covid_test", "contact", "vaccination"]
    section = build_reification_patterns(names)
    for bundle in _bundles_with_reification():
        if bundle["name"] in names:
            assert bundle["reification_pattern"]["pattern_name"] in section


def test_empty_bundle_list_returns_empty_string() -> None:
    assert build_reification_patterns([]) == ""


def test_non_reified_bundles_only_returns_empty_string() -> None:
    assert build_reification_patterns(["core", "inferred_classes", "household_membership"]) == ""


def test_unselected_bundle_pattern_not_included() -> None:
    section = build_reification_patterns(["vaccination"])
    assert "ContactPattern" not in section
    assert "CovidTestPattern" not in section
    assert "VaccinationPattern" in section


def test_observation_fixture_bundle() -> None:
    section = build_reification_patterns(
        ["observation_fixture"],
        bundles_path=FIXTURE_PATH,
    )
    assert "ObservationPattern" in section
    assert "codo:hasObservation" in section
    assert "codo:observedValue" in section
