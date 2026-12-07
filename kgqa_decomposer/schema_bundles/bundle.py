"""Canonical schema bundle definitions."""

from __future__ import annotations

import json
from pathlib import Path

from kgqa_decomposer.models import Bundle

_DEFAULT_BUNDLES_PATH = Path(__file__).resolve().parents[2] / "data" / "bundles.json"


def _load_bundle_dicts(path: Path = _DEFAULT_BUNDLES_PATH) -> tuple[list[dict], dict]:
    """Load non-core and core bundle dicts from the persisted bundles file."""
    if not path.is_file():
        raise FileNotFoundError(f"bundles.json not found at {path.resolve()}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    core = next(item for item in raw if item.get("name") == "core")
    non_core = [item for item in raw if item.get("name") != "core"]
    return non_core, core


CANONICAL_BUNDLE_DICTS, CORE_BUNDLE_DICT = _load_bundle_dicts()
CANONICAL_BUNDLES: list[Bundle] = [Bundle.model_validate(bundle) for bundle in CANONICAL_BUNDLE_DICTS]
CORE_BUNDLE: Bundle = Bundle.model_validate(CORE_BUNDLE_DICT)
