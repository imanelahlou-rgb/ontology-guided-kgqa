"""Bundle loading and saving utilities."""

from __future__ import annotations

import json
from pathlib import Path

from kgqa_decomposer.models import Bundle
from kgqa_decomposer.schema_bundles.bundle import CANONICAL_BUNDLES, CORE_BUNDLE


class BundleRegistry:
    """Persist and load canonical schema bundles."""

    def __init__(self, bundles_path: str | Path):
        self.bundles_path = Path(bundles_path)

    @staticmethod
    def canonical_bundles(include_core: bool = True) -> list[Bundle]:
        bundles = list(CANONICAL_BUNDLES)
        if include_core:
            bundles.append(CORE_BUNDLE)
        return bundles

    def save_canonical(self) -> list[Bundle]:
        bundles = self.canonical_bundles(include_core=True)
        self.bundles_path.parent.mkdir(parents=True, exist_ok=True)
        payload = [bundle.model_dump() for bundle in bundles]
        self.bundles_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return bundles

    def load(self, names: list[str] | None = None) -> list[Bundle]:
        if not self.bundles_path.exists():
            self.save_canonical()
        raw = json.loads(self.bundles_path.read_text(encoding="utf-8"))
        bundles = [Bundle.model_validate(item) for item in raw]
        if names is None:
            return bundles
        by_name = {bundle.name: bundle for bundle in bundles}
        return [by_name[name] for name in names if name in by_name]

