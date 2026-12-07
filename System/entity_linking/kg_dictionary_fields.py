"""Field accessors for ``kg_dictionary.jsonl`` rows (schema 2A+3b)."""

from __future__ import annotations

from typing import Any


def label_normalized_from_row(row: dict[str, Any]) -> str:
    return str(row.get("label_normalized", "")).strip()


def iter_alias_surface_forms(row: dict[str, Any]) -> list[tuple[str, str]]:
    """
    Yield ``(surface_raw, surface_normalized)`` for each alias dict on a dictionary row.

    Falls back to ``label`` / ``label_normalized`` when the alias list is empty.
    """
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    label_raw = str(row.get("label", "")).strip()
    label_norm = label_normalized_from_row(row)
    if label_norm and label_norm not in seen:
        seen.add(label_norm)
        out.append((label_raw or label_norm, label_norm))

    for alias in row.get("aliases") or []:
        if not isinstance(alias, dict):
            continue
        raw = str(alias.get("surface_raw", "")).strip()
        norm = str(alias.get("surface_normalized", "")).strip()
        if not norm or norm in seen:
            continue
        seen.add(norm)
        out.append((raw or norm, norm))
    return out
