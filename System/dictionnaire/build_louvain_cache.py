#!/usr/bin/env python3
"""Build Louvain community + normalized degree centrality cache from RDF KG."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from entity_linking.structural_disambiguation import compute_louvain_centrality_cache
from kg_config import KG_PATH, ensure_kg_file_exists


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Louvain structural cache for KGQA disambiguation.")
    parser.add_argument(
        "--kg-path",
        default=str(KG_PATH),
        help="Ignored if different from centralized KG_PATH (kept for compatibility).",
    )
    parser.add_argument(
        "--output-path",
        default="kg_enrichment/louvain_centrality_cache.json",
        help="Output cache path.",
    )
    parser.add_argument("--graph-format", default="turtle", help="RDF format passed to rdflib.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for Louvain.")
    args = parser.parse_args()

    resolved_kg = ensure_kg_file_exists()
    if Path(args.kg_path).expanduser().resolve() != KG_PATH:
        print(f"[warn] Ignoring --kg-path={args.kg_path}; using centralized KG_PATH={KG_PATH}")

    payload = compute_louvain_centrality_cache(
        kg_path=resolved_kg,
        output_path=Path(args.output_path),
        graph_format=args.graph_format,
        seed=args.seed,
    )
    print(json.dumps(payload.get("meta", {}), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
