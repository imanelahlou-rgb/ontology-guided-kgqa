"""CLI to write canonical bundles and validate TTL consistency."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kgqa_decomposer.config import DEFAULT_BUNDLES_PATH, DEFAULT_TTL_PATH
from kgqa_decomposer.schema_bundles.builder import BundleBuilder


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ttl", default=str(DEFAULT_TTL_PATH))
    parser.add_argument("--out", default=str(DEFAULT_BUNDLES_PATH))
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    builder = BundleBuilder(ttl_path=args.ttl, bundles_path=args.out)
    bundles = builder.build()
    logging.info("Wrote %d bundles to %s", len(bundles), args.out)


if __name__ == "__main__":
    main()

