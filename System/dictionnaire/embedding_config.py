"""
Single source of truth for the embedding model used across the entire
KGQA system. Both the Chroma index builder (Step 5) and any runtime
script that queries the Chroma index MUST import from this file.

If the model is changed in config.py, the Chroma index MUST be rebuilt — see
verify_collection_model() below.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import sys
from pathlib import Path

from config import EMBEDDING_MODEL_DIM, EMBEDDING_MODEL_NAME

_expected_venv = "venv_kgqa"
_python_path = Path(sys.executable)
if _expected_venv not in _python_path.parts:
    raise RuntimeError(
        f"This script must be run from the {_expected_venv} virtual "
        f"environment. Current Python is: {sys.executable}\n"
        f"Activate the venv first:\n"
        f"  .\\System\\venv_kgqa\\Scripts\\Activate.ps1   (PowerShell)\n"
        f"  .\\System\\venv_kgqa\\Scripts\\activate.bat   (cmd)"
    )

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer
    import chromadb


def load_embedding_model() -> "SentenceTransformer":
    """
    Load the configured sentence-transformer. Single entry point — do not
    instantiate SentenceTransformer directly anywhere else.
    """
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING_MODEL_NAME)


def verify_collection_model(collection: "chromadb.Collection") -> None:
    """
    Check that the Chroma collection was indexed with the same model
    currently configured. Raises RuntimeError on mismatch with a clear
    actionable message.

    Call this at the top of any runtime script that queries Chroma.
    """
    indexed_with = (collection.metadata or {}).get("embedding_model")
    if indexed_with is None:
        raise RuntimeError(
            f"Chroma collection '{collection.name}' has no "
            f"'embedding_model' field in its metadata. The collection was "
            f"likely built by an outdated script. Rebuild the index using "
            f"System/dictionnaire/build_chroma_index.py."
        )
    if indexed_with != EMBEDDING_MODEL_NAME:
        raise RuntimeError(
            f"Embedding model mismatch.\n"
            f"  Chroma collection '{collection.name}' was indexed with: "
            f"{indexed_with!r}\n"
            f"  Runtime config (config.py) wants:                    "
            f"{EMBEDDING_MODEL_NAME!r}\n"
            f"Either:\n"
            f"  (a) change EMBEDDING_MODEL_NAME in config.py "
            f"to {indexed_with!r}, OR\n"
            f"  (b) rebuild the Chroma index by running "
            f"build_chroma_index.py."
        )
