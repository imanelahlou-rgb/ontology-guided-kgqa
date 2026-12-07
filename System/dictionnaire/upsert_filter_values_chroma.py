"""
Targeted Chroma upsert for filter_value dictionary entries (incremental — no full rebuild).

Groups aliases by (uri, lemma_normalized) exactly like build_chroma_index.py.
Does NOT wipe or recreate the kgqa_entities collection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

_expected_venv = "venv_kgqa"
if _expected_venv not in Path(sys.executable).parts:
    raise RuntimeError(
        f"This script must be run from the {_expected_venv} virtual environment. "
        f"Current Python is: {sys.executable}\n"
        f"Activate the venv first:\n"
        f"  .\\System\\venv_kgqa\\Scripts\\Activate.ps1   (PowerShell)\n"
        f"  .\\System\\venv_kgqa\\Scripts\\activate.bat   (cmd)"
    )

_system_pkg_parent = Path(__file__).resolve().parent.parent
if str(_system_pkg_parent) not in sys.path:
    sys.path.insert(0, str(_system_pkg_parent))

from dictionnaire.chroma_config import (
    CHROMA_ARGPARSE_PERSIST_HELP,
    PROJECT_ROOT,
    explicit_client_persist,
    flush_persistent_chroma_after_upserts,
    install_persistent_hnsw_stop_finalize_patch,
    open_persistent_client,
    resolve_persist_directory,
)
from dictionnaire.embedding_config import EMBEDDING_MODEL_NAME, load_embedding_model

COLLECTION_NAME = "kgqa_entities"
DEFAULT_DICT = Path("dictionnaire") / "kg_dictionary.jsonl"


def _log(msg: str) -> None:
    print(msg, flush=True)


def stable_id(uri: str, lemma_normalized: str) -> str:
    return hashlib.sha1((uri + "||" + lemma_normalized).encode("utf-8")).hexdigest()[:16]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Upsert filter_value entries from kg_dictionary.jsonl into kgqa_entities."
    )
    parser.add_argument(
        "--input-dictionary",
        type=str,
        default=str(DEFAULT_DICT),
        help="Path to kg_dictionary.jsonl (relative paths resolve under PROJECT_ROOT).",
    )
    parser.add_argument(
        "--persist-directory",
        default=None,
        help=CHROMA_ARGPARSE_PERSIST_HELP,
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print doc_ids and document texts that would be upserted; do not write to Chroma.",
    )
    return parser.parse_args()


def _resolve_dict_path(raw: str) -> Path:
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = (PROJECT_ROOT / path).resolve()
    else:
        path = path.resolve()
    return path


def build_filter_value_documents(entries: list[dict]) -> tuple[list[tuple[str, str, dict]], int, int]:
    """
    Build (doc_id, document_text, metadata) rows grouped by lemma_normalized
    — same logic as build_chroma_index.py for filter_value entities.
    """
    documents_data: list[tuple[str, str, dict]] = []
    aliases_with_empty_lemma_skipped = 0

    for entity in entries:
        uri = entity["uri"]
        label = entity.get("label", "")
        etype = entity.get("type", "")
        description = entity.get("description", "") or ""

        groups: dict[str, list[dict]] = defaultdict(list)
        for alias in entity.get("aliases", []):
            lemma = (alias.get("lemma_normalized") or "").strip()
            if not lemma:
                aliases_with_empty_lemma_skipped += 1
                continue
            groups[lemma].append(alias)

        for lemma_normalized, group in groups.items():
            surfaces = "|".join(
                sorted({a["surface_normalized"] for a in group if a.get("surface_normalized")})
            )
            doc_id = stable_id(uri, lemma_normalized)
            metadata: dict = {
                "uri": uri,
                "label": label,
                "type": etype,
                "surfaces": surfaces,
                "description": description,
                "entity_type": "filter_value",
                "property": str(entity.get("property", "") or ""),
                "filter_role": str(entity.get("filter_role", "") or ""),
                "anchor_eligible": False,
            }
            documents_data.append((doc_id, lemma_normalized, metadata))

    return documents_data, len(entries), aliases_with_empty_lemma_skipped


def load_filter_value_entries(dict_path: Path) -> list[dict]:
    entries: list[dict] = []
    with dict_path.open("r", encoding="utf-8") as fin:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if str(row.get("type", "")).strip().lower() == "filter_value":
                entries.append(row)
    return entries


def main() -> int:
    args = parse_args()
    dict_path = _resolve_dict_path(args.input_dictionary)
    persist_directory = resolve_persist_directory(args.persist_directory)

    _log(f"[filter_value_upsert] Dictionary: {dict_path}")
    _log(f"[filter_value_upsert] Persist dir: {persist_directory.resolve()}")
    _log(f"[filter_value_upsert] Collection: {COLLECTION_NAME!r}")
    _log(f"[filter_value_upsert] Embedding model (config): {EMBEDDING_MODEL_NAME}")
    _log(f"[filter_value_upsert] dry_run={args.dry_run}")

    if not dict_path.is_file():
        raise FileNotFoundError(f"Dictionary not found: {dict_path}")

    entries = load_filter_value_entries(dict_path)
    documents_data, entries_processed, aliases_skipped = build_filter_value_documents(entries)
    aliases_upserted = len(documents_data)

    _log(f"[filter_value_upsert] filter_value entries processed: {entries_processed}")
    _log(f"[filter_value_upsert] aliases with empty lemma skipped: {aliases_skipped}")
    _log(f"[filter_value_upsert] documents to upsert (uri x lemma groups): {aliases_upserted}")

    if args.dry_run:
        _log("[filter_value_upsert] DRY RUN — no Chroma writes")
        uninstall_hnsw = install_persistent_hnsw_stop_finalize_patch()
        try:
            client = open_persistent_client(persist_directory)
            collection = client.get_collection(name=COLLECTION_NAME)
            count_before = collection.count()
            _log(f"[filter_value_upsert] collection count BEFORE: {count_before}")
            _log(
                f"[filter_value_upsert] collection count AFTER (estimated, upsert): "
                f"{count_before} (unchanged if all doc_ids already exist, else +new ids)"
            )
        except Exception as exc:
            _log(f"[filter_value_upsert] could not read collection count: {type(exc).__name__}: {exc}")
        finally:
            uninstall_hnsw()
        for doc_id, doc_text, meta in documents_data:
            _log(f"  doc_id={doc_id}  document={doc_text!r}  uri={meta.get('uri')}")
        return 0

    uninstall_hnsw = install_persistent_hnsw_stop_finalize_patch()
    try:
        client = open_persistent_client(persist_directory)
        collection = client.get_collection(name=COLLECTION_NAME)
        count_before = collection.count()
        _log(f"[filter_value_upsert] collection count BEFORE: {count_before}")

        model = load_embedding_model()
        ids_batch = [x[0] for x in documents_data]
        documents_batch = [x[1] for x in documents_data]
        metadatas_batch = [x[2] for x in documents_data]

        embeddings = model.encode(
            documents_batch,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        collection.upsert(
            ids=ids_batch,
            documents=documents_batch,
            embeddings=embeddings.tolist(),
            metadatas=metadatas_batch,
        )

        count_after = collection.count()
        _log(f"[filter_value_upsert] collection count AFTER: {count_after}")
        _log(
            f"[filter_value_upsert] entries processed={entries_processed} "
            f"documents upserted={aliases_upserted}"
        )

        resolved = persist_directory.resolve()
        flush_persistent_chroma_after_upserts(client, resolved, emit=_log)
        explicit_client_persist(client, emit=_log)
        return 0
    finally:
        uninstall_hnsw()


if __name__ == "__main__":
    raise SystemExit(main())
