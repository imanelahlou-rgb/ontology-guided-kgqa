"""
Build Chroma index from kg_dictionary.jsonl (schema 2A+3b).

Follows the same Chroma client / persist / batching / durability patterns as
index_chroma_from_embeddings.py, but reads the final JSONL dictionary and
embeds on the fly using embedding_config.load_embedding_model().
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path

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

# Parent of ``dictionnaire/`` must be on sys.path for ``from dictionnaire.*`` imports.
_system_pkg_parent = Path(__file__).resolve().parent.parent
if str(_system_pkg_parent) not in sys.path:
    sys.path.insert(0, str(_system_pkg_parent))

from dictionnaire.chroma_config import (
    CHROMA_ARGPARSE_PERSIST_HELP,
    INDEXING_COLLECTION_HNSW_METADATA,
    PROJECT_ROOT,
    explicit_client_persist,
    flush_persistent_chroma_after_upserts,
    install_persistent_hnsw_stop_finalize_patch,
    list_collection_names,
    open_persistent_client,
    resolve_persist_directory,
    wipe_chroma_persist_directory,
)

from dictionnaire.embedding_config import (
    EMBEDDING_MODEL_DIM,
    EMBEDDING_MODEL_NAME,
    load_embedding_model,
)

# Step 5 contract: collection name for dictionary-driven index (distinct from
# default kg_entities used by the pickle pipeline).
COLLECTION_NAME_STEP5 = "kgqa_entities"

BATCH_SIZE = 1000


def _log(msg: str) -> None:
    print(msg, flush=True)


def stable_id(uri: str, lemma_normalized: str) -> str:
    return hashlib.sha1((uri + "||" + lemma_normalized).encode("utf-8")).hexdigest()[:16]


def chunked(seq: list, size: int) -> list[list]:
    return [seq[i : i + size] for i in range(0, len(seq), size)]


def build_collection_metadata(*, built_from: str) -> dict:
    """Existing HNSW settings from chroma_config + Step 5 embedding contract keys."""
    meta = dict(INDEXING_COLLECTION_HNSW_METADATA)
    meta.update(
        {
            "embedding_model": EMBEDDING_MODEL_NAME,
            "embedding_model_dim": EMBEDDING_MODEL_DIM,
            "schema_version": "2A+3b",
            "built_from": built_from,
        }
    )
    return meta


def parse_args() -> argparse.Namespace:
    default_dict = Path("dictionnaire") / "kg_dictionary.jsonl"
    parser = argparse.ArgumentParser(
        description="Build Chroma kgqa_entities index from kg_dictionary.jsonl (schema 2A+3b)."
    )
    parser.add_argument(
        "--input-dictionary",
        type=str,
        default=str(default_dict),
        help=(
            "Path to the JSONL dictionary to index. If relative, it is resolved under "
            f"PROJECT_ROOT ({PROJECT_ROOT}). Default: {default_dict.as_posix()}"
        ),
    )
    parser.add_argument(
        "--persist-directory",
        default=None,
        help=CHROMA_ARGPARSE_PERSIST_HELP,
    )
    parser.add_argument(
        "--confirm-delete-all-chroma-files",
        action="store_true",
        help=(
            "DANGER: allow replacing the Chroma persist directory. Required when "
            "chroma.sqlite3 already exists at the target path (same rule as index_chroma_from_embeddings)."
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    dict_path = Path(args.input_dictionary).expanduser()
    if not dict_path.is_absolute():
        dict_path = (PROJECT_ROOT / dict_path).resolve()
    else:
        dict_path = dict_path.resolve()

    persist_directory = resolve_persist_directory(args.persist_directory)

    _log(f"[step5] Resolved PROJECT_ROOT (chroma_config): {PROJECT_ROOT.resolve()}")
    _log(f"[step5] Resolved Chroma persist directory: {persist_directory.resolve()}")
    _log(f"[step5] Dictionary path: {dict_path}")
    _log(f"[step5] Collection name: {COLLECTION_NAME_STEP5!r}")

    if not dict_path.is_file():
        raise FileNotFoundError(f"Dictionary not found: {dict_path}")

    live_sqlite = persist_directory.is_dir() and (persist_directory / "chroma.sqlite3").is_file()
    if live_sqlite and not args.confirm_delete_all_chroma_files:
        _log(
            "[step5] ERROR: A live Chroma index already exists at the target path.\n"
            "Replace it only if you pass:\n"
            "  --confirm-delete-all-chroma-files\n"
            "(First-time install: no live index → no flag needed.)"
        )
        return 1

    if live_sqlite and args.confirm_delete_all_chroma_files:
        _log(
            "[step5] Deleting existing live directory because --confirm-delete-all-chroma-files "
            "was provided"
        )
        wipe_chroma_persist_directory(persist_directory, phase="step5")
    elif not live_sqlite:
        persist_directory.mkdir(parents=True, exist_ok=True)

    entities = []
    with dict_path.open("r", encoding="utf-8") as fin:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            entities.append(json.loads(line))

    aliases_with_empty_lemma_skipped = 0
    intra_entity_lemma_merges = 0
    documents_data: list[tuple[str, str, dict]] = []

    for entity in entities:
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
            if len(group) >= 2:
                intra_entity_lemma_merges += 1
            surfaces = "|".join(
                sorted({a["surface_normalized"] for a in group if a.get("surface_normalized")})
            )
            doc_id = stable_id(uri, lemma_normalized)
            metadata = {
                "uri": uri,
                "label": label,
                "type": etype,
                "surfaces": surfaces,
                "description": description,
            }
            if etype == "filter_value":
                metadata["entity_type"] = "filter_value"
                metadata["property"] = str(entity.get("property", "") or "")
                metadata["filter_role"] = str(entity.get("filter_role", "") or "")
                metadata["anchor_eligible"] = False
            documents_data.append((doc_id, lemma_normalized, metadata))

    chroma_documents_built = len(documents_data)

    lemma_to_uris: dict[str, set[str]] = defaultdict(set)
    for _, lemma_normalized, meta in documents_data:
        lemma_to_uris[lemma_normalized].add(meta["uri"])

    collision_lemmas = [lm for lm, uris in lemma_to_uris.items() if len(uris) >= 2]
    cross_entity_lemma_collisions = len(collision_lemmas)
    collision_examples = collision_lemmas[:20]

    persist_directory.mkdir(parents=True, exist_ok=True)
    uninstall_hnsw = install_persistent_hnsw_stop_finalize_patch()
    try:
        client = open_persistent_client(persist_directory)
        try:
            names_before = list_collection_names(client)
        except Exception as exc:
            _log(f"[step5] list_collection_names skipped: {type(exc).__name__}: {exc}")
            names_before = []

        _log(f"[step5] Available collections (before delete): {names_before}")

        try:
            client.delete_collection(name=COLLECTION_NAME_STEP5)
            _log(f"[step5] Deleted collection {COLLECTION_NAME_STEP5!r}")
        except Exception as exc:
            _log(
                f"[step5] Collection delete skipped or failed (ok if absent): "
                f"{type(exc).__name__}: {exc}"
            )

        coll_meta = build_collection_metadata(built_from=dict_path.name)
        collection = client.get_or_create_collection(
            name=COLLECTION_NAME_STEP5,
            metadata=coll_meta,
        )

        model = load_embedding_model()

        batches = chunked(documents_data, BATCH_SIZE)
        n_batches = len(batches)
        inserted = 0
        t_upsert = time.perf_counter()

        _log(
            f"[step5] Indexing started — batch_size={BATCH_SIZE}, total batches={n_batches}, "
            f"total rows={len(documents_data)}"
        )

        for bi, batch in enumerate(batches, start=1):
            ids_batch = [x[0] for x in batch]
            documents_batch = [x[1] for x in batch]
            metadatas_batch = [x[2] for x in batch]
            embeddings = model.encode(
                documents_batch,
                show_progress_bar=False,
                normalize_embeddings=True,
            )
            emb_list = embeddings.tolist()
            try:
                collection.upsert(
                    ids=ids_batch,
                    documents=documents_batch,
                    embeddings=emb_list,
                    metadatas=metadatas_batch,
                )
            except Exception as exc:
                _log(
                    f"[step5] FATAL: Chroma upsert failed on batch {bi}/{n_batches} "
                    f"(size={len(batch)}). Error: {type(exc).__name__}: {exc}"
                )
                _log(f"[step5] Batch ids (first 5): {ids_batch[:5]!r}")
                _log(f"[step5] Traceback:\n{traceback.format_exc()}")
                raise RuntimeError(f"Upsert failed on batch {bi}/{n_batches}") from exc

            inserted += len(batch)
            _log(
                f"[step5] Batch {bi}/{n_batches} upsert OK — rows indexed so far: "
                f"{inserted}/{len(documents_data)}"
            )

        if inserted != len(documents_data):
            raise RuntimeError(
                f"Chroma upsert count mismatch: indexed {inserted} vs built rows {len(documents_data)}"
            )

        chroma_documents_after_add = collection.count()
        if chroma_documents_after_add != chroma_documents_built:
            raise RuntimeError(
                f"Post-upsert count mismatch: Chroma count={chroma_documents_after_add}, "
                f"built documents={chroma_documents_built}"
            )

        _log(
            f"[step5] SUCCESS: indexed {inserted} rows in {time.perf_counter() - t_upsert:.2f}s upsert time"
        )

        sample_emb = emb_list[0] if emb_list else None
        if sample_emb is not None:
            _log("[step5] Forcing HNSW materialization (query top_k=1)")
            try:
                raw_mat = collection.query(
                    query_embeddings=[sample_emb],
                    n_results=1,
                    include=["metadatas", "distances"],
                )
                dists = raw_mat.get("distances") or [[]]
                if not dists or not dists[0]:
                    raise RuntimeError("Materialization query returned no distances.")
            except Exception as exc:
                raise RuntimeError(
                    f"[step5] HNSW materialization query failed: {type(exc).__name__}: {exc}"
                ) from exc

        per_type: dict[str, int] = defaultdict(int)
        for _, _, meta in documents_data:
            per_type[meta["type"]] += 1

        _log(f"[step5] embedding_model_used: {EMBEDDING_MODEL_NAME}")
        _log(f"[step5] total_dictionary_entities_read: {len(entities)}")
        _log(f"[step5] aliases_with_empty_lemma_skipped: {aliases_with_empty_lemma_skipped}")
        _log(f"[step5] chroma_documents_built: {chroma_documents_built}")
        _log(f"[step5] chroma_documents_after_add: {chroma_documents_after_add}")
        _log(f"[step5] cross_entity_lemma_collisions: {cross_entity_lemma_collisions}")
        _log(f"[step5] cross_entity_lemma_collision_examples (max 20): {collision_examples}")
        _log(f"[step5] intra_entity_lemma_merges: {intra_entity_lemma_merges}")
        _log(
            f"[step5] documents_per_type class={per_type.get('class', 0)} "
            f"property={per_type.get('property', 0)} instance={per_type.get('instance', 0)}"
        )

        for i, item in enumerate(documents_data[:3]):
            doc_id, doc_text, meta = item
            _log(
                f"[step5] sample_document_{i + 1} id={doc_id} document={doc_text!r} "
                f"metadata={json.dumps(meta, ensure_ascii=False)}"
            )

        query_vec = model.encode(
            ["super spreader"], show_progress_bar=False, normalize_embeddings=True
        )
        results = collection.query(query_embeddings=query_vec.tolist(), n_results=3)
        uris_out: list[str] = []
        if results.get("metadatas") and results["metadatas"][0]:
            uris_out = [m.get("uri", "") for m in results["metadatas"][0]]
        _log(f'[step5] smoke_test query="super spreader" n_results=3 uris={uris_out}')
        print(f'smoke_test query="super spreader" uris: {uris_out}')

        resolved = persist_directory.resolve()
        flush_persistent_chroma_after_upserts(client, resolved, emit=_log)
        explicit_client_persist(client, emit=_log)

        del collection
        gc.collect()
        time.sleep(0.25)
        del client
        gc.collect()

        return 0
    finally:
        uninstall_hnsw()


if __name__ == "__main__":
    raise SystemExit(main())
