"""
Build the kgqa_entities__address_literals Chroma collection from Address labels.

v2: decompose rdfs:label into searchable fragments (not random TTL
hasStreet/hasPostalCode literals). See schema_version in collection metadata.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import re
import sys
import time
import traceback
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

_system_pkg_parent = Path(__file__).resolve().parent.parent
if str(_system_pkg_parent) not in sys.path:
    sys.path.insert(0, str(_system_pkg_parent))

from rdflib import RDF, RDFS, Graph, URIRef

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
)
from dictionnaire.embedding_config import (
    EMBEDDING_MODEL_DIM,
    EMBEDDING_MODEL_NAME,
    load_embedding_model,
)
from dictionnaire.shared_normalize import normalize_text
from kg_config import ensure_kg_file_exists

COLLECTION_NAME = "kgqa_entities__address_literals"
BATCH_SIZE = 1000
BUILT_FROM = "covid_inferred.ttl"

ADDRESS_CLASS_URI = "http://ontology.eil.utoronto.ca/icity/Contact/Address"
ADDRESS_CLASS_REF = URIRef(ADDRESS_CLASS_URI)

# Moroccan / dataset-relevant city tokens (normalized lowercase).
_CITY_TOKENS = {
    "casablanca",
    "rabat",
    "tangier",
    "tanger",
    "fes",
    "marrakech",
    "meknes",
    "oujda",
    "agadir",
    "kenitra",
    "tetouan",
    "sale",
    "salé",
    "mohammedia",
    "jadida",
}

_STREET_LEADERS = {
    "rue",
    "avenue",
    "boulevard",
    "chemin",
    "place",
    "route",
    "impasse",
    "allee",
    "allée",
    "street",
}


def _log(msg: str) -> None:
    print(msg, flush=True)


def row_id(uri: str, address_property: str, text: str) -> str:
    payload = f"{uri}||{address_property}||{text}"
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def build_collection_metadata() -> dict:
    meta = dict(INDEXING_COLLECTION_HNSW_METADATA)
    meta.update(
        {
            "embedding_model": EMBEDDING_MODEL_NAME,
            "embedding_model_dim": EMBEDDING_MODEL_DIM,
            "schema_version": "2A+3b_address_literals_v2_label_decomposition",
            "built_from": BUILT_FROM,
        }
    )
    return meta


def chunked(seq: list, size: int) -> list[list]:
    return [seq[i : i + size] for i in range(0, len(seq), size)]


def decompose_address_label(raw_label: str) -> set[str]:
    """
    Normalize and extract unique fragments for one address label.
    Rules: full label; alphabetic tokens len>=3; consecutive pairs/triples;
    leading numeric token if label starts with digits; street-leader spans to city/end.
    """
    out: set[str] = set()
    raw_stripped = raw_label.strip()
    if not raw_stripped:
        return out
    norm_full = normalize_text(raw_stripped)
    if not norm_full:
        return out
    out.add(norm_full)
    tokens = norm_full.split()
    if not tokens:
        return out

    m = re.match(r"^(\d+)", norm_full)
    if m:
        out.add(m.group(1))

    for t in tokens:
        if len(t) >= 3 and t.isalpha():
            out.add(t)

    for i in range(len(tokens) - 1):
        out.add(" ".join(tokens[i : i + 2]))
    for i in range(len(tokens) - 2):
        out.add(" ".join(tokens[i : i + 3]))

    n = len(tokens)
    for i, tok in enumerate(tokens):
        if tok not in _STREET_LEADERS:
            continue
        parts = [tok]
        for j in range(i + 1, n):
            if tokens[j] in _CITY_TOKENS:
                break
            parts.append(tokens[j])
        out.add(" ".join(parts))
        if len(parts) >= 2:
            out.add(" ".join(parts[:2]))
        if len(parts) >= 3:
            out.add(" ".join(parts[:3]))

    for i, tok in enumerate(tokens):
        if not tok.isdigit():
            continue
        if i + 1 >= n or tokens[i + 1] not in _STREET_LEADERS:
            continue
        parts = [tok]
        for j in range(i + 1, n):
            if tokens[j] in _CITY_TOKENS:
                break
            parts.append(tokens[j])
        out.add(" ".join(parts))

    out.discard("")
    return out


def load_address_uri_labels(ttl_path: Path, dictionary_jsonl: Path | None) -> dict[str, str]:
    """URI -> rdfs:label text (TTL first; dictionary fills missing URIs)."""
    g = Graph()
    g.parse(ttl_path)
    by_uri: dict[str, str] = {}
    for s in g.subjects(RDF.type, ADDRESS_CLASS_REF):
        if not isinstance(s, URIRef):
            continue
        uri = str(s)
        labels = [str(o) for o in g.objects(s, RDFS.label)]
        if not labels:
            continue
        by_uri[uri] = labels[0]

    if dictionary_jsonl is not None and dictionary_jsonl.is_file():
        with dictionary_jsonl.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if str(rec.get("type", "")).strip() != "instance":
                    continue
                if str(rec.get("parent_class_uri", "")).strip() != ADDRESS_CLASS_URI:
                    continue
                uri = str(rec.get("uri", "")).strip()
                lab = str(rec.get("label", "") or "").strip()
                if uri and lab and uri not in by_uri:
                    by_uri[uri] = lab

    return by_uri


def parse_args() -> argparse.Namespace:
    default_dict = Path("dictionnaire") / "kg_dictionary.jsonl"
    parser = argparse.ArgumentParser(
        description=(
            "Build Chroma kgqa_entities__address_literals from Address label decomposition (v2)."
        )
    )
    parser.add_argument(
        "--persist-directory",
        default=None,
        help=CHROMA_ARGPARSE_PERSIST_HELP,
    )
    parser.add_argument(
        "--dictionary-jsonl",
        type=str,
        default=str(default_dict),
        help=f"Optional supplement for labels (Address instances). Default: {default_dict}",
    )
    parser.add_argument(
        "--confirm-delete-all-chroma-files",
        action="store_true",
        help=(
            "Required when chroma.sqlite3 already exists at the persist path "
            "(same safety rule as build_chroma_index Step 5)."
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    persist_directory = resolve_persist_directory(args.persist_directory)

    ttl_path = ensure_kg_file_exists()
    dict_path = Path(args.dictionary_jsonl).expanduser()
    if not dict_path.is_absolute():
        dict_path = (PROJECT_ROOT / dict_path).resolve()

    _log(f"[step5_addr] Resolved PROJECT_ROOT: {PROJECT_ROOT.resolve()}")
    _log(f"[step5_addr] TTL path (covid_inferred): {ttl_path}")
    _log(f"[step5_addr] Dictionary supplement: {dict_path}")
    _log(f"[step5_addr] Resolved Chroma persist directory: {persist_directory.resolve()}")
    _log(f"[step5_addr] Collection name: {COLLECTION_NAME!r}")

    live_sqlite = persist_directory.is_dir() and (persist_directory / "chroma.sqlite3").is_file()
    if live_sqlite and not args.confirm_delete_all_chroma_files:
        _log(
            "[step5_addr] ERROR: A live Chroma index already exists at the target path.\n"
            "Writing requires explicit acknowledgment:\n"
            "  --confirm-delete-all-chroma-files\n"
            "(First-time install with empty/no sqlite -> no flag needed.)"
        )
        return 1

    if live_sqlite and args.confirm_delete_all_chroma_files:
        _log(
            "[step5_addr] Note: confirm flag set - proceeding with persist-directory writes "
            "(only collection kgqa_entities__address_literals is replaced; full wipe not performed)."
        )

    persist_directory.mkdir(parents=True, exist_ok=True)

    uri_to_label = load_address_uri_labels(ttl_path, dict_path)
    n_addresses = len(uri_to_label)
    if not uri_to_label:
        _log("[step5_addr] No Address instances with labels; nothing to index.")
        return 0

    fragments_per_uri: list[int] = []
    prepared: list[tuple[str, str, dict]] = []

    for uri, raw_label in sorted(uri_to_label.items()):
        frags = decompose_address_label(raw_label)
        fragments_per_uri.append(len(frags))
        for frag in sorted(frags):
            doc_id = row_id(uri, "label_fragment", frag)
            metadata = {
                "uri": uri,
                "type": "instance",
                "address_property": "label_fragment",
                "surfaces": frag,
                "label": raw_label,
                "description": "",
            }
            prepared.append((doc_id, frag, metadata))

    total_docs = len(prepared)
    avg_frag = sum(fragments_per_uri) / len(fragments_per_uri) if fragments_per_uri else 0.0

    _log(f"[step5_addr] Address instances processed: {n_addresses}")
    _log(f"[step5_addr] Average fragments per address: {avg_frag:.2f}")
    _log(f"[step5_addr] Total Chroma documents to index: {total_docs}")

    uninstall_hnsw = install_persistent_hnsw_stop_finalize_patch()
    try:
        client = open_persistent_client(persist_directory)
        try:
            names_before = list_collection_names(client)
        except Exception as exc:
            _log(f"[step5_addr] list_collection_names skipped: {type(exc).__name__}: {exc}")
            names_before = []

        _log(f"[step5_addr] Available collections (before delete): {names_before}")

        try:
            client.delete_collection(name=COLLECTION_NAME)
            _log(f"[step5_addr] Deleted collection {COLLECTION_NAME!r}")
        except Exception as exc:
            _log(
                f"[step5_addr] Collection delete skipped or failed (ok if absent): "
                f"{type(exc).__name__}: {exc}"
            )

        coll_meta = build_collection_metadata()
        collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata=coll_meta,
        )

        model = load_embedding_model()
        _log(f"[step5_addr] embedding_model: {EMBEDDING_MODEL_NAME}")

        batches = chunked(prepared, BATCH_SIZE)
        n_batches = len(batches)
        inserted = 0
        t_upsert = time.perf_counter()

        _log(
            f"[step5_addr] Indexing started - batch_size={BATCH_SIZE}, total batches={n_batches}, "
            f"total rows={len(prepared)}"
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
                    f"[step5_addr] FATAL: upsert failed on batch {bi}/{n_batches}: "
                    f"{type(exc).__name__}: {exc}"
                )
                _log(traceback.format_exc())
                raise RuntimeError(f"Upsert failed on batch {bi}/{n_batches}") from exc

            inserted += len(batch)
            _log(
                f"[step5_addr] Batch {bi}/{n_batches} upsert OK - rows indexed so far: "
                f"{inserted}/{len(prepared)}"
            )

        final_count = collection.count()
        if final_count != len(prepared):
            raise RuntimeError(
                f"Post-upsert count mismatch: Chroma count={final_count}, built rows={len(prepared)}"
            )

        _log(
            f"[step5_addr] SUCCESS: indexed {inserted} documents in "
            f"{time.perf_counter() - t_upsert:.2f}s upsert time"
        )
        _log(f"[step5_addr] Chroma documents indexed (count): {final_count}")

        for i, (doc_id, doc_text, meta) in enumerate(prepared[:3]):
            _log(
                f"[step5_addr] sample_document_{i + 1} id={doc_id} document={doc_text!r} "
                f"metadata={json.dumps(meta, ensure_ascii=False)}"
            )

        def smoke(q: str, k: int, tag: str) -> list[str]:
            qe = model.encode(
                [q],
                show_progress_bar=False,
                normalize_embeddings=True,
            )
            r = collection.query(
                query_embeddings=qe.tolist(),
                n_results=k,
                include=["metadatas"],
            )
            met = (r.get("metadatas") or [[]])[0]
            return [m.get("uri", "") for m in met]

        _log("[step5_addr] Smoke 1: embed 'Boulevard Anfa' -> top-3 URIs")
        u1 = smoke("Boulevard Anfa", 3, "s1")
        _log(f"[step5_addr] smoke_1 uris={u1}")

        _log("[step5_addr] Smoke 2: embed 'Hassan II' -> top-5 URIs")
        u2 = smoke("Hassan II", 5, "s2")
        _log(f"[step5_addr] smoke_2 uris={u2}")

        _log("[step5_addr] Smoke 3: embed 'rue Souissi' -> top-5 URIs")
        u3 = smoke("rue Souissi", 5, "s3")
        _log(f"[step5_addr] smoke_3 uris={u3}")

        ok_anfa = u1 and ("boulevard_anfa" in (u1[0] or "").lower() or any(
            "boulevard_anfa" in (u or "").lower() for u in u1
        ))
        ok_hassan = any("hassan_ii" in (u or "").lower() for u in u2)
        ok_souissi = any("souissi" in (u or "").lower() for u in u3)
        _log(
            f"[step5_addr] Acceptance patterns: "
            f"boulevard_anfa_in_top3={ok_anfa} hassan_ii_in_top5={ok_hassan} souissi_in_top5={ok_souissi}"
        )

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
