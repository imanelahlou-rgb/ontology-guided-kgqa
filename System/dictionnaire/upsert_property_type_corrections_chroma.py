"""
Fix mis-typed OWL properties in kg_dictionary.jsonl and upsert corrected rows into Chroma.

Targets properties that must be typed ``property`` (not ``instance``) and adds missing
surface aliases such as ``vaccinated`` / ``covid test`` for functional typing coverage.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sys
import time
import traceback
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from rdflib import Graph, URIRef
from rdflib.namespace import OWL, RDF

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
    default_collection_name,
    explicit_client_persist,
    flush_persistent_chroma_after_upserts,
    get_collection_for_query,
    get_or_create_collection_for_index,
    install_persistent_hnsw_stop_finalize_patch,
    resolve_persist_directory,
)
from dictionnaire.embedding_config import EMBEDDING_MODEL_NAME, load_embedding_model
from dictionnaire.lemmatization_shared import normalize_and_lemmatize_text
from dictionnaire.shared_normalize import normalize_text
from kg_config import KG_PATH

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

DICT_PATH = Path(__file__).resolve().parent / "kg_dictionary.jsonl"
AUDIT_PATH = _system_pkg_parent / "diagnostics" / "property_type_corrections_verification.jsonl"
SOURCE_PRIORITY = {"label": 3, "manual": 2, "dataset": 2, "llm": 1}

PROPERTY_URIS = (
    "http://ontology.eil.utoronto.ca/icity/COVID#hasBeenVaccinated",
    "http://ontology.eil.utoronto.ca/icity/COVID#hasCovidTest",
    "http://ontology.eil.utoronto.ca/icity/COVID#hasState",
    "http://ontology.eil.utoronto.ca/icity/COVID#hasContact",
    "http://ontology.eil.utoronto.ca/icity/COVID#isFreeSymptom",
)

EXTRA_ALIASES: dict[str, list[str]] = {
    "http://ontology.eil.utoronto.ca/icity/COVID#hasBeenVaccinated": [
        "vaccinated",
        "have been vaccinated",
        "how many vaccinated",
    ],
    "http://ontology.eil.utoronto.ca/icity/COVID#hasCovidTest": [
        "covid test",
        "COVID test",
    ],
}

TEST_QUERIES: dict[str, str] = {
    "vaccinated": "http://ontology.eil.utoronto.ca/icity/COVID#hasBeenVaccinated",
    "covid test": "http://ontology.eil.utoronto.ca/icity/COVID#hasCovidTest",
}


def _log(msg: str) -> None:
    print(msg, flush=True)


def stable_id(uri: str, lemma_normalized: str) -> str:
    return hashlib.sha1((uri + "||" + lemma_normalized).encode("utf-8")).hexdigest()[:16]


def _load_owl_property_uris() -> set[str]:
    graph = Graph()
    graph.parse(str(KG_PATH), format="turtle")
    out: set[str] = set()
    for prop_type in (OWL.ObjectProperty, OWL.DatatypeProperty, OWL.AnnotationProperty):
        for s in graph.subjects(RDF.type, prop_type):
            out.add(str(s))
    return out


def _load_dictionary(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as fin:
        for line in fin:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _write_dictionary(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as fout:
        for row in rows:
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")


def _build_alias(alias: str, *, label: str) -> dict:
    source = "label" if normalize_text(alias) == normalize_text(label) else "manual"
    return {
        "surface_raw": alias,
        "source": source,
        "surface_normalized": normalize_text(alias),
        "lemma_normalized": normalize_and_lemmatize_text(alias),
    }


def _merge_aliases(row: dict, alias_surfaces: list[str]) -> bool:
    label = str(row.get("label", "")).strip()
    existing = {
        (a.get("lemma_normalized") or "").strip()
        for a in row.get("aliases", [])
        if isinstance(a, dict)
    }
    updated = False
    for alias in alias_surfaces:
        obj = _build_alias(alias, label=label)
        lemma = (obj.get("lemma_normalized") or "").strip()
        if lemma and lemma not in existing:
            row.setdefault("aliases", []).append(obj)
            existing.add(lemma)
            updated = True
    return updated


def _patch_dictionary(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    owl_properties = _load_owl_property_uris()
    by_uri = {row.get("uri"): row for row in rows}
    upsert_entities: list[dict] = []

    for uri in PROPERTY_URIS:
        row = by_uri.get(uri)
        if row is None:
            _log(f"[warn] Missing dictionary row for {uri}")
            continue
        changed = False
        if str(row.get("type", "")).strip().lower() == "instance" and uri in owl_properties:
            row["type"] = "property"
            _log(f"[dict] Fixed type instance -> property for {uri}")
            changed = True
        if _merge_aliases(row, EXTRA_ALIASES.get(uri, [])):
            _log(f"[dict] Merged extra aliases into {uri}")
            changed = True
        if changed or uri in PROPERTY_URIS:
            upsert_entities.append(row)

    for row in rows:
        uri = str(row.get("uri", "")).strip()
        if uri in PROPERTY_URIS:
            continue
        if str(row.get("type", "")).strip().lower() != "instance":
            continue
        if uri in owl_properties:
            row["type"] = "property"
            _log(f"[dict] Fixed type instance -> property for {uri}")
            upsert_entities.append(row)

    return rows, upsert_entities


def _build_chroma_rows(entity: dict) -> list[tuple[str, str, dict]]:
    uri = entity["uri"]
    label = entity.get("label", "")
    etype = entity.get("type", "")
    description = entity.get("description", "") or ""

    groups: dict[str, list[dict]] = defaultdict(list)
    for alias in entity.get("aliases", []):
        lemma = (alias.get("lemma_normalized") or "").strip()
        if not lemma:
            continue
        groups[lemma].append(alias)

    documents_data: list[tuple[str, str, dict]] = []
    for lemma_normalized, group in groups.items():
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
        documents_data.append((doc_id, lemma_normalized, metadata))
    return documents_data


def _upsert_chroma(documents_data: list[tuple[str, str, dict]], *, persist_directory: Path) -> None:
    if not documents_data:
        raise RuntimeError("No Chroma documents to upsert")

    uninstall_hnsw = install_persistent_hnsw_stop_finalize_patch()
    try:
        client, collection = get_or_create_collection_for_index(
            persist_directory,
            default_collection_name(),
            reset_collection=False,
            phase="upsert-property-type-corrections",
        )
        model = load_embedding_model()
        ids_batch = [row[0] for row in documents_data]
        documents_batch = [row[1] for row in documents_data]
        metadatas_batch = [row[2] for row in documents_data]
        embeddings = model.encode(
            documents_batch,
            show_progress_bar=False,
            normalize_embeddings=True,
        ).tolist()

        count_before = collection.count()
        collection.upsert(
            ids=ids_batch,
            documents=documents_batch,
            embeddings=embeddings,
            metadatas=metadatas_batch,
        )
        count_after = collection.count()
        _log(
            f"[chroma] Upserted {len(documents_data)} documents "
            f"(count {count_before} -> {count_after}) into {default_collection_name()!r}"
        )

        flush_persistent_chroma_after_upserts(client, persist_directory.resolve(), emit=_log)
        explicit_client_persist(client, emit=_log)
    finally:
        uninstall_hnsw()


def _verify_and_log(*, persist_directory: Path) -> None:
    collection = get_collection_for_query(
        persist_directory, default_collection_name(), phase="verify-property-types"
    )
    model = load_embedding_model()
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).isoformat()
    failures: list[str] = []

    with AUDIT_PATH.open("w", encoding="utf-8") as audit:
        for query, expected_uri in TEST_QUERIES.items():
            query_lemma = normalize_and_lemmatize_text(query) or normalize_text(query)
            query_vec = model.encode(
                [query_lemma], show_progress_bar=False, normalize_embeddings=True
            ).tolist()
            results = collection.query(
                query_embeddings=query_vec,
                n_results=3,
                include=["metadatas", "documents", "distances"],
            )
            metas = (results.get("metadatas") or [[]])[0]
            rank = next(
                (idx for idx, meta in enumerate(metas, start=1) if meta.get("uri") == expected_uri),
                0,
            )
            top_type = metas[0].get("type") if metas else None
            passed = 0 < rank <= 3 and top_type == "property"
            record = {
                "timestamp_utc": ts,
                "query": query,
                "expected_uri": expected_uri,
                "rank_in_top3": rank or None,
                "top_type": top_type,
                "passed": passed,
            }
            audit.write(json.dumps(record, ensure_ascii=False) + "\n")
            _log(f"[verify] query={query!r} rank={rank or 'MISSING'} top_type={top_type} passed={passed}")
            if not passed:
                failures.append(query)

    if failures:
        raise RuntimeError(f"Verification failed for queries: {failures}. See {AUDIT_PATH}")


def main() -> int:
    persist_directory = resolve_persist_directory(None)
    if not (persist_directory / "chroma.sqlite3").is_file():
        raise FileNotFoundError(f"Chroma persist directory not found: {persist_directory.resolve()}")

    rows = _load_dictionary(DICT_PATH)
    rows, entities = _patch_dictionary(rows)
    _write_dictionary(DICT_PATH, rows)

    documents_data: list[tuple[str, str, dict]] = []
    seen_ids: set[str] = set()
    for entity in entities:
        for doc_id, lemma, meta in _build_chroma_rows(entity):
            if doc_id in seen_ids:
                continue
            seen_ids.add(doc_id)
            documents_data.append((doc_id, lemma, meta))

    _log(f"[upsert] Prepared {len(documents_data)} Chroma rows from {len(entities)} entities")
    t0 = time.perf_counter()
    try:
        _upsert_chroma(documents_data, persist_directory=persist_directory)
        _verify_and_log(persist_directory=persist_directory)
    except Exception as exc:
        _log(f"[upsert] FATAL: {type(exc).__name__}: {exc}")
        _log(traceback.format_exc())
        return 1

    _log(f"[upsert] Done in {time.perf_counter() - t0:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
