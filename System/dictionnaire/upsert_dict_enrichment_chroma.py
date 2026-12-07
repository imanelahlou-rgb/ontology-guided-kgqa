"""
Targeted dictionary enrichment + Chroma upsert (female/male, vaccinated, at risk).

Does not rebuild the collection — upserts only new/updated lemma rows.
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

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

DICT_PATH = Path(__file__).resolve().parent / "kg_dictionary.jsonl"
AUDIT_PATH = _system_pkg_parent / "diagnostics" / "dict_enrichment_verification.jsonl"
SOURCE_PRIORITY = {"label": 3, "manual": 2, "dataset": 2, "llm": 1}

FEMALE_URI = "http://ontology.eil.utoronto.ca/icity/Person/female"
MALE_URI = "http://ontology.eil.utoronto.ca/icity/Person/male"
VACCINATED_URI = "http://ontology.eil.utoronto.ca/icity/COVID#hasBeenVaccinated"
PERSON_AT_RISK_URI = "http://ontology.eil.utoronto.ca/icity/COVID#PersonAtRisk"

FEMALE_ALIASES = [
    "female",
    "female person",
    "female persons",
    "woman",
    "women",
    "girl",
    "feminine",
    "is female",
    "sex female",
    "female sex",
    "how many female",
    "female individuals",
    "female patient",
    "female patients",
]

MALE_ALIASES = [
    "male",
    "male person",
    "male persons",
    "man",
    "men",
    "boy",
    "masculine",
    "is male",
    "sex male",
    "male sex",
    "how many male",
    "male individuals",
    "male patient",
    "male patients",
]

VACCINATED_ALIASES = [
    "vaccinated",
    "has been vaccinated",
    "received vaccination",
    "got vaccinated",
    "vaccination record",
    "vaccinated person",
    "persons vaccinated",
    "how many vaccinated",
    "have been vaccinated",
    "received a vaccine",
    "got a vaccine",
    "vaccination",
]

PERSON_AT_RISK_ALIASES = [
    "person at risk",
    "persons at risk",
    "at risk",
    "people at risk",
    "risk person",
    "high risk",
    "at-risk person",
    "vulnerable person",
    "vulnerable persons",
    "PersonAtRisk",
]

TEST_QUERIES: dict[str, str] = {
    "female": FEMALE_URI,
    "female persons": FEMALE_URI,
    "male": MALE_URI,
    "vaccinated": VACCINATED_URI,
    "has been vaccinated": VACCINATED_URI,
    "at risk": PERSON_AT_RISK_URI,
    "persons at risk": PERSON_AT_RISK_URI,
}


def _log(msg: str) -> None:
    print(msg, flush=True)


def stable_id(uri: str, lemma_normalized: str) -> str:
    return hashlib.sha1((uri + "||" + lemma_normalized).encode("utf-8")).hexdigest()[:16]


def _load_dictionary(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Dictionary not found: {path}")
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


def _build_aliases(alias_surfaces: list[str], *, label: str) -> list[dict]:
    dedup_by_lemma: dict[str, dict] = {}
    surfaces = [label] + [a for a in alias_surfaces if normalize_text(a) != normalize_text(label)]
    for alias in surfaces:
        source = "label" if normalize_text(alias) == normalize_text(label) else "manual"
        alias_obj = {
            "surface_raw": alias,
            "source": source,
            "surface_normalized": normalize_text(alias),
            "lemma_normalized": normalize_and_lemmatize_text(alias),
        }
        lemma_key = alias_obj["lemma_normalized"]
        if not lemma_key:
            _log(f"[warn] Empty lemma for alias={alias!r}; skipping")
            continue
        current = dedup_by_lemma.get(lemma_key)
        if current is None:
            dedup_by_lemma[lemma_key] = alias_obj
            continue
        curr_score = SOURCE_PRIORITY.get(current.get("source", ""), 0)
        new_score = SOURCE_PRIORITY.get(source, 0)
        if new_score >= curr_score:
            dedup_by_lemma[lemma_key] = alias_obj
    return list(dedup_by_lemma.values())


def _merge_aliases_into_row(row: dict, new_aliases: list[dict]) -> bool:
    existing_lemmas = {
        (a.get("lemma_normalized") or "").strip() for a in row.get("aliases", [])
    }
    updated = False
    for alias in new_aliases:
        lemma = (alias.get("lemma_normalized") or "").strip()
        if lemma and lemma not in existing_lemmas:
            row.setdefault("aliases", []).append(alias)
            existing_lemmas.add(lemma)
            updated = True
    return updated


def _new_female_entity() -> dict:
    label = "female"
    return {
        "uri": FEMALE_URI,
        "label": label,
        "type": "named_individual",
        "parent_class_uri": None,
        "description": "Named individual for female sex filter on Person.",
        "aliases": _build_aliases(FEMALE_ALIASES, label=label),
        "declared_in_ttl": False,
        "label_normalized": normalize_text(label),
        "bundle": "person_identity",
        "domain": "person:Person",
        "property": "person:hasSex",
    }


def _new_male_entity() -> dict:
    label = "male"
    return {
        "uri": MALE_URI,
        "label": label,
        "type": "named_individual",
        "parent_class_uri": None,
        "description": "Named individual for male sex filter on Person.",
        "aliases": _build_aliases(MALE_ALIASES, label=label),
        "declared_in_ttl": False,
        "label_normalized": normalize_text(label),
        "bundle": "person_identity",
        "domain": "person:Person",
        "property": "person:hasSex",
    }


def _patch_dictionary(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Return (updated_rows, entities_to_upsert_in_chroma)."""
    by_uri = {row.get("uri"): row for row in rows}
    upsert_entities: list[dict] = []

    for uri, builder, alias_list in (
        (FEMALE_URI, _new_female_entity, FEMALE_ALIASES),
        (MALE_URI, _new_male_entity, MALE_ALIASES),
    ):
        if uri in by_uri:
            _log(f"[dict] URI already present: {uri}")
        else:
            entity = builder()
            rows.append(entity)
            by_uri[uri] = entity
            upsert_entities.append(entity)
            _log(f"[dict] Appended new entry {uri}")

    vacc_row = by_uri.get(VACCINATED_URI)
    if vacc_row is None:
        raise RuntimeError(f"Expected dictionary row missing: {VACCINATED_URI}")
    if str(vacc_row.get("type", "")).strip().lower() == "instance":
        vacc_row["type"] = "property"
        _log(f"[dict] Fixed type instance -> property for {VACCINATED_URI}")
    new_vacc_aliases = _build_aliases(VACCINATED_ALIASES, label=str(vacc_row.get("label", "has been vaccinated")))
    if _merge_aliases_into_row(vacc_row, new_vacc_aliases):
        _log(f"[dict] Merged vaccination aliases into {VACCINATED_URI}")
    upsert_entities.append(vacc_row)

    risk_row = by_uri.get(PERSON_AT_RISK_URI)
    if risk_row is None:
        raise RuntimeError(f"Expected dictionary row missing: {PERSON_AT_RISK_URI}")
    new_risk_aliases = _build_aliases(PERSON_AT_RISK_ALIASES, label=str(risk_row.get("label", "Person At Risk")))
    if _merge_aliases_into_row(risk_row, new_risk_aliases):
        _log(f"[dict] Merged PersonAtRisk aliases into {PERSON_AT_RISK_URI}")
    upsert_entities.append(risk_row)

    return rows, upsert_entities


def _build_chroma_rows(entity: dict) -> list[tuple[str, str, dict]]:
    uri = entity["uri"]
    label = entity.get("label", "")
    etype = entity.get("type", "")
    description = entity.get("description", "") or ""
    bundle = entity.get("bundle", "") or ""
    domain = entity.get("domain", "") or ""
    prop = entity.get("property", "") or ""
    range_val = entity.get("range", "") or ""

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
        metadata: dict[str, str] = {
            "uri": uri,
            "label": label,
            "type": etype,
            "surfaces": surfaces,
            "description": description,
        }
        if bundle:
            metadata["bundle"] = bundle
        if domain:
            metadata["domain"] = domain
        if prop:
            metadata["property"] = prop
        if range_val:
            metadata["range"] = range_val
        documents_data.append((doc_id, lemma_normalized, metadata))
    return documents_data


def _upsert_chroma(
    documents_data: list[tuple[str, str, dict]],
    *,
    persist_directory: Path,
) -> None:
    if not documents_data:
        raise RuntimeError("No Chroma documents to upsert")

    logger.info("Using embedding model: %s", EMBEDDING_MODEL_NAME)
    _log(f"[chroma] Using embedding model: {EMBEDDING_MODEL_NAME}")

    uninstall_hnsw = install_persistent_hnsw_stop_finalize_patch()
    try:
        client, collection = get_or_create_collection_for_index(
            persist_directory,
            default_collection_name(),
            reset_collection=False,
            phase="upsert-dict-enrichment",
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

        sample_emb = embeddings[0]
        collection.query(query_embeddings=[sample_emb], n_results=1, include=["distances"])

        resolved = persist_directory.resolve()
        flush_persistent_chroma_after_upserts(client, resolved, emit=_log)
        explicit_client_persist(client, emit=_log)
    finally:
        uninstall_hnsw()


def _rank_for_uri(results: dict, target_uri: str, *, top_k: int = 3) -> tuple[int, list[dict]]:
    metas = (results.get("metadatas") or [[]])[0]
    docs = (results.get("documents") or [[]])[0]
    dists = (results.get("distances") or [[]])[0]
    top_results: list[dict] = []
    rank = 0
    for idx, meta in enumerate(metas[:top_k], start=1):
        uri = str(meta.get("uri", ""))
        doc = docs[idx - 1] if idx - 1 < len(docs) else ""
        dist = dists[idx - 1] if idx - 1 < len(dists) else None
        top_results.append({"uri": uri, "document": doc, "distance": dist})
        if rank == 0 and uri == target_uri:
            rank = idx
    return rank, top_results


def _verify_and_log(*, persist_directory: Path) -> None:
    collection = get_collection_for_query(
        persist_directory, default_collection_name(), phase="verify-enrichment"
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
            rank, top_results = _rank_for_uri(results, expected_uri, top_k=3)
            passed = 0 < rank <= 3
            record = {
                "timestamp_utc": ts,
                "embedding_model": EMBEDDING_MODEL_NAME,
                "query": query,
                "query_lemmatized": query_lemma,
                "expected_uri": expected_uri,
                "top_results": top_results,
                "rank_in_top3": rank if rank else None,
                "passed": passed,
            }
            audit.write(json.dumps(record, ensure_ascii=False) + "\n")
            _log(
                f"[verify] query={query!r} lemma={query_lemma!r} "
                f"rank={rank or 'MISSING'} passed={passed} top={top_results}"
            )
            if not passed:
                failures.append(query)

    if failures:
        raise RuntimeError(
            f"Verification failed: expected URI not in top-3 for: {failures}. "
            f"See {AUDIT_PATH}"
        )
    _log(f"[verify] All queries passed; audit log: {AUDIT_PATH}")


def main() -> int:
    persist_directory = resolve_persist_directory(None)
    if not (persist_directory / "chroma.sqlite3").is_file():
        raise FileNotFoundError(
            f"Chroma persist directory not found or empty: {persist_directory.resolve()}. "
            "Run the main index build first."
        )

    _log(f"[upsert] persist_directory={persist_directory.resolve()}")
    _log(f"[upsert] dictionary={DICT_PATH}")

    rows = _load_dictionary(DICT_PATH)
    rows, entities = _patch_dictionary(rows)
    _write_dictionary(DICT_PATH, rows)

    documents_data: list[tuple[str, str, dict]] = []
    for entity in entities:
        documents_data.extend(_build_chroma_rows(entity))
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
