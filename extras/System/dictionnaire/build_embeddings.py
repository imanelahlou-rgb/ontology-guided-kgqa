"""
Encode normalized KG dictionary entries into dense embeddings for semantic retrieval.

Uses the shared sentence-transformer from config with cosine-normalized vectors.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
import re
from datetime import datetime, timezone
from pathlib import Path
from collections import defaultdict
from typing import Any

import numpy as np
import torch
from rdflib import Graph, URIRef, RDF, RDFS, OWL
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from config import EMBEDDING_MODEL_NAME
from kg_config import KG_PATH, ensure_kg_file_exists
from dictionnaire.dictionary_id_aliases import (
    emit_deterministic_id_alias_rows,
    uri_local_name,
    variants_from_local_name,
)
from dictionnaire.shared_normalize import normalize_text

BATCH_SIZE = 128
_ADDRESS_PROPERTY_LOCAL_NAMES = {"hasStreet", "hasBuilding", "hasPostalCode", "hasCity"}
_ADDRESS_PROPERTY_TEXT_KEYS = {"street", "building", "postalcode", "city"}


def load_dictionary(path: str) -> list[dict[str, Any]]:
    path_p = Path(path)
    entries: list[dict[str, Any]] = []
    with path_p.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entries.append(json.loads(line))
    return entries


def flatten_entries(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for entry in entries:
        uri = entry.get("uri")
        if not uri:
            continue
        entity_type = entry.get("type")
        type_hint = entity_type if entity_type is not None else None
        label = str(entry.get("label", "") or "")
        description = str(entry.get("description") or "")

        aliases = entry.get("aliases") or []
        if not isinstance(aliases, list):
            aliases = []

        by_lemma: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
        for alias in aliases:
            if not isinstance(alias, dict):
                continue
            lemma = str(alias.get("lemma_normalized") or "").strip()
            if not lemma:
                continue
            by_lemma[lemma].append(alias)

        for lemma, alias_objs in by_lemma.items():
            surfaces: list[str] = []
            sources_seen: list[str] = []
            for ao in alias_objs:
                sn = str(ao.get("surface_normalized") or "").strip()
                if sn and sn not in surfaces:
                    surfaces.append(sn)
                src = str(ao.get("source", "") or "")
                if src and src not in sources_seen:
                    sources_seen.append(src)

            priority = ["label", "kg_altLabel", "llm"]
            dominant_source = next(
                (s for s in priority if s in sources_seen),
                sources_seen[0] if sources_seen else "alias",
            )

            original_text = next(
                (
                    str(ao.get("surface_raw", "")).strip()
                    for ao in alias_objs
                    if str(ao.get("surface_raw", "")).strip()
                ),
                lemma,
            )

            row: dict[str, Any] = {
                "uri": uri,
                "text": lemma,
                "original_text": original_text,
                "source": dominant_source,
                "surfaces": surfaces,
                "sources_aggregated": sources_seen,
                "label": label,
                "description": description,
            }
            if type_hint is not None:
                row["type_hint"] = type_hint
            rows.append(row)

        label_norm = str(entry.get("label_normalized") or "")
        raw_syns: list[str] = []
        for alias in aliases:
            if not isinstance(alias, dict):
                continue
            sn = str(alias.get("surface_normalized") or "").strip()
            if sn:
                raw_syns.append(sn)

        for local_txt in variants_from_local_name(uri_local_name(str(uri))):
            if not local_txt:
                continue
            row_ul: dict[str, Any] = {
                "uri": uri,
                "text": local_txt,
                "original_text": local_txt,
                "source": "uri_local",
                "surfaces": [local_txt],
                "sources_aggregated": ["uri_local"],
                "label": label,
                "description": description,
            }
            if type_hint is not None:
                row_ul["type_hint"] = type_hint
            rows.append(row_ul)

        for extra in emit_deterministic_id_alias_rows(
            uri=str(uri),
            label_normalized=label_norm,
            synonyms_normalized=raw_syns,
        ):
            row = {
                "uri": uri,
                "text": extra["text"],
                "original_text": extra["original_text"],
                "source": extra["source"],
                "surfaces": [str(extra["text"])],
                "sources_aggregated": [str(extra["source"])],
                "label": label,
                "description": description,
            }
            if type_hint is not None:
                row["type_hint"] = type_hint
            rows.append(row)

    return rows


def _default_ttl_path() -> Path | None:
    try:
        return ensure_kg_file_exists()
    except FileNotFoundError:
        return KG_PATH


def _uri_local_name(uri: str) -> str:
    if "#" in uri:
        return uri.rsplit("#", 1)[-1]
    return uri.rsplit("/", 1)[-1]


def _normalize_property_for_source(local_name: str) -> str:
    no_prefix = local_name[3:] if local_name.startswith("has") else local_name
    return re.sub(r"[^a-z0-9]+", "", no_prefix.lower())


def _extract_address_literal_rows(*, ttl_path: Path) -> list[dict[str, Any]]:
    g = Graph()
    g.parse(ttl_path)
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()

    for s, p, o in g:
        if not isinstance(s, URIRef) or not isinstance(p, URIRef):
            continue
        p_local = _uri_local_name(str(p))
        if p_local not in _ADDRESS_PROPERTY_LOCAL_NAMES:
            continue
        if isinstance(o, URIRef):
            continue
        raw = str(o).strip()
        if not raw:
            continue
        normalized = normalize_text(raw)
        if not normalized:
            continue
        src_key = _normalize_property_for_source(p_local)
        if src_key not in _ADDRESS_PROPERTY_TEXT_KEYS:
            continue
        key = (str(s), p_local, normalized)
        if key in seen:
            continue
        seen.add(key)
        out.append(
            {
                "uri": str(s),
                "text": normalized,
                "original_text": raw,
                "source": f"address_literal::{src_key}",
                "type_hint": "instance",
                "address_property": p_local,
            }
        )
    return out


def get_type_hint(uri: str, graph: Graph) -> str:
    u = URIRef(uri)
    if (u, RDF.type, OWL.ObjectProperty) in graph:
        return "property"
    if (u, RDF.type, OWL.DatatypeProperty) in graph:
        return "property"
    if (u, RDF.type, RDF.Property) in graph:
        return "property"
    if (u, RDFS.domain, None) in graph or (u, RDFS.range, None) in graph:
        return "property"
    if (u, RDF.type, OWL.Class) in graph:
        return "class"
    if (u, RDF.type, RDFS.Class) in graph:
        return "class"
    if (u, RDFS.subClassOf, None) in graph or (None, RDFS.subClassOf, u) in graph:
        return "class"
    for obj in graph.objects(u, RDF.type):
        if obj not in (OWL.ObjectProperty, OWL.DatatypeProperty, RDF.Property, OWL.Class, RDFS.Class):
            return "instance"
    return "instance"


def _dedupe_uri_text(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str, str]] = set()
    out: list[dict[str, Any]] = []
    for row in rows:
        key = (row["uri"], row["text"])
        if key in seen:
            continue
        seen.add(key)
        out.append(row)
    return out


def debug_print_rows_for_uri_substring(rows: list[dict[str, Any]], uri_substring: str) -> None:
    """Print deduped row count and distinct embedded texts for URIs matching a substring."""
    if not uri_substring.strip():
        return
    needle = uri_substring.strip()
    by_uri: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        u = str(r.get("uri", ""))
        if needle in u:
            by_uri[u].append(r)
    if not by_uri:
        print(f"[debug] No URI contains substring {needle!r}.")
        return
    for uri in sorted(by_uri.keys()):
        rs = by_uri[uri]
        texts = sorted({r["text"] for r in rs})
        sources_by_text: dict[str, set[str]] = defaultdict(set)
        for r in rs:
            sources_by_text[r["text"]].add(str(r.get("source", "")))
        print(f"[debug] URI ({len(texts)} unique texts / {len(rs)} rows): {uri}")
        for t in texts:
            src = ",".join(sorted(sources_by_text[t]))
            print(f"     - {t!r}  [{src}]")


def compute_dictionary_hash(rows: list[dict[str, Any]]) -> str:
    canonical = [
        [r["uri"], r["text"], r.get("type_hint"), r["source"]]
        for r in sorted(
            rows,
            key=lambda x: (x["uri"], x["text"], str(x.get("type_hint")), x["source"]),
        )
    ]
    payload = json.dumps(canonical, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_metadata(path: str) -> dict[str, Any] | None:
    path_p = Path(path)
    if not path_p.is_file():
        return None
    try:
        with path_p.open(encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def save_metadata(path: str, meta: dict[str, Any]) -> None:
    path_p = Path(path)
    path_p.parent.mkdir(parents=True, exist_ok=True)
    with path_p.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
        f.write("\n")


def build_dictionary_embeddings(
    input_path: str,
    output_path: str,
    *,
    batch_size: int = BATCH_SIZE,
    model_name: str = EMBEDDING_MODEL_NAME,
    debug_uri_substring: str | None = None,
) -> dict[str, Any]:
    entries = load_dictionary(input_path)
    n_entries = len(entries)

    flat = flatten_entries(entries)
    ttl_path = _default_ttl_path()
    type_graph: Graph | None = None
    type_hint_cache: dict[str, str] = {}
    if ttl_path is not None and ttl_path.is_file():
        try:
            type_graph = Graph()
            type_graph.parse(ttl_path)
        except Exception as exc:
            print(f"[warn] Could not load TTL for type_hint extraction ({ttl_path}): {exc}")
            type_graph = None
    if ttl_path is not None:
        try:
            flat.extend(_extract_address_literal_rows(ttl_path=ttl_path))
        except Exception as exc:
            print(f"[warn] Could not extract address literals from TTL ({ttl_path}): {exc}")
    n_before_dedup = len(flat)
    deduped = _dedupe_uri_text(flat)
    n_after_dedup = len(deduped)

    if debug_uri_substring:
        debug_print_rows_for_uri_substring(deduped, debug_uri_substring)

    texts = [r["text"] for r in deduped]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(model_name, device=device)

    all_embeddings: list[np.ndarray] = []
    with torch.no_grad():
        for start in tqdm(
            range(0, len(texts), batch_size),
            desc="Encoding batches",
            unit="batch",
        ):
            batch = texts[start : start + batch_size]
            emb = model.encode(
                batch,
                batch_size=len(batch),
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
            all_embeddings.append(np.asarray(emb, dtype=np.float32))

    stacked = np.vstack(all_embeddings)
    embed_dim = int(stacked.shape[1])

    result: list[dict[str, Any]] = []
    n_with_hint = 0
    for row, vec in zip(deduped, stacked):
        uri = str(row["uri"])
        row_type_hint = row.get("type_hint")
        if uri not in type_hint_cache:
            if row_type_hint is not None:
                type_hint_cache[uri] = str(row_type_hint)
            elif type_graph is not None:
                type_hint_cache[uri] = get_type_hint(uri, type_graph)
            else:
                type_hint_cache[uri] = "instance"
        rec: dict[str, Any] = {
            "uri": uri,
            "text": row["text"],
            "original_text": row["original_text"],
            "source": row["source"],
            "embedding": vec,
            "type_hint": type_hint_cache[uri],
            "label": str(row.get("label", "") or ""),
            "description": str(row.get("description", "") or ""),
            "surfaces": [str(s) for s in (row.get("surfaces") or [])],
            "sources_aggregated": [str(s) for s in (row.get("sources_aggregated") or [])],
        }
        n_with_hint += 1
        if row.get("address_property") is not None:
            rec["address_property"] = row["address_property"]
        result.append(rec)

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("wb") as f:
        pickle.dump(result, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"Dictionary entries: {n_entries}")
    print(f"Texts (label + aliases) before deduplication: {n_before_dedup}")
    print(f"Texts after (uri, normalized text) deduplication: {n_after_dedup}")
    counts = defaultdict(int)
    for r in deduped:
        counts[str(r["uri"])] += 1
    multi = sum(1 for c in counts.values() if c > 1)
    per_uri = list(counts.values())
    rmin, rmax, ravg = (0, 0, 0.0)
    if per_uri:
        rmin = min(per_uri)
        rmax = max(per_uri)
        ravg = sum(per_uri) / len(per_uri)
    print(f"URIs with >1 embedded text row: {multi} (of {len(counts)} URIs)")
    print(f"Embedded texts per URI: min={rmin}, max={rmax}, mean={ravg:.2f}")
    print(f"Rows with optional type_hint: {n_with_hint} (final KG typing is post-linking only)")
    print(f"Embedding dimension: {embed_dim}")
    print(f"Device: {device}")
    print(f"Wrote {len(result)} records to {out_p.resolve()}")
    if result:
        print(f"Example record keys: {sorted(result[0].keys())}")
        ex = {k: v for k, v in result[0].items() if k != "embedding"}
        print(f"Example record (no embedding): {ex}")
    assert all("type" not in r for r in result), "pickle must not store final ``type``"

    return {
        "n_entries": n_entries,
        "n_before_dedup": n_before_dedup,
        "n_after_dedup": n_after_dedup,
        "embedding_dimension": embed_dim,
    }


def build_or_refresh_dictionary_embeddings(
    input_path: str,
    output_path: str,
    meta_path: str | None = None,
    *,
    batch_size: int = BATCH_SIZE,
    model_name: str = EMBEDDING_MODEL_NAME,
    force_rebuild: bool = False,
    debug_uri_substring: str | None = None,
) -> None:
    out_p = Path(output_path)
    meta_p = Path(meta_path) if meta_path else out_p.with_name(
        "kg_merged_embeddings_meta.json"
    )

    entries = load_dictionary(input_path)
    flat = flatten_entries(entries)
    deduped = _dedupe_uri_text(flat)
    dictionary_hash = compute_dictionary_hash(deduped)

    existing = load_metadata(str(meta_p))
    if (
        not force_rebuild
        and existing is not None
        and existing.get("dictionary_hash") == dictionary_hash
    ):
        print("Embeddings are already up to date. Skipping rebuild.")
        return
    if force_rebuild:
        print("Force rebuild enabled: regenerating embeddings regardless of metadata hash.")

    stats = build_dictionary_embeddings(
        input_path,
        output_path,
        batch_size=batch_size,
        model_name=model_name,
        debug_uri_substring=debug_uri_substring,
    )

    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    save_metadata(
        str(meta_p),
        {
            "model_name": model_name,
            "dictionary_path": input_path,
            "dictionary_hash": dictionary_hash,
            "total_dictionary_entries": stats["n_entries"],
            "total_text_rows": stats["n_after_dedup"],
            "embedding_dimension": stats["embedding_dimension"],
            "created_at_utc": created_at,
            "embedding_record_schema": (
                "uri, text (lemma_normalized), original_text, source, embedding, "
                "surfaces (list), sources_aggregated (list), label, description; "
                "optional type_hint, address_property"
            ),
        },
    )
    print(f"Wrote metadata to {meta_p.resolve()}")


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Build or refresh dictionary embeddings for retrieval."
    )
    parser.add_argument(
        "--input",
        default=str(root / "kg_enriched_merged.jsonl"),
        help="Input normalized dictionary JSONL path.",
    )
    parser.add_argument(
        "--output",
        default=str(root / "kg_merged_embeddings.pkl"),
        help="Output embedding pickle path.",
    )
    parser.add_argument(
        "--meta",
        default=str(root / "kg_merged_embeddings_meta.json"),
        help="Output metadata JSON path.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help=f"Encoding batch size (default: {BATCH_SIZE}).",
    )
    parser.add_argument(
        "--force-rebuild",
        action="store_true",
        help="Force embedding rebuild even if metadata hash says up-to-date.",
    )
    parser.add_argument(
        "--debug-uri-substring",
        default=None,
        metavar="SUBSTRING",
        help=(
            "After flatten+dedupe, print all embedded texts for URIs containing this substring "
            '(e.g. "Household_Rabat_36").'
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    build_or_refresh_dictionary_embeddings(
        input_path=args.input,
        output_path=args.output,
        meta_path=args.meta,
        batch_size=args.batch_size,
        model_name=EMBEDDING_MODEL_NAME,
        force_rebuild=args.force_rebuild,
        debug_uri_substring=args.debug_uri_substring,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
