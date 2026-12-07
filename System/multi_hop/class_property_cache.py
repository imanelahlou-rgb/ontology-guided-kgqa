"""Persistent cache for class-level property retrieval in multi-hop KGQA."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import rdflib
from rdflib.namespace import RDF


class ClassPropertyCache:
    """Cache outgoing/incoming properties for class URIs with ontology hash validation."""

    def __init__(self, cache_path: Path, ontology_path: Path) -> None:
        """Initialize the cache and load persistent state once.

        Args:
            cache_path: Path to the JSON cache file storing class property entries.
            ontology_path: Path to the ontology Turtle file used to compute properties.

        Returns:
            None.

        Raises:
            FileNotFoundError: If ``ontology_path`` does not exist.
            RuntimeError: If the ontology cannot be parsed.

        I/O side effects:
            - Reads the ontology file to compute its SHA256.
            - Reads/parses the ontology into an in-memory RDF graph.
            - Reads cache JSON if present.
            - May overwrite cache JSON when ontology hash mismatches persisted entries.
        """
        self.cache_path = Path(cache_path)
        self.ontology_path = Path(ontology_path)
        if not self.ontology_path.exists():
            raise FileNotFoundError(f"Ontology file not found: {self.ontology_path}")

        self._hits = 0
        self._misses = 0
        self._ontology_hash = self._compute_ontology_hash()
        self._graph = rdflib.Graph()
        try:
            self._graph.parse(str(self.ontology_path))
        except Exception as exc:  # pragma: no cover - defensive wrapper
            raise RuntimeError(f"Failed to parse ontology: {self.ontology_path}") from exc

        self._cache_data: dict[str, dict[str, Any]] = {}
        self._load_cache_once()

    def get(self, class_uri: str) -> dict[str, list[str]]:
        """Return cached outgoing/incoming properties for a class URI.

        Args:
            class_uri: The class URI string used as cache key.

        Returns:
            A dictionary with exactly two keys:
            ``{"outgoing": [...], "incoming": [...]}``.

        Raises:
            ValueError: If ``class_uri`` is empty.

        I/O side effects:
            - On cache miss, executes SPARQL queries over the loaded ontology graph.
            - On cache miss, writes updated cache JSON to disk incrementally.
        """
        key = str(class_uri).strip()
        if not key:
            raise ValueError("class_uri must be a non-empty string")

        cached = self._cache_data.get(key)
        if cached and cached.get("ontology_hash") == self._ontology_hash:
            self._hits += 1
            return {
                "outgoing": list(cached.get("outgoing") or []),
                "incoming": list(cached.get("incoming") or []),
            }

        self._misses += 1
        computed = self._compute_class_properties(key)
        self._cache_data[key] = {
            "outgoing": computed["outgoing"],
            "incoming": computed["incoming"],
            "computed_at": datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
            "ontology_hash": self._ontology_hash,
        }
        self._write_cache()
        return computed

    def invalidate(self) -> None:
        """Drop all cached entries for the current cache file.

        Args:
            None.

        Returns:
            None.

        Raises:
            None.

        I/O side effects:
            - Overwrites the cache JSON file with an empty object.
        """
        self._cache_data = {}
        self._write_cache()

    def stats(self) -> dict[str, int]:
        """Return current session cache counters.

        Args:
            None.

        Returns:
            Dictionary with ``hits`` and ``misses`` integer counters.

        Raises:
            None.

        I/O side effects:
            None.
        """
        return {"hits": self._hits, "misses": self._misses}

    def _compute_ontology_hash(self) -> str:
        digest = hashlib.sha256()
        with self.ontology_path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(65536), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _load_cache_once(self) -> None:
        if not self.cache_path.exists():
            self._cache_data = {}
            return

        try:
            loaded = json.loads(self.cache_path.read_text(encoding="utf-8"))
        except Exception:
            self._cache_data = {}
            return

        if not isinstance(loaded, dict):
            self._cache_data = {}
            return

        self._cache_data = {
            str(k): v for k, v in loaded.items() if isinstance(v, dict)
        }
        if self._cache_data and any(
            entry.get("ontology_hash") != self._ontology_hash
            for entry in self._cache_data.values()
        ):
            self.invalidate()

    def _write_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(
            json.dumps(self._cache_data, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    def _compute_class_properties(self, class_uri: str) -> dict[str, list[str]]:
        class_ref = rdflib.URIRef(class_uri)
        outgoing_properties: set[str] = set()
        incoming_properties: set[str] = set()

        outgoing_query = """
        SELECT DISTINCT ?p WHERE {
          ?s rdf:type ?class_uri .
          ?s ?p ?o .
        }
        """
        incoming_query = """
        SELECT DISTINCT ?p WHERE {
          ?s rdf:type ?class_uri .
          ?o ?p ?s .
        }
        """

        for row in self._graph.query(
            outgoing_query,
            initNs={"rdf": RDF},
            initBindings={"class_uri": class_ref},
        ):
            p = row[0] if row else None
            if isinstance(p, rdflib.URIRef):
                outgoing_properties.add(str(p))

        for row in self._graph.query(
            incoming_query,
            initNs={"rdf": RDF},
            initBindings={"class_uri": class_ref},
        ):
            p = row[0] if row else None
            if isinstance(p, rdflib.URIRef):
                incoming_properties.add(str(p))

        return {
            "outgoing": sorted(outgoing_properties),
            "incoming": sorted(incoming_properties),
        }
