from __future__ import annotations

from pathlib import Path

from rdflib import Graph

_WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
KG_PATH = (_WORKSPACE_ROOT / "Application" / "ontology" / "covid_inferred.ttl").resolve()

_KG_GRAPH_CACHE: Graph | None = None
_KG_GRAPH_SIGNATURE: str | None = None


def ensure_kg_file_exists() -> Path:
    if not KG_PATH.is_file():
        raise FileNotFoundError(
            f"Knowledge graph file not found at required path: {KG_PATH}"
        )
    return KG_PATH


def _kg_signature(path: Path) -> str:
    stat = path.stat()
    return f"{path}::{int(stat.st_mtime)}::{stat.st_size}"


def load_kg_graph(*, use_cache: bool = True) -> tuple[Graph, str]:
    global _KG_GRAPH_CACHE
    global _KG_GRAPH_SIGNATURE

    kg_path = ensure_kg_file_exists()
    signature = _kg_signature(kg_path)
    if use_cache and _KG_GRAPH_CACHE is not None and _KG_GRAPH_SIGNATURE == signature:
        return _KG_GRAPH_CACHE, signature

    graph = Graph()
    graph.parse(str(kg_path), format="turtle")
    _KG_GRAPH_CACHE = graph
    _KG_GRAPH_SIGNATURE = signature
    return graph, signature
