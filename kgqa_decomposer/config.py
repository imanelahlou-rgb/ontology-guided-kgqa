"""Static configuration for the KGQA decomposer package."""

from __future__ import annotations

from pathlib import Path

PREFIXES: dict[str, str] = {
    "covid": "http://ontology.eil.utoronto.ca/icity/COVID#",
    "person": "http://ontology.eil.utoronto.ca/icity/Person/",
    "icity-household": "http://ontology.eil.utoronto.ca/icity/Household/",
    "gci-shelters-owl": "http://ontology.eil.utoronto.ca/GCI/Shelters/GCI-Shelters.owl#",
    "icontact-owl": "http://ontology.eil.utoronto.ca/icontact.owl#",
    "schema1": "http://schema.org/",
    "codo": "https://w3id.org/codo#",
    "change": "http://ontology.eil.utoronto.ca/icity/Change/",
    "time": "http://www.w3.org/2006/time#",
    "activity": "http://ontology.eil.utoronto.ca/icity/Activity/",
    "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "xsd": "http://www.w3.org/2001/XMLSchema#",
    "owl": "http://www.w3.org/2002/07/owl#",
}

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_TTL_PATH = ROOT_DIR / "Application" / "ontology" / "covid_inferred.ttl"
DEFAULT_BUNDLES_PATH = ROOT_DIR / "data" / "bundles.json"
DEFAULT_LOGS_PATH = ROOT_DIR / "logs" / "llm_calls.jsonl"

