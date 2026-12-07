"""
Retype / upsert filter_value entries in kg_dictionary.jsonl (Step 3 of filter_value_implementation).

Run from project root with venv_kgqa:
  System\\venv_kgqa\\Scripts\\python.exe System\\dictionnaire\\update_filter_value_dictionary.py
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

_expected_venv = "venv_kgqa"
if _expected_venv not in Path(sys.executable).parts:
    raise RuntimeError(
        f"This script must be run from the {_expected_venv} virtual environment. "
        f"Current Python is: {sys.executable}"
    )

_system_root = Path(__file__).resolve().parent.parent
if str(_system_root) not in sys.path:
    sys.path.insert(0, str(_system_root))

from dictionnaire.lemmatization_shared import normalize_and_lemmatize_text
from dictionnaire.shared_normalize import normalize_text

DICT_PATH = Path(__file__).resolve().parent / "kg_dictionary.jsonl"
BACKUP_PATH = DICT_PATH.with_suffix(".jsonl.bak")

RETYPE_SPECS: dict[str, dict] = {
    "http://ontology.eil.utoronto.ca/icity/Person/female": {
        "property": "person:hasSex",
        "domain": "person:Person",
        "filter_role": "sex",
    },
    "http://ontology.eil.utoronto.ca/icity/Person/male": {
        "property": "person:hasSex",
        "domain": "person:Person",
        "filter_role": "sex",
    },
}

UPSERT_SPECS: list[dict] = [
    {
        "uri": "http://ontology.eil.utoronto.ca/icity/COVID#Positive",
        "label": "Positive",
        "description": "Named individual for positive COVID test result. Used as object of covid:hasResult on CovidTest instances.",
        "property": "covid:hasResult",
        "domain": "covid:CovidTest",
        "filter_role": "test_result",
        "aliases": ["positive", "positive test", "tested positive", "positive result", "positive covid test"],
    },
    {
        "uri": "http://ontology.eil.utoronto.ca/icity/COVID#Negative",
        "label": "Negative",
        "description": "Named individual for negative COVID test result. Used as object of covid:hasResult on CovidTest instances.",
        "property": "covid:hasResult",
        "domain": "covid:CovidTest",
        "filter_role": "test_result",
        "aliases": ["negative", "negative test", "tested negative", "negative result", "negative covid test"],
    },
    {
        "uri": "http://ontology.eil.utoronto.ca/icity/COVID#Casablanca",
        "label": "Casablanca",
        "description": "Named individual for the city of Casablanca. Used as object of covid:hasCity on Address instances.",
        "property": "covid:hasCity",
        "domain": "icontact-owl:Address",
        "filter_role": "city",
        "aliases": ["casablanca", "casa"],
    },
    {
        "uri": "http://ontology.eil.utoronto.ca/icity/COVID#Rabat",
        "label": "Rabat",
        "description": "Named individual for the city of Rabat. Used as object of covid:hasCity on Address instances.",
        "property": "covid:hasCity",
        "domain": "icontact-owl:Address",
        "filter_role": "city",
        "aliases": ["rabat"],
    },
    {
        "uri": "http://ontology.eil.utoronto.ca/icity/COVID#Tangier",
        "label": "Tangier",
        "description": "Named individual for the city of Tangier. Used as object of covid:hasCity on Address instances.",
        "property": "covid:hasCity",
        "domain": "icontact-owl:Address",
        "filter_role": "city",
        "aliases": ["tangier", "tanger"],
    },
    {
        "uri": "http://ontology.eil.utoronto.ca/icity/COVID#Morocco",
        "label": "Morocco",
        "description": "Named individual for the country Morocco. Used as object of covid:hasCountry on Address instances.",
        "property": "covid:hasCountry",
        "domain": "icontact-owl:Address",
        "filter_role": "country",
        "aliases": ["morocco", "maroc"],
    },
    {
        "uri": "https://w3id.org/codo#Cough",
        "label": "Cough",
        "description": "Symptom individual for cough.",
        "property": "codo:hasSymptom",
        "domain": "covid:HealthStateCovid",
        "filter_role": "symptom",
        "aliases": ["cough", "coughing", "tosse"],
    },
    {
        "uri": "https://w3id.org/codo#symptom_concept_0001",
        "label": "Generalized aches and pains",
        "description": "",
        "property": "codo:hasSymptom",
        "domain": "covid:HealthStateCovid",
        "filter_role": "symptom",
        "aliases": ["aches", "pains", "body aches", "generalized aches", "generalized pains", "aches and pains"],
    },
    {
        "uri": "https://w3id.org/codo#symptom_concept_0018",
        "label": "URTI",
        "description": "",
        "property": "codo:hasSymptom",
        "domain": "covid:HealthStateCovid",
        "filter_role": "symptom",
        "aliases": ["URTI", "upper respiratory tract infection", "upper respiratory infection"],
    },
    {
        "uri": "https://w3id.org/codo#symptom_concept_0021",
        "label": "Diarrhea",
        "description": "",
        "property": "codo:hasSymptom",
        "domain": "covid:HealthStateCovid",
        "filter_role": "symptom",
        "aliases": ["diarrhea", "diarrhée", "loose stools"],
    },
    {
        "uri": "https://w3id.org/codo#symptom_concept_0023",
        "label": "Dry cough",
        "description": "",
        "property": "codo:hasSymptom",
        "domain": "covid:HealthStateCovid",
        "filter_role": "symptom",
        "aliases": ["dry cough", "non-productive cough"],
    },
    {
        "uri": "https://w3id.org/codo#symptom_concept_0024",
        "label": "Dyspnea",
        "description": "",
        "property": "codo:hasSymptom",
        "domain": "covid:HealthStateCovid",
        "filter_role": "symptom",
        "aliases": ["dyspnea", "shortness of breath", "difficulty breathing", "breathlessness"],
    },
    {
        "uri": "https://w3id.org/codo#symptom_concept_0025",
        "label": "Hacking cough",
        "description": "",
        "property": "codo:hasSymptom",
        "domain": "covid:HealthStateCovid",
        "filter_role": "symptom",
        "aliases": ["hacking cough"],
    },
    {
        "uri": "https://w3id.org/codo#symptom_concept_0031",
        "label": "Malaise",
        "description": "",
        "property": "codo:hasSymptom",
        "domain": "covid:HealthStateCovid",
        "filter_role": "symptom",
        "aliases": ["malaise", "general discomfort", "feeling unwell"],
    },
    {
        "uri": "https://w3id.org/codo#symptom_concept_0034",
        "label": "Nerve damage",
        "description": "",
        "property": "codo:hasSymptom",
        "domain": "covid:HealthStateCovid",
        "filter_role": "symptom",
        "aliases": ["nerve damage", "neuropathy"],
    },
    {
        "uri": "https://w3id.org/codo#symptom_concept_0035",
        "label": "Pain",
        "description": "",
        "property": "codo:hasSymptom",
        "domain": "covid:HealthStateCovid",
        "filter_role": "symptom",
        "aliases": ["pain"],
    },
    {
        "uri": "https://w3id.org/codo#symptom_concept_0036",
        "label": "Persistent pain in chest",
        "description": "",
        "property": "codo:hasSymptom",
        "domain": "covid:HealthStateCovid",
        "filter_role": "symptom",
        "aliases": ["chest pain", "persistent chest pain", "pain in chest"],
    },
    {
        "uri": "https://w3id.org/codo#symptom_concept_0037",
        "label": "Persistent pressure in chest",
        "description": "",
        "property": "codo:hasSymptom",
        "domain": "covid:HealthStateCovid",
        "filter_role": "symptom",
        "aliases": ["chest pressure", "persistent pressure in chest", "chest tightness"],
    },
    {
        "uri": "https://w3id.org/codo#symptom_concept_0039",
        "label": "Nasal discharge",
        "description": "",
        "property": "codo:hasSymptom",
        "domain": "covid:HealthStateCovid",
        "filter_role": "symptom",
        "aliases": ["nasal discharge", "runny nose", "rhinorrhea"],
    },
    {
        "uri": "https://w3id.org/codo#symptom_concept_0042",
        "label": "Sleep disorders",
        "description": "",
        "property": "codo:hasSymptom",
        "domain": "covid:HealthStateCovid",
        "filter_role": "symptom",
        "aliases": ["sleep disorders", "insomnia", "sleep problems"],
    },
    {
        "uri": "https://w3id.org/codo#symptom_concept_0043",
        "label": "Sneezing",
        "description": "",
        "property": "codo:hasSymptom",
        "domain": "covid:HealthStateCovid",
        "filter_role": "symptom",
        "aliases": ["sneezing"],
    },
    {
        "uri": "https://w3id.org/codo#symptom_concept_0044",
        "label": "Sore throat",
        "description": "",
        "property": "codo:hasSymptom",
        "domain": "covid:HealthStateCovid",
        "filter_role": "symptom",
        "aliases": ["sore throat", "throat pain", "pharyngitis"],
    },
    {
        "uri": "https://w3id.org/codo#symptom_concept_0046",
        "label": "Feeling tired",
        "description": "",
        "property": "codo:hasSymptom",
        "domain": "covid:HealthStateCovid",
        "filter_role": "symptom",
        "aliases": ["tired", "fatigue", "exhausted", "feeling tired", "weakness"],
    },
    {
        "uri": "https://w3id.org/codo#resource_item_00256",
        "label": "Conjunctivitis",
        "description": "",
        "property": "codo:hasSymptom",
        "domain": "covid:HealthStateCovid",
        "filter_role": "symptom",
        "aliases": ["conjunctivitis", "pink eye", "red eye"],
    },
    {
        "uri": "https://w3id.org/codo#resource_item_00260",
        "label": "Reduced consciousness",
        "description": "",
        "property": "codo:hasSymptom",
        "domain": "covid:HealthStateCovid",
        "filter_role": "symptom",
        "aliases": ["reduced consciousness", "altered consciousness", "loss of consciousness"],
    },
]


def _make_alias(surface_raw: str) -> dict:
    surface_norm = normalize_text(surface_raw)
    lemma = normalize_and_lemmatize_text(surface_raw)
    return {
        "surface_raw": surface_raw,
        "source": "manual",
        "surface_normalized": surface_norm,
        "lemma_normalized": lemma,
    }


def _merge_aliases(existing: list[dict], new_surfaces: list[str]) -> list[dict]:
    merged = list(existing or [])
    seen = {
        str(a.get("surface_normalized", "")).strip().lower()
        for a in merged
        if isinstance(a, dict)
    }
    for surface in new_surfaces:
        alias = _make_alias(surface)
        key = alias["surface_normalized"].strip().lower()
        if key and key not in seen:
            merged.append(alias)
            seen.add(key)
    return merged


def _apply_filter_fields(row: dict, spec: dict, *, merge_alias_surfaces: list[str] | None = None) -> None:
    row["type"] = "filter_value"
    row["property"] = spec["property"]
    row["domain"] = spec["domain"]
    row["filter_role"] = spec["filter_role"]
    if "label" in spec:
        row["label"] = spec["label"]
        row["label_normalized"] = normalize_text(spec["label"])
    if "description" in spec and spec.get("description"):
        row["description"] = spec["description"]
    row["parent_class_uri"] = None
    if merge_alias_surfaces:
        row["aliases"] = _merge_aliases(row.get("aliases") or [], merge_alias_surfaces)


def main() -> int:
    if not DICT_PATH.is_file():
        raise FileNotFoundError(f"Dictionary not found: {DICT_PATH}")

    shutil.copy2(DICT_PATH, BACKUP_PATH)
    print(f"[backup] {BACKUP_PATH}")

    rows: list[dict] = []
    by_uri: dict[str, int] = {}
    with DICT_PATH.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            by_uri[row["uri"]] = len(rows)
            rows.append(row)

    retyped = 0
    for uri, fields in RETYPE_SPECS.items():
        idx = by_uri.get(uri)
        if idx is None:
            print(f"[warn] retype target missing: {uri}")
            continue
        _apply_filter_fields(rows[idx], fields)
        retyped += 1

    created = 0
    updated = 0
    for spec in UPSERT_SPECS:
        uri = spec["uri"]
        alias_surfaces = list(spec.get("aliases") or [])
        idx = by_uri.get(uri)
        if idx is None:
            entry = {
                "uri": uri,
                "label": spec["label"],
                "type": "filter_value",
                "parent_class_uri": None,
                "description": spec.get("description") or "",
                "property": spec["property"],
                "domain": spec["domain"],
                "filter_role": spec["filter_role"],
                "aliases": [_make_alias(s) for s in alias_surfaces],
                "label_normalized": normalize_text(spec["label"]),
            }
            by_uri[uri] = len(rows)
            rows.append(entry)
            created += 1
        else:
            _apply_filter_fields(rows[idx], spec, merge_alias_surfaces=alias_surfaces)
            updated += 1

    fd, tmp_name = tempfile.mkstemp(
        suffix=".jsonl",
        prefix="kg_dictionary_",
        dir=str(DICT_PATH.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with open(fd, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        tmp_path.replace(DICT_PATH)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    filter_value_count = sum(1 for r in rows if r.get("type") == "filter_value")
    print(f"[done] retyped={retyped} created={created} updated={updated}")
    print(f"[verify] filter_value entries in dictionary: {filter_value_count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
