"""
Literal extraction for named individuals that are not navigation anchors.
Detected by surface matching, injected as extracted_literals.
Applies to ALL pipelines via hybrid_extractor.py integration.
"""

from __future__ import annotations

LITERAL_SURFACE_MAP: dict[str, dict] = {
    # Cities
    "casablanca": {"uri": "http://ontology.eil.utoronto.ca/icity/COVID#Casablanca", "label": "Casablanca", "sparql_ref": "covid:Casablanca"},
    "rabat":      {"uri": "http://ontology.eil.utoronto.ca/icity/COVID#Rabat",       "label": "Rabat",       "sparql_ref": "covid:Rabat"},
    "tangier":    {"uri": "http://ontology.eil.utoronto.ca/icity/COVID#Tangier",     "label": "Tangier",     "sparql_ref": "covid:Tangier"},
    "tanger":     {"uri": "http://ontology.eil.utoronto.ca/icity/COVID#Tangier",     "label": "Tangier",     "sparql_ref": "covid:Tangier"},
    "morocco":    {"uri": "http://ontology.eil.utoronto.ca/icity/COVID#Morocco",     "label": "Morocco",     "sparql_ref": "covid:Morocco"},
    "maroc":      {"uri": "http://ontology.eil.utoronto.ca/icity/COVID#Morocco",     "label": "Morocco",     "sparql_ref": "covid:Morocco"},
    # Sex
    "male":       {"uri": "http://ontology.eil.utoronto.ca/icity/Person/male",   "label": "male",   "sparql_ref": "person:male"},
    "female":     {"uri": "http://ontology.eil.utoronto.ca/icity/Person/female", "label": "female", "sparql_ref": "person:female"},
    # Symptoms
    "cough":             {"uri": "https://w3id.org/codo#Cough",   "label": "Cough",   "sparql_ref": "codo:Cough"},
    "fever":             {"uri": "https://w3id.org/codo#Fever",   "label": "Fever",   "sparql_ref": "codo:Fever"},
    "high temperature":  {"uri": "https://w3id.org/codo#Fever",   "label": "Fever",   "sparql_ref": "codo:Fever"},
    "anxiety":           {"uri": "https://w3id.org/codo#Anxiety", "label": "Anxiety", "sparql_ref": "codo:Anxiety"},
    "stress":            {"uri": "https://w3id.org/codo#Anxiety", "label": "Anxiety", "sparql_ref": "codo:Anxiety"},
    # Test outcomes
    "positive":      {"uri": "http://ontology.eil.utoronto.ca/icity/COVID#Positive", "label": "Positive", "sparql_ref": "covid:Positive"},
    "covid positive":{"uri": "http://ontology.eil.utoronto.ca/icity/COVID#Positive", "label": "Positive", "sparql_ref": "covid:Positive"},
    "negative":      {"uri": "http://ontology.eil.utoronto.ca/icity/COVID#Negative", "label": "Negative", "sparql_ref": "covid:Negative"},
    "covid negative":{"uri": "http://ontology.eil.utoronto.ca/icity/COVID#Negative", "label": "Negative", "sparql_ref": "covid:Negative"},
}


def extract_literal_entities(question: str) -> list[dict]:
    """
    Detect named individual literals by surface matching.
    Returns list of dicts with uri, label, node_type, sparql_ref.
    Longest surface matched first to avoid partial overlaps.
    """
    import city_fixes

    q_lower = question.lower()
    found: list[dict] = []
    seen_uris: set[str] = set()
    # City fix C7 (KGQA_CITY_FIXES=1): places match on word boundaries only and a mention inside an address string
    # ("Boulevard Zerktouni Casablanca 3") is skipped. Off: plain substring matching (previous behaviour).
    places = {lit["uri"] for lit in city_fixes.places_in_text(question)} if city_fixes.city_fixes_enabled() else None
    for surface, info in sorted(LITERAL_SURFACE_MAP.items(), key=lambda x: -len(x[0])):
        if places is not None and surface in city_fixes.PLACE_SURFACES:
            if info["uri"] in places and info["uri"] not in seen_uris:
                found.append({"surface_form": surface, "uri": info["uri"], "label": info["label"],
                              "node_type": "literal", "sparql_ref": info["sparql_ref"]})
                seen_uris.add(info["uri"])
            continue
        if surface in q_lower and info["uri"] not in seen_uris:
            found.append({
                "surface_form": surface,
                "uri": info["uri"],
                "label": info["label"],
                "node_type": "literal",
                "sparql_ref": info["sparql_ref"],
            })
            seen_uris.add(info["uri"])
    return found
