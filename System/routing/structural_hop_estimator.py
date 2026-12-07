"""Ontology-based estimate of the number of object-property arcs a question needs (router v2, 2026-12-02).

Principle (see System/eval/outputs/checks/routing_root_causes.md, section 5):
  * The depth of every bundle property is computed from the SCHEMA, not from wording: breadth-first search over the
    domain -> range edges declared in data/bundles.json, starting from person:Person. Example: hasAddress has domain
    Household, which is reached from Person by isMemberOfHousehold, so hasAddress has depth 2 and hasCity depth 3.
  * Words in the question only point at schema elements (lemma-based cue lists). A cue never decides the route by
    itself: the route is decided by the schema depth of the elements the question refers to.
  * Class membership (rdf:type) and value constraints on the same variable add no arc.
  * Asking for the name/label of a related node adds one arc (rdfs:label).
  * A question anchored on a household instance that asks about a person-level relation of its members chains
    two relations (household <- member -> relation).
  * Multi-hop  <=>  estimated arcs >= 2 (definition of the dataset README and of the framework).

Local only: spaCy en_core_web_sm lemmatizer (no network, no LLM call). Falls back to a rule-based lemmatizer if the
model is not installed.
"""

from __future__ import annotations

import json
import re
from collections import deque
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Final

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BUNDLES_PATH = _REPO_ROOT / "data" / "bundles.json"
_ROOT_CLASS: Final = "person:Person"
# Value-unwrapping predicates: they never add an arc between entities (variant (b) wrappers are not used for routing;
# date cues point at the event's beginOf, as in the dataset and the bundles' SPARQL snippets).
_WRAPPERS: Final = {"time:inXSDDate", "OM:hasValue", "iso21972:hasNumericalValue"}

# Lexical cues -> schema predicate. Lemmas (lower case); multi-word cues are matched on the lemma sequence.
# Each entry: (cue lemmas, bundle name, predicate). The depth comes from the schema, not from this table.
_CUES: Final[tuple[tuple[str, str, str], ...]] = (
    # covid_test
    ("test", "covid_test", "covid:hasCovidTest"),
    ("pcr", "covid_test", "covid:hasCovidTest"),
    ("result", "covid_test", "covid:hasOutcomeTest"),
    ("outcome", "covid_test", "covid:hasOutcomeTest"),
    ("positive", "covid_test", "covid:hasOutcomeTest"),
    ("negative", "covid_test", "covid:hasOutcomeTest"),
    # vaccination (the adjective "vaccinated" is a class, see _CLASS_PHRASES)
    ("vaccination", "vaccination", "covid:hasBeenVaccinated"),
    ("dose", "vaccination", "covid:hasBeenVaccinated"),
    ("shot", "vaccination", "covid:hasBeenVaccinated"),
    ("vaccine product", "vaccination", "codo:isVaccinatedWith@covid:Vaccination"),
    # contact: a contact is a reified event whose other end is a person
    ("contact", "contact", "covid:hasContactWith"),
    ("meet", "contact", "covid:hasContactWith"),
    ("encounter", "contact", "covid:hasContactWith"),
    # health state
    ("state", "health_state", "covid:hasState"),
    ("health state", "health_state", "covid:hasState"),
    # household / address
    ("household", "household_membership", "icity-household:isMemberOfHousehold"),
    ("member", "household_membership", "icity-household:isMemberOfHousehold"),
    ("address", "address", "icontact-owl:hasAddress"),
    ("city", "address", "icontact-owl:hasCity"),
    ("street", "address", "icontact-owl:hasStreet"),
    ("postal code", "address", "icontact-owl:hasPostalCode"),
    ("building", "address", "icontact-owl:hasBuilding"),
    ("country", "address", "icontact-owl:hasCountry"),
    ("live in", "address", "icontact-owl:hasCity"),
    ("located in", "address", "icontact-owl:hasCity"),
    ("reside in", "address", "icontact-owl:hasCity"),
    # identity
    ("sex", "person_identity", "person:hasSex"),
    ("gender", "person_identity", "person:hasSex"),
    ("male", "person_identity", "person:hasSex"),
    ("female", "person_identity", "person:hasSex"),
    ("age", "person_identity", "person:hasAge"),
    ("birth", "person_identity", "schema1:birthDate"),
    ("bear", "person_identity", "schema1:birthDate"),
    # symptoms
    ("symptom", "symptoms", "codo:hasSymptom"),
)

# Second-level details of an event node: they only apply when the event itself is referred to.
_EVENT_DETAIL_CUES: Final[tuple[str, ...]] = ("date", "day", "when", "next", "lead", "outcome", "duration", "time instant")
_EVENT_NODE_OF: Final = {  # bundle -> predicate reaching the event node
    "covid_test": "covid:hasCovidTest",
    "vaccination": "covid:hasBeenVaccinated",
    "contact": "covid:hasContact",
    "health_state": "covid:hasState",
}
# Class phrases are constraints (rdf:type): removed before cue matching so that "contact person" (a class) or
# "vaccinated" (VaccinatedPerson) do not count as relations.
_CLASS_PHRASES: Final[tuple[str, ...]] = (
    "contact person", "vaccinate super spreader", "vaccinated super spreader", "super spreader", "superspreader",
    "breakthrough infection person", "breakthrough infection", "person at risk", "at risk", "senior person", "senior",
    "elderly", "vaccinate person", "vaccinated person", "vaccinate", "vaccinated", "infected", "recovered",
    "resistant", "covidtest", "covid test activity",
)
_SAME_HOUSEHOLD: Final = re.compile(
    r"\b(?:same household|share (?:a|the|their|his|her) household|live (?:together )?with|other member|else live)\b"
)
_HOUSEHOLD_INSTANCE: Final = re.compile(r"\bhousehold[ _]family[ _]?\d+|\bhousehold\s+'[^']+'|\bhousehold\s+\"[^\"]+\"")
_ASK_NAME: Final = re.compile(r"\b(?:label|name)\b|^\s*(?:what|which)\s+(?:vaccination|state|health state)\b")


@dataclass
class HopEstimate:
    arcs: int
    is_multi_hop: bool
    matched: list[tuple[str, str, int]] = field(default_factory=list)  # (cue, predicate, schema depth)
    notes: list[str] = field(default_factory=list)


@lru_cache(maxsize=2)
def schema_depths(bundles_path: str = str(DEFAULT_BUNDLES_PATH)) -> dict[str, int]:
    """Depth (in arcs from person:Person) of every predicate declared in bundles.json, by BFS over domain->range.
    Keys: 'predicate' and 'predicate@domain' (for predicates declared on several domains)."""
    raw = json.loads(Path(bundles_path).read_text(encoding="utf-8"))
    edges: list[tuple[str, str, str]] = []
    for bundle in raw:
        for prop in bundle.get("properties") or []:
            if isinstance(prop, dict) and prop.get("predicate") and prop.get("domain"):
                edges.append((str(prop["domain"]), str(prop["predicate"]), str(prop.get("range", ""))))
    dist = {_ROOT_CLASS: 0}
    queue = deque([_ROOT_CLASS])
    while queue:
        node = queue.popleft()
        for dom, pred, rng in edges:
            if dom == node and pred not in _WRAPPERS and rng and rng not in dist:
                dist[rng] = dist[node] + 1
                queue.append(rng)
    depths: dict[str, int] = {}
    for dom, pred, _rng in edges:
        if dom in dist:
            d = dist[dom] + (0 if pred in _WRAPPERS else 1)
            depths[f"{pred}@{dom}"] = d
            depths[pred] = min(depths.get(pred, d), d)
    return depths


@lru_cache(maxsize=1)
def _nlp():
    try:
        import spacy

        return spacy.load("en_core_web_sm", disable=["parser", "ner"])
    except Exception:  # noqa: BLE001 - optional dependency
        return None


def lemmatize(text: str) -> str:
    nlp = _nlp()
    if nlp is not None:
        return " ".join(t.lemma_.lower() for t in nlp(text) if not t.is_punct)
    words = re.findall(r"[a-z0-9_]+", text.lower())
    out = []
    for w in words:
        if len(w) > 3 and w.endswith("ies"):
            w = w[:-3] + "y"
        elif len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.append({"met": "meet", "born": "bear", "lives": "live"}.get(w, w))
    return " ".join(out)


def _contains(lemmas: str, cue: str) -> bool:
    return re.search(rf"(?:^| ){re.escape(cue)}(?: |$)", lemmas) is not None


def estimate_hops(question: str, bundles_path: str | Path | None = None) -> HopEstimate:
    depths = schema_depths(str(bundles_path or DEFAULT_BUNDLES_PATH))
    raw_lower = (question or "").lower()
    lemmas = lemmatize(question or "")
    est = HopEstimate(arcs=0, is_multi_hop=False)

    # 1) class constraints are removed (they add no arc)
    stripped = f" {lemmas} "
    for phrase in sorted(_CLASS_PHRASES, key=len, reverse=True):
        if _contains(stripped.strip(), phrase):
            stripped = stripped.replace(f" {phrase} ", " ")
            est.notes.append(f"class_constraint:{phrase}")
    stripped = stripped.strip()

    # 2) relation cues -> schema depth
    bundles_seen: set[str] = set()
    for cue, bundle, pred in _CUES:
        if _contains(stripped, cue):
            d = depths.get(pred, depths.get(pred.split("@")[0], 1))
            est.matched.append((cue, pred, d))
            bundles_seen.add(bundle)
    arcs = max((d for _, _, d in est.matched), default=0)

    # 3) details of an event node (date, outcome, next state...) are one arc below the event
    for cue in _EVENT_DETAIL_CUES:
        if _contains(stripped, cue):
            for bundle in bundles_seen & set(_EVENT_NODE_OF):
                d = depths.get(_EVENT_NODE_OF[bundle], 1) + 1
                est.matched.append((cue, f"{bundle}:event_detail", d))
                arcs = max(arcs, d)

    # 4) co-membership of a household: person -> household <- other person
    if _SAME_HOUSEHOLD.search(lemmas) or _SAME_HOUSEHOLD.search(raw_lower):
        arcs = max(arcs, 2)
        est.notes.append("household_co_membership")

    # 5) household instance as anchor + person-level relation of its members: household <- member -> relation
    if _HOUSEHOLD_INSTANCE.search(raw_lower):
        person_level = [d for c, p, d in est.matched if not p.startswith(("icity-household", "icontact"))]
        if person_level:
            arcs = max(arcs, 1 + max(person_level))
            est.notes.append("household_anchor_chain")
        else:
            # from a household anchor, address properties are one arc closer than from a person
            addr = [d for c, p, d in est.matched if p.startswith("icontact")]
            if addr:
                arcs = max(a - 1 for a in addr)
                est.notes.append("household_anchor_address")

    # 6) asking for the name/label of a related node adds the rdfs:label arc
    if arcs >= 1 and _ASK_NAME.search(raw_lower):
        arcs += 1
        est.notes.append("label_of_related_node")

    est.arcs = arcs
    est.is_multi_hop = arcs >= 2
    return est
