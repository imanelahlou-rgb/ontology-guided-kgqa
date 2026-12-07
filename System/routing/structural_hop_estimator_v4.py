"""Ontology-based estimate of the number of object-property arcs a question needs (router v4, 2026-12-02).

Router v4 = router v3 (structural_hop_estimator_v3.py, unchanged and still importable) plus general lexical rules
(lemma/lexicon classes, not question-specific patterns), tuned on DEV questions only (dev28 + dev_set_routing_v2 +
dev_set_routing_v3; test sets v1-v4 were not used for tuning):
  L1 Label requests: only the noun "name(s)/label(s)" of a related node ("the name of", "the labels of", "give the
     names") and "What <event> ..." (a description of the event node, as in dev28) add the rdfs:label arc; the
     imperative verb "Name ..." and "Which <event/record> ..." (the node itself) do not.
  L2 Named event/record instances as anchors: a quoted label of a reified node ("'infected state of X'",
     "'Contact from X with Y'") is an anchor, whatever noun precedes it; its details are one arc away.
  L3 Event nodes vs their participants: "contact event/record/link" is the contact event node (person -> event,
     1 arc); "contact(s)/meet/encounter" alone is the other person (2 arcs).
  L4 Aggregation lexicon (question_type_detector_v4): size, headcount, how large, how often, tally, total (amount).
  L5 Result verbs of a test (reveal, indicate, show, turn out, come back, find, detect) are test-result details when a
     test is referred to ("swab", "screening" are test cues); state-transition verbs (follow, succeed, successor,
     evolve, move to) are details of a health state. A sentence-initial imperative (show/give/list/name/tell/display)
     is ignored as a detail.
  L6 Co-residence paraphrases (else ... household, share ... home/household, together with, other persons ...
     household, household ... besides) are person -> household <- person; "live in <household instance>" is
     membership, not an address.

Router v3 principles (kept):

Router v3 = router v2 (structural_hop_estimator.py, unchanged and still importable) plus four general principles,
tuned on DEV questions only (dev28 + data/dev_set_routing_v2.json; test sets v1/v2/v3 were not used):
  P1 Value wrappers are arcs, consistently with the labelling criterion (variant a): when the question asks for a
     literal that sits behind wrapper nodes (age -> Duration -> Measure -> number; birth date -> Instant -> date), the
     depth is the schema depth of the literal, computed by BFS over ALL bundle edges including the wrappers. Asking
     for the intermediate node itself ("age duration node") stops at that node. Event dates keep the dataset/bundle
     convention (day node reached by beginOf), i.e. event + 1 arc.
  P2 Household / city / address composition from the schema: a city value constraint on persons ("residents of
     <City>", "home is in <City>") is the hasCity arc at the end of person -> household -> address -> city;
     co-residence vocabulary ("co-resident", "housemate", "same roof") is person -> household <- person; from a
     household anchor, address properties are one arc closer (as in v2).
  P3 Event vs class from the schema context: "vaccinated" is the inferred class VaccinatedPerson unless an
     event detail (day/date/when/product of the vaccination) is asked, in which case it refers to the vaccination
     event node. A named event/record instance as anchor ("the contact event '...'", "health-state record X")
     makes its own details one arc away.
  P4 Shortest schema path, preferring direct shortcut properties: the vaccine product of a person is reached by the
     direct property person -> vaccine (1 arc); the path through the vaccination event is used only when the
     question refers to the vaccination event itself.
Multi-hop  <=>  estimated arcs >= 2. Local only (spaCy en_core_web_sm lemmatizer or rule-based fallback; no LLM).
"""

from __future__ import annotations

import json
import re
from collections import deque
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Final

from routing.structural_hop_estimator import DEFAULT_BUNDLES_PATH, lemmatize

_ROOT_CLASS: Final = "person:Person"
_WRAPPERS: Final = {"time:inXSDDate", "OM:hasValue", "iso21972:hasNumericalValue"}

# (cue lemmas, bundle, predicate). Depth comes from the schema (BFS), never from this table.
_CUES: Final[tuple[tuple[str, str, str], ...]] = (
    ("test", "covid_test", "covid:hasCovidTest"),
    ("pcr", "covid_test", "covid:hasCovidTest"),
    ("swab", "covid_test", "covid:hasCovidTest"),
    ("screening", "covid_test", "covid:hasCovidTest"),
    ("result", "covid_test", "covid:hasOutcomeTest"),
    ("outcome", "covid_test", "covid:hasOutcomeTest"),
    ("positive", "covid_test", "covid:hasOutcomeTest"),
    ("negative", "covid_test", "covid:hasOutcomeTest"),
    ("vaccination", "vaccination", "covid:hasBeenVaccinated"),
    ("dose", "vaccination", "covid:hasBeenVaccinated"),
    ("shot", "vaccination", "covid:hasBeenVaccinated"),
    # P4: product of a person = direct shortcut property (minimum schema depth)
    ("vaccine", "vaccination", "codo:isVaccinatedWith"),
    ("contactevent", "contact", "covid:hasContact"),  # L3: placeholder for contact event/record/link
    ("contact", "contact", "covid:hasContactWith"),
    ("meet", "contact", "covid:hasContactWith"),
    ("encounter", "contact", "covid:hasContactWith"),
    ("state", "health_state", "covid:hasState"),
    ("health state", "health_state", "covid:hasState"),
    ("household", "household_membership", "icity-household:isMemberOfHousehold"),
    ("member", "household_membership", "icity-household:isMemberOfHousehold"),
    ("address", "address", "icontact-owl:hasAddress"),
    ("city", "address", "icontact-owl:hasCity"),
    ("street", "address", "icontact-owl:hasStreet"),
    ("postal code", "address", "icontact-owl:hasPostalCode"),
    ("postcode", "address", "icontact-owl:hasPostalCode"),
    ("zip code", "address", "icontact-owl:hasPostalCode"),
    ("building", "address", "icontact-owl:hasBuilding"),
    ("country", "address", "icontact-owl:hasCountry"),
    ("live in", "address", "icontact-owl:hasCity"),
    ("located in", "address", "icontact-owl:hasCity"),
    ("reside in", "address", "icontact-owl:hasCity"),
    ("live on", "address", "icontact-owl:hasStreet"),
    ("sex", "person_identity", "person:hasSex"),
    ("gender", "person_identity", "person:hasSex"),
    ("male", "person_identity", "person:hasSex"),
    ("female", "person_identity", "person:hasSex"),
    # P1: literal values behind wrappers
    ("age", "person_identity", "iso21972:hasNumericalValue"),
    ("old", "person_identity", "iso21972:hasNumericalValue"),
    ("birth", "person_identity", "time:inXSDDate@time:Instant"),
    ("bear", "person_identity", "time:inXSDDate@time:Instant"),
    ("symptom", "symptoms", "codo:hasSymptom"),
)
# P1: asking for the intermediate node stops there
_NODE_REQUEST: Final = re.compile(r"\b(?:node|duration|measure|instant)\b")
_NODE_OF_VALUE: Final = {"iso21972:hasNumericalValue": "person:hasAge", "time:inXSDDate@time:Instant": "schema1:birthDate"}

# Details of an event node; only apply when the event itself is referred to. Bundle-specific details included.
_EVENT_DETAIL_CUES: Final[tuple[str, ...]] = ("date", "day", "when", "next", "lead", "outcome", "duration", "time instant")
_EVENT_SPECIFIC_DETAILS: Final = {
    "vaccination": ("vaccine", "product"),
    "covid_test": ("reveal", "indicate", "show", "turn out", "come back", "find", "detect"),  # L5
    "health_state": ("follow", "succeed", "successor", "evolve", "move to", "after"),  # L5
}
_IMPERATIVE: Final = re.compile(r"^(?:show|give|list|name|tell|display|provide)\b ?")
_CONTACT_EVENT: Final = re.compile(r"\bcontact (?:event|record|link)s?\b")
_LIVE_IN_HOUSEHOLD: Final = re.compile(r"\b(?:live|reside|locate|located) in (?=household)")
_EVENT_NODE_OF: Final = {
    "covid_test": "covid:hasCovidTest",
    "vaccination": "covid:hasBeenVaccinated",
    "contact": "covid:hasContact",
    "health_state": "covid:hasState",
}
_CLASS_PHRASES: Final[tuple[str, ...]] = (
    "contact person", "vaccinate super spreader", "vaccinated super spreader", "super spreader", "superspreader",
    "breakthrough infection person", "breakthrough infection", "person at risk", "at risk", "senior person", "senior",
    "elderly", "vaccinate person", "vaccinated person", "vaccinate", "vaccinated", "infected", "recovered",
    "resistant", "covidtest", "covid test activity",
)
# P3: the verb "vaccinated" denotes the event when an event detail is asked
_VACCINATED_VERB: Final = re.compile(r"\bvaccinate\b")
_TIME_DETAIL: Final = re.compile(r"\b(?:date|day|when|time)\b")
# P3: named event/record instance as anchor
_QUOTED_REIFIED: Final = re.compile(r"'[^']*\b(?:state of|contact from|test of|vaccination of)\b[^']*'", re.IGNORECASE)
_EVENT_INSTANCE: Final = re.compile(
    r"\b(?:health[- ]state record|state record|contact event|test record|vaccination event)\s+"
    r"(?:'[^']+'|\"[^\"]+\"|[a-z]+(?:_[a-z0-9]+)*_\d+)",
    re.IGNORECASE,
)
_SAME_HOUSEHOLD: Final = re.compile(
    r"\b(?:same household|share (?:a|the|their|his|her) household|live (?:together )?with|other member|else live"
    r"|co-?residents?|housemates?|same roof|together with|else (?:is |be )?(?:part of|in|living|live|belong)"
    r"|share (?:[\w']+ ){0,3}(?:household|home)"
    r"|other (?:member|members|person|persons|people|resident|residents)\b.*\bhousehold"
    r"|household\b.*\bbesides)\b"
)
# P2: city value constraint on persons (a capitalised place name after a residence phrase)
_CITY_CONSTRAINT: Final = re.compile(
    r"\b(?:residents? of|inhabitants? of|(?:home|household|address) (?:is )?(?:located )?in|based in)\s+"
    r"(?!household\b)[A-Z][a-z]+"
)
_HOUSEHOLD_INSTANCE: Final = re.compile(r"\bhousehold[ _]family[ _]?\d+|\bhousehold\s+'[^']+'|\bhousehold\s+\"[^\"]+\"")
_ASK_NAME: Final = re.compile(
    r"\b(?:labels?|names?) of\b|\b(?:give|tell|list|provide|what (?:is|are)) (?:me )?the (?:labels?|names?)\b"
    r"|^\s*what\s+(?:vaccination|state|health state)\b(?!\s+(?:events?|records?)\b)"  # "what <event>" = its description
)


@dataclass
class HopEstimate:
    arcs: int
    is_multi_hop: bool
    matched: list[tuple[str, str, int]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


@lru_cache(maxsize=2)
def schema_depths(bundles_path: str = str(DEFAULT_BUNDLES_PATH)) -> dict[str, int]:
    """Depth in arcs from person:Person of every bundle predicate, by BFS over ALL domain->range edges, wrappers
    included (P1). Keys: 'predicate' (minimum over domains) and 'predicate@domain'."""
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
        for dom, _pred, rng in edges:
            if dom == node and rng and rng not in dist:
                dist[rng] = dist[node] + 1
                queue.append(rng)
    depths: dict[str, int] = {}
    for dom, pred, _rng in edges:
        if dom in dist:
            d = dist[dom] + 1
            depths[f"{pred}@{dom}"] = d
            depths[pred] = min(depths.get(pred, d), d)
    return depths


def _contains(lemmas: str, cue: str) -> bool:
    return re.search(rf"(?:^| ){re.escape(cue)}(?: |$)", lemmas) is not None


def estimate_hops(question: str, bundles_path: str | Path | None = None) -> HopEstimate:
    depths = schema_depths(str(bundles_path or DEFAULT_BUNDLES_PATH))
    raw = question or ""
    raw_lower = raw.lower()
    lemmas = lemmatize(raw)
    est = HopEstimate(arcs=0, is_multi_hop=False)

    # P3: "vaccinated" + a time detail -> vaccination event (before class phrases are removed)
    event_from_verb = bool(_VACCINATED_VERB.search(lemmas) and _TIME_DETAIL.search(lemmas))

    stripped = f" {lemmas} "
    for phrase in sorted(_CLASS_PHRASES, key=len, reverse=True):
        if _contains(stripped.strip(), phrase):
            stripped = stripped.replace(f" {phrase} ", " ")
            est.notes.append(f"class_constraint:{phrase}")
    stripped = stripped.strip()
    stripped = _CONTACT_EVENT.sub("contactevent", stripped)  # L3
    stripped = _LIVE_IN_HOUSEHOLD.sub("member of ", stripped)  # L6
    detail_text = _IMPERATIVE.sub("", stripped)  # L5: a sentence-initial imperative is not a detail

    bundles_seen: set[str] = set()
    for cue, bundle, pred in _CUES:
        if _contains(stripped, cue):
            if pred in _NODE_OF_VALUE and _NODE_REQUEST.search(raw_lower):
                pred = _NODE_OF_VALUE[pred]  # P1: the node itself is asked
            d = depths.get(pred, depths.get(pred.split("@")[0], 1))
            est.matched.append((cue, pred, d))
            if bundle != "vaccination" or cue != "vaccine":
                bundles_seen.add(bundle)
    if event_from_verb:
        bundles_seen.add("vaccination")
        est.matched.append(("vaccinated", "covid:hasBeenVaccinated", depths.get("covid:hasBeenVaccinated", 1)))
        est.notes.append("vaccinated_as_event")
    arcs = max((d for _, _, d in est.matched), default=0)

    # event details: one arc below the event node
    for bundle in bundles_seen & set(_EVENT_NODE_OF):
        details = _EVENT_DETAIL_CUES + _EVENT_SPECIFIC_DETAILS.get(bundle, ())
        for cue in details:
            if _contains(detail_text, cue) or (cue in ("day", "date", "when") and _contains(lemmas, cue)):
                d = depths.get(_EVENT_NODE_OF[bundle], 1) + 1
                est.matched.append((cue, f"{bundle}:event_detail", d))
                arcs = max(arcs, d)

    # P2: city value constraint on persons
    if _CITY_CONSTRAINT.search(raw):
        d = depths.get("icontact-owl:hasCity", 3)
        est.matched.append(("city_constraint", "icontact-owl:hasCity", d))
        arcs = max(arcs, d)
        est.notes.append("city_value_constraint")

    if _SAME_HOUSEHOLD.search(lemmas) or _SAME_HOUSEHOLD.search(raw_lower):
        arcs = max(arcs, 2)
        est.notes.append("household_co_membership")

    if _HOUSEHOLD_INSTANCE.search(raw_lower):
        person_level = [d for c, p, d in est.matched if not p.startswith(("icity-household", "icontact"))]
        if person_level:
            arcs = max(arcs, 1 + max(person_level))
            est.notes.append("household_anchor_chain")
        else:
            addr = [d for c, p, d in est.matched if p.startswith("icontact")]
            if addr:
                arcs = max(a - 1 for a in addr)
                est.notes.append("household_anchor_address")

    # P3: a named event/record instance is the anchor: its details are one arc away
    if _EVENT_INSTANCE.search(raw) or _QUOTED_REIFIED.search(raw):
        arcs = 1
        est.notes.append("event_instance_anchor")

    if arcs >= 1 and _ASK_NAME.search(raw_lower):
        arcs += 1
        est.notes.append("label_of_related_node")

    est.arcs = arcs
    est.is_multi_hop = arcs >= 2
    return est
