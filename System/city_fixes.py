"""City fixes v1 (2026-12-03): general fixes for questions that filter by city. Tuned on data/dev_set_city_v1.json and
the city group of data/dev_set_generation_v1.json only (test_city_v1 was frozen before this file was written).

All fixes are behind one flag, independent of the generation fixes v1 (sparql_guard.py):
    environment variable KGQA_CITY_FIXES = "1"  -> city fixes enabled
    unset or any other value                    -> previous behaviour (default)

Root causes (diagnosis 2026-12-03, logs of test v5 and of the dev runs):
  RC1 class-anchor fast path: the household -> address -> city steps of the decomposition are traversal steps, so the
      subject variable moves to the address (multi_hop/pipeline_class_anchor.py:85) and the counted variable becomes
      the address (last subject change, pipeline_class_anchor.py:96-99): counts of persons return counts of addresses,
      and later steps (COVID tests, ...) are attached to the address.
  RC2 class-anchor fast path: after the city chain the decomposition goes back to "the persons of these households",
      which joins every member of the household (tests of all co-residents instead of the class members).
  RC3 single-hop pipeline: prompt_builder.build_prompt (prompt_builder.py:576-605) never passes the linked city to the
      single-hop prompt builders, so the CITY FILTER block (prompt_builder.py:84-97) is never used there.
  RC4 routing: a city filter is always a 3-arc chain, but router v4 sends some city questions to the single-hop
      pipelines.

Fixes:
  C1 (RC1, RC2) the city chain becomes a FILTER on ?target: the decomposition steps of the chain (household
      membership, address, city) and any later step that goes back through household membership are removed from
      the traversal; the prompt gets an explicit filter block on ?target with full IRIs; the counted variable is
      chosen from the counted noun: persons / class members -> ?target, households -> the filter's household
      variable, otherwise the tail of the last remaining step (fix 5 of the generation fixes still applies to dates);
  C2 (RC3) the linked city of the entity linking result (filter_values) reaches the single-hop prompts;
  C3 (RC4) a question that mentions a city of the knowledge graph is routed to the multi-hop pipeline of the same
      count type (router v4); this also covers "from <City>", "of <City>" and "in <City>" (C8).
Added after an independent code reading (2026-12-03):
  C4 the city entries of dictionnaire/kg_dictionary.jsonl carry the property "covid:hasCity", but the graph uses
      icontact.owl#hasCity (country: icontact.owl#hasCountry). The dictionary file is not edited: the property is
      overridden when the filter values are loaded (entity_linking/pipeline_orchestrator.py) and when they are put in
      the single-hop prompt context (prompt_builder.py).
  C5 Morocco is a country: it gets the hasCountry arc at the end of the same chain, never a hasCity filter
      (checked on the KG: 41 addresses have icontact.owl#hasCountry covid:Morocco, none has hasCity covid:Morocco).
  C6 the CITY FILTER block of prompt_builder.py wrote prefixed names inside angle brackets (invalid IRIs): with the
      flag the block uses full IRIs.
  C7 entity_extraction/literal_extractor.py matched plain substrings: with the flag a place name matches on word
      boundaries only, and a mention that is part of an address string (street keyword before it, or a number
      right after it) is skipped.
"""

from __future__ import annotations

import os
import re
from typing import Any

FLAG_ENV = "KGQA_CITY_FIXES"

COVID = "http://ontology.eil.utoronto.ca/icity/COVID#"
HOUSEHOLD_MEMBER = "http://ontology.eil.utoronto.ca/icity/Household/isMemberOfHousehold"
HAS_ADDRESS = "http://ontology.eil.utoronto.ca/icontact.owl#hasAddress"
HAS_CITY = "http://ontology.eil.utoronto.ca/icontact.owl#hasCity"
HAS_COUNTRY = "http://ontology.eil.utoronto.ca/icontact.owl#hasCountry"
CITY_URIS = {f"{COVID}Casablanca": "Casablanca", f"{COVID}Rabat": "Rabat", f"{COVID}Tangier": "Tangier"}
COUNTRY_URIS = {f"{COVID}Morocco": "Morocco"}
# surface forms of the places of the KG (same surfaces as entity_extraction/literal_extractor.py)
PLACE_SURFACES = {"casablanca": f"{COVID}Casablanca", "rabat": f"{COVID}Rabat", "tangier": f"{COVID}Tangier",
                  "tanger": f"{COVID}Tangier", "morocco": f"{COVID}Morocco", "maroc": f"{COVID}Morocco"}
HOUSEHOLD_VAR, ADDRESS_VAR = "?city_household", "?city_address"

_CHAIN_PROPS = ("isMemberOfHousehold", "hasAddress", "hasCity")
_CHAIN_TEXT = re.compile(r"\b(?:households?|address(?:es)?|city|cities|live[sd]?|living|resid\w*|located|based)\b", re.I)
_COUNT_HEAD = re.compile(
    r"\b(?:how many|number of|count(?:\s+of)?(?:\s+the)?|total(?:\s+number)?\s+of(?:\s+the)?|head count of)\s+(.*)", re.I)
_NOUN_STOP = {"of", "who", "that", "which", "in", "with", "whose", "are", "is", "were", "was", "did", "does", "do",
              "have", "has", "had", "from", "for", "among", "living", "live", "lives", "reside", "resides", "residing",
              "based", "located", "registered", "taken", "took", "got", "remain", "remained", "include", "involve"}
_MEMBER_NOUN = re.compile(r"\b(?:persons?|people|individuals?|members?|residents?|women|woman|men|man|females?|males?)\b", re.I)
_HOUSEHOLD_NOUN = re.compile(r"\b(?:households?|homes?|families)\b", re.I)


def city_fixes_enabled() -> bool:
    return os.environ.get(FLAG_ENV, "").strip() == "1"


def city_uri_of(extracted_literals: list[dict[str, Any]] | None) -> str | None:
    for lit in extracted_literals or []:
        uri = str(lit.get("uri", "")).strip()
        if uri in CITY_URIS:
            return uri
    return None


def place_uri_of(extracted_literals: list[dict[str, Any]] | None, question: str = "") -> str | None:
    """The city (else the country) of the linked literals; if none is linked, a place named in the question."""
    uris = [str(lit.get("uri", "")).strip() for lit in extracted_literals or []]
    uris += [lit["uri"] for lit in places_in_text(question)]
    for pool in (CITY_URIS, COUNTRY_URIS):
        for uri in uris:
            if uri in pool:
                return uri
    return None


def place_predicate(place_uri: str) -> str:
    """C5: hasCountry for a country, hasCity for a city."""
    return HAS_COUNTRY if place_uri in COUNTRY_URIS else HAS_CITY


_STREET_BEFORE = re.compile(
    r"\b(?:boulevard|bd|avenue|av|rue|street|st|road|rd|lane|route|place|quartier|residence|r[ée]sidence|lot|n°|no)\.?"
    r"\s+[\w' -]{0,40}$", re.I)
_NUMBER_AFTER = re.compile(r"^\s*\d")


def places_in_text(text: str) -> list[dict[str, str]]:
    """C7: place names on word boundaries, skipping a mention inside an address string."""
    found, seen = [], set()
    for surface, uri in sorted(PLACE_SURFACES.items(), key=lambda x: -len(x[0])):
        for m in re.finditer(rf"\b{re.escape(surface)}\b", text or "", re.I):
            if _STREET_BEFORE.search(text[:m.start()]) or _NUMBER_AFTER.match(text[m.end():]):
                continue
            if uri not in seen:
                seen.add(uri)
                found.append({"surface_form": surface, "uri": uri})
            break
    return found


def _local(prop: str) -> str:
    return re.split(r"[#/:]", str(prop or ""))[-1]


def is_city_chain_step(step: dict[str, Any]) -> bool:
    """A decomposition step of the household -> address -> city chain (by property, else by its text)."""
    prop = str(step.get("expected_property_or_relation", "") or "")
    if prop in ("rdf:type", "COUNT DISTINCT"):
        return False
    if prop:
        return _local(prop) in _CHAIN_PROPS
    text = str(step.get("sub_question", step.get("text", "")) or "")
    return bool(_CHAIN_TEXT.search(text))


def split_city_chain(decomposition_steps: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """C1: remove the city chain steps (and any later step back through household membership)."""
    kept = [s for s in decomposition_steps if not is_city_chain_step(s)]
    return kept, len(decomposition_steps) - len(kept)


def counted_noun(question: str, count_sq: str | None = None) -> str:
    """The noun phrase after 'how many' / 'number of' / 'count the' ..., up to the first preposition or verb."""
    for text in (question or "", count_sq or ""):
        m = _COUNT_HEAD.search(text)
        if m:
            words = []
            for w in re.findall(r"[\w-]+", m.group(1)):
                if w.lower() in _NOUN_STOP or len(words) >= 5:
                    break
                words.append(w)
            return " ".join(words)
    return ""


def counted_kind(question: str, count_sq: str | None, class_label: str) -> str | None:
    """'target' (persons / class members), 'household', or None (decided by the remaining steps)."""
    noun = counted_noun(question, count_sq)
    if not noun:
        return None
    if _HOUSEHOLD_NOUN.search(noun):
        return "household"
    label_words = {w for w in re.findall(r"[a-z]+", (class_label or "").lower()) if len(w) > 3}
    noun_words = set(re.findall(r"[a-z]+", noun.lower()))
    if _MEMBER_NOUN.search(noun) or (label_words and label_words <= {w.rstrip("s") for w in noun_words} | noun_words):
        return "target"
    return None


def city_filter_triples(city_uri: str, subject: str = "?target") -> list[str]:
    return [f"{subject} <{HOUSEHOLD_MEMBER}> {HOUSEHOLD_VAR} .",
            f"{HOUSEHOLD_VAR} <{HAS_ADDRESS}> {ADDRESS_VAR} .",
            f"{ADDRESS_VAR} <{place_predicate(city_uri)}> <{city_uri}> ."]


def place_filter_pattern(place_uri: str) -> str:
    """C5 + C6: the CITY FILTER block of the multi-hop / single-hop prompts, with full IRIs."""
    kind = "COUNTRY" if place_uri in COUNTRY_URIS else "CITY"
    t = city_filter_triples(place_uri)
    return (f"{kind} FILTER — when the question filters by {kind.lower()}, you MUST use this exact 3-arc chain"
            f" (full IRIs):\n  {t[0]}\n  {t[1]}\n  {t[2]}\n"
            "Use ?target for the person (or the subject the place applies to) and keep the place URI exactly.\n"
            "NEVER use a direct predicate between the person and the place, never write the place as a string.")


def city_filter_block(city_uri: str, count_variable: str | None = None) -> str:
    t = city_filter_triples(city_uri)
    lines = [
        "CITY FILTER (applies to ?target) — the place is a FILTER on the members of the class, not a traversal step.",
        "Add exactly these three triple patterns, with these variable names:",
        f"  {t[0]}",
        f"  {t[1]}",
        f"  {t[2]}",
        "All other traversal steps start from ?target (never from the household or the address).",
        "Never join other members of the household and never count the address.",
    ]
    if count_variable:
        lines.append(f"Count exactly {count_variable}.")
    return "\n".join(lines)


_SEX = {"http://ontology.eil.utoronto.ca/icity/Person/female", "http://ontology.eil.utoronto.ca/icity/Person/male"}
HAS_SEX = "http://ontology.eil.utoronto.ca/icity/Person/hasSex"


def value_filters_block(extracted_literals: list[dict[str, Any]] | None) -> str:
    """Dev tuning (dev_set_city_v1): the other named values of the question (sex, ...) are filters on ?target too and
    must not be dropped once the place chain has left the traversal."""
    places = set(CITY_URIS) | set(COUNTRY_URIS)
    lines = []
    for lit in extracted_literals or []:
        uri = str(lit.get("uri", "")).strip()
        if not uri or uri in places:
            continue
        if uri in _SEX:
            lines.append(f"  ?target <{HAS_SEX}> <{uri}> .")
        else:
            lines.append(f"  <{uri}> (object of the matching property of context.available_properties)")
    if not lines:
        return ""
    return "\n".join(["VALUE FILTERS — the question also restricts the counted / listed members with these named values;",
                      "each one MUST appear in the WHERE clause:"] + lines)


def literals_from_filter_values(filter_values: list[Any] | None, question: str = "") -> list[dict[str, str]]:
    """C2: place literals of the entity linking result (else named in the question), in the shape of the prompt
    builders' extracted_literals."""
    out, seen = [], set()
    places = {**CITY_URIS, **COUNTRY_URIS}
    for v in filter_values or []:
        uri = str(v.get("uri", "") if isinstance(v, dict) else v).strip()
        if uri in places and uri not in seen:
            seen.add(uri)
            out.append({"surface_form": places[uri].lower(), "uri": uri})
    for lit in places_in_text(question):
        if lit["uri"] not in seen:
            seen.add(lit["uri"])
            out.append(lit)
    return out


def fix_filter_value_property(uri: str, prop: str, filter_role: str = "") -> str:
    """C4: the dictionary gives covid:hasCity / covid:hasCountry; the graph uses icontact.owl#hasCity / hasCountry
    on the address (person -> household -> address -> place)."""
    if not city_fixes_enabled():
        return prop
    uri = str(uri or "").strip()
    if uri in CITY_URIS or filter_role == "city":
        return HAS_CITY
    if uri in COUNTRY_URIS or filter_role == "country":
        return HAS_COUNTRY
    return prop


def route_with_city(question: str, detected: str) -> tuple[str, bool]:
    """C3 + C8: a question that mentions a place of the KG ("in / from / of <City>", ...) goes to the multi-hop
    pipeline of the same count type (the place filter is a 3-arc chain)."""
    if not city_fixes_enabled() or not places_in_text(question or ""):
        return detected, False
    upgraded = {"single_hop": "multi_hop", "single_hop_count": "multi_hop_count"}.get(detected, detected)
    return upgraded, upgraded != detected
