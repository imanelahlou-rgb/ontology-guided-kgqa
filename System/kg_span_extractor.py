"""
KG-Aware Rule-Based Span Extractor — COVID-19 Ontology KGQA
============================================================
Remplace le fenêtrage glissant générique par des règles ciblées
sur la structure réelle du KG (covid_inferred.ttl).

Principes :
  - Chaque règle correspond à UN type d'entité/propriété du KG
  - On extrait le span le plus précis et autonome possible
  - Les valeurs numériques (IDs, codes postaux, âges) sont séparées
    du flux Chroma → elles vont dans extracted_constraints
  - Pas de spans préposition-only, pas de fenêtre aveugle
  - ERNIE reste en complément pour capturer les noms propres hors règles

Entités/propriétés couvertes (d'après le KG) :
  PERSONNES    : person:person_<prenom>_<nom>_<numero>
  HOUSEHOLD    : gci-shelters-owl:household_family_<NNNN>
  ADDRESS      : retrieval as building number + street + city (never one full address string)
  HEALTH STATE : covid:health_state_record_<NNNNN>
  COVID TEST   : covid:covid_test_visit_<NNNNN>
  VACCINATION  : covid:vaccination_course_<NNNNN>
  CALENDAR DAY : covid:calendar_day_<YYYY>_<MM>_<DD>_<N>
  DURATION     : covid:duration_person_<prenom>_<nom> / duration_measure_<N>
  CLASSES      : InfectedState, NonInfectedState, RecoveredState, …
  PROPRIÉTÉS   : hasAddress, hasCovidTest, … (member-of-household phrasing not emitted as spans)
  LITTÉRAUX    : postal code, building number, age numérique, date → constraints
"""

import os
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import List, Optional, Tuple

# ---------------------------------------------------------------------------
# Vocabulaire KG
# ---------------------------------------------------------------------------

# Prénoms présents dans le KG (person:person_<prenom>_…)
KG_FIRST_NAMES = {
    "adam", "amina", "anass", "bilal", "fatima", "hana", "hassan",
    "ikram", "imane", "jalal", "karim", "layla", "mehdi", "nadia",
    "nora", "omar", "rachid", "reda", "salma", "samira", "soukaina",
    "tarik", "youssef", "zineb",
}

# Noms de famille présents dans le KG
KG_FAMILY_NAMES = {
    "alaoui", "amrani", "benjelloun", "benkirane", "bennani", "bensaid",
    "berrada", "chami", "chraibi", "el fassi", "el_fassi", "fassi",
    "filali", "idrissi", "lahlou", "mouline", "qadiri", "rais",
    "sekhsoukh", "slaoui", "tazi", "zerhouni",
}

# Villes présentes dans le KG (covid:Casablanca, covid:Rabat, covid:Tangier)
KG_CITIES = {"casablanca", "rabat", "tangier", "tanger"}

# Types de voies dans les adresses KG
KG_STREET_TYPES = {"rue", "avenue", "boulevard", "chemin"}

# Noms de rues connus dans le KG (extrait du TTL)
KG_KNOWN_STREETS = {
    "anfa", "zerktouni", "souissi", "agdal", "moulay youssef",
    "ibn battuta", "hassan ii", "mohammed v",
    # rues françaises dans les adresses secondaires (hasStreet literals)
    "aurore dupuis", "barthelemy", "benjamin leclercq", "blanchard",
    "boulay", "boutin", "bouvier", "charpentier", "da costa", "delorme",
    "dorothée boulanger", "dorothée salmon", "fabre", "fernandes",
    "guy nguyen", "langlois", "leclercq", "loic guillot", "louis guillet",
    "nicole dos santos", "petit", "pichon", "richard", "roger langlois",
    "sauvage", "thibault", "valette", "victoire hardy",
    "resistance", "julien", "de julien",
}

# Classes OWL du KG (labels anglais + variantes NL courantes)
KG_CLASSES_PATTERNS = [
    # HealthState
    (r"\b(infected\s+state|infected)\b", "InfectedState"),
    (r"\b(non[- ]?infected\s+state|non[- ]?infected)\b", "NonInfectedState"),
    (r"\b(recovered\s+state|recovered)\b", "RecoveredState"),
    (r"\b(asymptomatic\s+infected\s+state)\b", "InfectedStateAsymptomatic"),
    (r"\b(symptomatic\s+infected\s+state)\b", "InfectedStateSymptomatic"),
    (r"\b(asymptomatic\s+recovered(?:\s+state)?(?:\s+with(?:out)?\s+test)?)\b", "RecoveredStateAsymptomatic"),
    (r"\b(symptomatic\s+recovered(?:\s+state)?(?:\s+with(?:out)?\s+test)?)\b", "RecoveredStateSymptomatic"),
    (r"\b(health\s+state(?:\s+covid)?|covid\s+health\s+state)\b", "HealthStateCovid"),
    # Person subtypes
    (r"\b(senior\s+person|senior)\b", "SeniorPerson"),
    (r"\b(super[- ]?spreaders?)\b", "SuperSpreader"),
    (r"\b(vaccinated\s+super[- ]?spreader)\b", "VaccinatedSuperSpreader"),
    (r"\b(breakthrough\s+infection\s+person|breakthrough\s+infection)\b", "BreakThroughInfectionPerson"),
    (r"\b(resistant\s+person(?:\s+covid)?|covid\s+resistant)\b", "ResistantPerson"),
    (r"\b(person\s+at\s+risk|at\s+risk)\b", "PersonAtRisk"),
    (r"\bperson\s+pd\b", "PersonPD"),
    (r"\bpersonpd\b", "PersonPD"),
    (r"\bperson\s+p\s*d\b", "PersonPD"),
    (r"\b(vaccinated\s+person|vaccinated)\b", "VaccinatedPerson"),
    (r"\b(contact\s+persons?)\b", "ContactPerson"),
    (r"\b(contact\s+with\s+positive\s+case)\b", "ContactWithPositiveCase"),
    # Other classes
    (r"\b(covid(?:[- ]?19)?\s+(?:death|died?))\b", "CovidDeath"),
    (r"\b(covid(?:[- ]?19)?\s+test|covid\s+test\s+visit)\b", "CovidTest"),
    (r"\b(covid(?:[- ]?19)?\s+vaccine|vaccine)\b", "COVID19-Vaccine"),
    (r"\b(vaccine\s+shot|vaccination\s+shot|shots?)\b", "VaccineShot"),
    (r"\b(vaccinations?(?:\s+course)?)\b", "Vaccination"),
    (r"\b(symptoms?)\b", "Symptom"),
    (r"\b(households?)\b", "Household"),
    (r"\b(measures?)\b", "Measure"),
    (r"\b(time\s+instants?)\b", "TimeInstant"),
    # Standalone "household" / "person" omitted: generic-only; hurts retrieval vs KG structure.
]

# Propriétés OWL → patterns NL
KG_PROPERTY_PATTERNS = [
    (r"\b(has\s+address|address\s+of)\b", "hasAddress"),
    (r"\b(has\s+(?:a\s+)?covid(?:[- ]?19)?\s+test|covid\s+test\s+(?:visit\s+)?(?:id\s+)?|test\s+visit)\b",
     "hasCovidTest"),
    (r"\b(has\s+(?:been\s+)?vaccinated|vaccination\s+course)\b", "hasBeenVaccinated"),
    (r"\b(has\s+state|health\s+state(?:\s+of)?)\b", "hasState"),
    (r"\b(free\s+of\s+(?:any\s+)?symptoms?|symptom[- ]?free|no\s+symptoms?|without\s+symptoms?|is\s+free\s+of\s+symptoms?)\b",
     "isFreeSymptom"),
    (r"\b(postal\s+code|zip\s+code|post\s+code)\b", "hasPostalCode"),
    (r"\b(street(?:\s+name)?|street\s+of(?:\s+the\s+address)?)\b", "hasStreet"),
    (r"\b(building(?:\s+number)?)\b", "hasBuilding"),
    (r"\b(unit\s+number)\b", "hasUnitNumber"),
    (r"\b(city(?:\s+of)?|located\s+in)\b", "hasCity"),
    (r"\b(birth\s*date|date\s+of\s+birth)\b", "birthDate"),
    (r"\b(age(?:\s+of)?|years?\s+old)\b", "hasAge"),
    (r"\b(sex|gender|male|female)\b", "hasSex"),
    (r"\b(licensed\s+driver|driver'?s?\s+license|driving\s+license|is\s+a\s+licensed\s+driver)\b", "isLicensedDriver"),
    (r"\b(has\s+(?:a\s+)?(?:covid(?:[- ]?19)?\s+)?result|test\s+result|outcome(?:\s+test)?)\b", "hasOutcomeTest"),
    (r"\b(positive(?:\s+(?:test|result))?)\b", "Positive"),
    (r"\b(negative(?:\s+(?:test|result))?)\b", "Negative"),
    (r"\b(has\s+symptom|symptom(?:atic)?)\b", "hasSymptom"),
    (r"\b(transmits?\s+covid|transmission)\b", "transmitsCovidTo"),
    (r"\b(vaccinated\s+with|isVaccinatedWith)\b", "isVaccinatedWith"),
    (r"\b(vaccination\s+status)\b", "vaccinationStatus"),
    (r"\b(booster\s+(?:dose|shot))\b", "BoosterShot"),
    (r"\b(first\s+dose(?:\s+shot)?)\b", "FirstDoseShot"),
    (r"\b(second\s+dose(?:\s+shot)?)\b", "SecondDoseShot"),
    (r"\b(third\s+dose(?:\s+shot)?)\b", "ThirdDoseShot"),
    (r"\b(calendar\s+day)\b", "calendarDay"),
    (r"\b(duration(?:\s+of)?|age\s+duration)\b", "duration"),
    (r"\b(value\s+duration)\b", "durationValue"),
    (r"\b(begins?\s+(?:on|at)|started?\s+(?:on|at)|commenced?\s+on)\b", "beginOf"),
    (r"\b(ends?\s+(?:on|at))\b", "endOf"),
    (r"\b(exists?\s+at|at\s+(?:the\s+)?date)\b", "existsAt"),
    (r"\b(manifestation\s+of|is\s+a\s+manifestation\s+of)\b", "manifestationOf"),
]

# ---------------------------------------------------------------------------
# Dataclass span
# ---------------------------------------------------------------------------

@dataclass
class ExtractedSpan:
    text: str
    normalized_text: str
    span_type: str          # "entity_ref" | "class_ref" | "property_ref" | "literal_constraint"
    kg_target: str          # URI fragment ou nom de classe/propriété KG
    char_start: int
    char_end: int
    source: str = "rule_based"
    queryable: bool = True  # False si c'est une contrainte littérale (→ pas Chroma)
    homonym_suffix: int | None = None

# ---------------------------------------------------------------------------
# Fonctions utilitaires
# ---------------------------------------------------------------------------

def normalize(text: str) -> str:
    return re.sub(r'\s+', ' ', text.strip().lower())


# English-format month names → ISO date segment (calendar_day linking).
DATE_EN = re.compile(
    r"\b(january|february|march|april|may|june|july|august|"
    r"september|october|november|december)\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})\b",
    re.IGNORECASE,
)

_CONTACT_ID = re.compile(r"\b(contact\s+(\d{4,6}))\b", re.IGNORECASE)

_CAMEL_CLASS = re.compile(r"\b([A-Z][a-z]+(?:[A-Z][a-z]+)+)\b")

_PREFIXED_PERSON = re.compile(
    r"\bperson\s+([a-z][a-z'-]*)\s+([a-z][a-z'-]*)\s+(\d+)\b",
    re.IGNORECASE,
)


_MONTH_TO_NUM = {
    "january": "01",
    "february": "02",
    "march": "03",
    "april": "04",
    "may": "05",
    "june": "06",
    "july": "07",
    "august": "08",
    "september": "09",
    "october": "10",
    "november": "11",
    "december": "12",
}


def english_date_match_to_iso(m: re.Match) -> str:
    """Normalize DATE_EN capture to ``YYYY-MM-DD``."""
    month_key = m.group(1).lower()
    day = m.group(2).zfill(2)
    year = m.group(3)
    month_num = _MONTH_TO_NUM[month_key]
    return f"{year}-{month_num}-{day}"


def camel_case_tokens_to_normalized_alias(camel: str) -> str:
    """``PersonAtRisk`` → ``person at risk`` for dictionary alias lookup."""
    spaced = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", camel)
    return normalize(spaced)


# CamelCase token (no spaces) → KG class name when known; otherwise keep surface form.
CAMEL_COMPACT_TO_KG: dict[str, str] = {
    "seniorperson": "SeniorPerson",
    "personatrisk": "PersonAtRisk",
    "superspreader": "SuperSpreader",
    "vaccinatedsuperspreader": "VaccinatedSuperSpreader",
    "breakthroughinfectionperson": "BreakThroughInfectionPerson",
    "resistantperson": "ResistantPerson",
    "vaccinatedperson": "VaccinatedPerson",
    "contactperson": "ContactPerson",
    "infectedstate": "InfectedState",
    "noninfectedstate": "NonInfectedState",
    "recoveredstate": "RecoveredState",
    "healthstatecovid": "HealthStateCovid",
    "covidtest": "CovidTest",
    "covidvaccine": "COVID19-Vaccine",
    "coviddeath": "CovidDeath",
    "personpd": "PersonPD",
}


# Normalized single-token (or exact phrase) spans never sent to retrieval.
GENERIC_SPAN_NORMALIZED_EXACT = frozenset({
    "person",
    "individual",
    "member",
    "household",
})

# Class / property targets to drop as query spans (generic anchors).
GENERIC_KG_TARGETS = frozenset({"Person", "isMemberOfHousehold"})


def _span_is_generic(s: ExtractedSpan) -> bool:
    nt = (s.normalized_text or "").strip()
    if nt in GENERIC_SPAN_NORMALIZED_EXACT:
        return True
    if s.kg_target in GENERIC_KG_TARGETS:
        return True
    # Standalone "person" / "individual" in longer property text
    if s.span_type == "property_ref" and nt in {
        "member of household",
        "members of household",
        "member of the household",
        "members of the household",
        "is member of household",
    }:
        return True
    return False


def deduplicate_spans(spans: List[ExtractedSpan]) -> List[ExtractedSpan]:
    """
    Supprime les spans dominés : si A est un sous-span strict de B
    et pointe vers le même kg_target, on garde le plus long.
    Si deux spans ont exactement le même (char_start, char_end), on déduplique.
    Si un literal_constraint et un property_ref partagent la même plage de caractères,
    on conserve le literal_constraint (ex. opérateurs de comparaison, sexe).
    """
    by_position: dict[Tuple[int, int], List[ExtractedSpan]] = defaultdict(list)
    for s in spans:
        by_position[(s.char_start, s.char_end)].append(s)

    def _pick_for_exact_position(group: List[ExtractedSpan]) -> ExtractedSpan:
        literals = [x for x in group if x.span_type == "literal_constraint"]
        if literals:
            return literals[0]
        return group[0]

    result = [_pick_for_exact_position(g) for g in by_position.values()]

    # Supprime les sous-spans stricts avec même kg_target
    final = []
    for s in result:
        dominated = False
        for other in result:
            if s is other:
                continue
            if (other.char_start <= s.char_start and other.char_end >= s.char_end
                    and (other.char_start < s.char_start or other.char_end > s.char_end)
                    and other.kg_target == s.kg_target):
                dominated = True
                break
        if not dominated:
            final.append(s)

    return sorted(final, key=lambda x: x.char_start)


# ---------------------------------------------------------------------------
# Règles d'extraction
# ---------------------------------------------------------------------------

def _ranges_overlap(a: Tuple[int, int], b: Tuple[int, int]) -> bool:
    return max(a[0], b[0]) < min(a[1], b[1])


class KGSpanExtractor:
    """
    Extracteur de spans guidé par la structure de covid_inferred.ttl.
    Produit des spans précis, directement liables à une entité/propriété KG.
    Adresses : décomposées en numéro + rue + ville (jamais une seule span complète).
    """

    def __init__(self, debug: Optional[bool] = None) -> None:
        if debug is None:
            debug = os.environ.get("KG_SPAN_DEBUG", "").lower() in ("1", "true", "yes")
        self.debug = bool(debug)

    def extract(self, question: str, debug: Optional[bool] = None) -> List[ExtractedSpan]:
        """Point d'entrée principal."""
        dbg = self.debug if debug is None else bool(debug)
        q = question
        q_lower = normalize(q)

        base_spans: List[ExtractedSpan] = []
        base_spans += self._extract_person_names(q, q_lower)
        base_spans += self._extract_prefixed_person_names(q, q_lower)
        base_spans += self._extract_household_ids(q, q_lower)
        address_spans, detected_full_addresses, address_covered = self._extract_address_refs_split(
            q, q_lower
        )
        tail_spans: List[ExtractedSpan] = []
        tail_spans += self._extract_covid_test_ids(q, q_lower)
        tail_spans += self._extract_vaccination_course_ids(q, q_lower)
        tail_spans += self._extract_resource_item_refs(q, q_lower)
        tail_spans += self._extract_duration_age_ids(q, q_lower)
        tail_spans += self._extract_calendar_day_refs(q, q_lower)
        tail_spans += self._extract_contact_event_ids(q, q_lower)
        tail_spans += self._extract_class_refs(q, q_lower)
        tail_spans += self._extract_literal_constraints(q, q_lower, address_spans, address_covered)
        tail_spans += self._extract_property_refs(q, q_lower)

        spans = base_spans + address_spans + tail_spans
        spans = deduplicate_spans(spans)
        spans = [s for s in spans if not _span_is_generic(s)]

        if dbg:
            print("[kg_span_extractor] ORIGINAL SPANS (non-address extractors + full address strings):")
            for s in base_spans + tail_spans:
                print(f"  - {s.text!r} | norm={s.normalized_text!r} | {s.span_type} | {s.kg_target}")
            for a in detected_full_addresses:
                print(f"  - {a!r}  (full address, split for retrieval)")
            print("[kg_span_extractor] DETECTED ADDRESS SPANS (full strings; not sent to retrieval):")
            for a in detected_full_addresses:
                print(f"  - {a!r}")
            print("[kg_span_extractor] FINAL SPLIT / FILTERED SPANS (subspans only for addresses):")
            for s in spans:
                print(f"  - {s.text!r} | norm={s.normalized_text!r} | {s.span_type} | {s.kg_target}")

        return spans

    # ------------------------------------------------------------------
    # R1 — Noms de personnes
    # ------------------------------------------------------------------
    def _extract_person_names(self, q: str, q_lower: str) -> List[ExtractedSpan]:
        """
        Détecte les références à person:person_<prenom>_<nom>_<numero>.
        Patterns:
          - "Adam Amrani 3"  / "adam amrani 2"
          - "Bilal Filali, who is 2 years old"  → juste "Bilal Filali"
          - "adam amrani" sans numéro (span partiel, toujours utile)
        """
        spans = []
        # Construire un pattern dynamique sur les prénoms KG
        first_name_pat = r'(?:' + '|'.join(sorted(KG_FIRST_NAMES, key=len, reverse=True)) + r')'
        # Nom de famille (un ou deux tokens, ex. "el fassi")
        family_pat = r'(?:el\s+)?(?:' + '|'.join(sorted(KG_FAMILY_NAMES - {"el fassi", "el_fassi"}, key=len, reverse=True)) + r')'

        # Pattern complet : prénom + nom [+ numéro optionnel]
        # Le numéro de suffixe (ex: "adam amrani 3") doit être capturé
        # avant une virgule ou fin de phrase
        full_pattern = (
            r'\b(' + first_name_pat + r')\s+(' + family_pat + r')'
            r'(?:\s+(\d+))?'            # numéro suffixe optionnel
            r'(?=\s*[,\.?!;]|\s+(?:who|aged?|born|is|has|was|the|a\b)|$)'
        )

        for m in re.finditer(full_pattern, q_lower):
            first = m.group(1).strip()
            family = m.group(2).strip()
            number = m.group(3)

            # Offsets : conserve le suffixe homonyme numérique s'il est présent.
            start = m.start()
            if number:
                end = m.end(3)
                span_text = q[start:end].strip()
                homonym_suffix = int(number)
            else:
                actual_end = start
                for i, _ in enumerate(q_lower[start:]):
                    if q_lower[start : start + i + 1].endswith(family):
                        actual_end = start + i + 1
                        break
                end = actual_end if actual_end > start else m.end(2)
                span_text = q[start:end].strip()
                homonym_suffix = None

            kg_target = f"person_{'_'.join(first.split())}_{family.replace(' ', '_')}"

            spans.append(ExtractedSpan(
                text=span_text,
                normalized_text=normalize(span_text),
                span_type="entity_ref",
                kg_target=kg_target,
                char_start=start,
                char_end=end,
                queryable=True,
                homonym_suffix=homonym_suffix,
            ))

        return spans

    def _extract_prefixed_person_names(self, q: str, q_lower: str) -> List[ExtractedSpan]:
        """
        ``person amina chraibi 2`` → entity_ref homonym pattern not covered by first/last KG lists alone.
        """
        spans: List[ExtractedSpan] = []
        for m in _PREFIXED_PERSON.finditer(q_lower):
            first = m.group(1).strip()
            family = m.group(2).strip()
            number = m.group(3)
            span_text = q[m.start() : m.end()].strip()
            kg_target = f"person_{'_'.join(first.split())}_{family.replace(' ', '_')}"
            spans.append(
                ExtractedSpan(
                    text=span_text,
                    normalized_text=normalize(span_text),
                    span_type="entity_ref",
                    kg_target=kg_target,
                    char_start=m.start(),
                    char_end=m.end(),
                    queryable=True,
                    homonym_suffix=int(number),
                )
            )
        return spans

    # ------------------------------------------------------------------
    # R2 — Household IDs
    # ------------------------------------------------------------------
    def _extract_household_ids(self, q: str, q_lower: str) -> List[ExtractedSpan]:
        """
        Détecte household family 0014, household family 0001, …
        KG: gci-shelters-owl:household_family_<NNNN>
        """
        spans = []
        # Pattern: "household family <NNNN>" ou "household <NNNN>"
        pat = r'\b(household(?:\s+family)?\s+(\d{1,4}))\b'
        for m in re.finditer(pat, q_lower):
            hh_num = m.group(2).zfill(4)
            spans.append(ExtractedSpan(
                text=q[m.start():m.end()],
                normalized_text=normalize(m.group(0)),
                span_type="entity_ref",
                kg_target=f"household_family_{hh_num}",
                char_start=m.start(),
                char_end=m.end(),
                queryable=True,
            ))
        return spans

    # ------------------------------------------------------------------
    # R3 — Références d'adresse
    # ------------------------------------------------------------------
    def _make_address_subspans(self, q: str, m: re.Match, *, with_city: bool) -> List[ExtractedSpan]:
        """Never emit one aggregated address span: building, street (type+name), optional city only."""
        spans: List[ExtractedSpan] = []
        b0, b1 = m.start(1), m.end(1)
        btxt = q[b0:b1].strip()
        spans.append(
            ExtractedSpan(
                text=btxt,
                normalized_text=normalize(btxt),
                span_type="literal_constraint",
                kg_target="hasBuilding",
                char_start=b0,
                char_end=b1,
                queryable=False,
            )
        )
        s0, s1 = m.start(2), m.end(3)
        st_txt = q[s0:s1].strip()
        stype = m.group(2)
        sname = m.group(3).strip()
        spans.append(
            ExtractedSpan(
                text=st_txt,
                normalized_text=normalize(st_txt),
                span_type="entity_ref",
                kg_target=f"street_{stype}_{sname.replace(' ', '_')}",
                char_start=s0,
                char_end=s1,
                queryable=True,
            )
        )
        if with_city and m.lastindex >= 4 and m.group(4):
            c0, c1 = m.start(4), m.end(4)
            ctxt = q[c0:c1].strip()
            spans.append(
                ExtractedSpan(
                    text=ctxt,
                    normalized_text=normalize(ctxt),
                    span_type="entity_ref",
                    kg_target=f"city_{m.group(4)}",
                    char_start=c0,
                    char_end=c1,
                    queryable=True,
                )
            )
        return spans

    def _extract_address_refs_split(
        self, q: str, q_lower: str
    ) -> Tuple[List[ExtractedSpan], List[str], List[Tuple[int, int]]]:
        """
        Building + street keyword + street name + optional trailing city.
        Only subspans are emitted, e.g. "7 boulevard anfa casablanca" -> 7, boulevard anfa, casablanca.
        Also returns full matched address strings for debug.
        """
        spans: List[ExtractedSpan] = []
        detected_full: List[str] = []

        street_type_pat = "|".join(sorted(KG_STREET_TYPES, key=len, reverse=True))
        cities_alt = "|".join(sorted(KG_CITIES, key=len, reverse=True))
        no_city_in_name = rf"(?!\b(?:{cities_alt})\b)"
        street_name_chunk = rf"(?:{no_city_in_name}[a-z]+\s*)+"

        pat_with_city = re.compile(
            rf"\b(\d+)\s+({street_type_pat})\s+({street_name_chunk})"
            rf"(?:\s*,\s*|\s+)\b({cities_alt})\b"
            rf"(?:\s+(\d+))?\b",
            re.IGNORECASE,
        )
        pat_no_city = re.compile(
            rf"\b(\d+)\s+({street_type_pat})\s+({street_name_chunk})\b"
            rf"(?!(?:\s*,\s*|\s+)\b(?:{cities_alt})\b)",
            re.IGNORECASE,
        )

        covered: List[Tuple[int, int]] = []

        for m in pat_with_city.finditer(q_lower):
            detected_full.append(q[m.start() : m.end()].strip())
            spans.extend(self._make_address_subspans(q, m, with_city=True))
            covered.append((m.start(), m.end()))

        for m in pat_no_city.finditer(q_lower):
            if any(_ranges_overlap((m.start(), m.end()), r) for r in covered):
                continue
            detected_full.append(q[m.start() : m.end()].strip())
            spans.extend(self._make_address_subspans(q, m, with_city=False))
            covered.append((m.start(), m.end()))

        def _span_covers_pos(char_pos: int) -> bool:
            for s in spans:
                if s.char_start <= char_pos < s.char_end:
                    return True
            for rs, re_ in covered:
                if rs <= char_pos < re_:
                    return True
            return False

        if re.search(r"\b(?:address|street|postal\s+code|building)\b", q_lower):
            for city in KG_CITIES:
                for m in re.finditer(rf"\b({re.escape(city)})\b", q_lower):
                    if _span_covers_pos(m.start()):
                        continue
                    spans.append(
                        ExtractedSpan(
                            text=q[m.start() : m.end()],
                            normalized_text=city,
                            span_type="entity_ref",
                            kg_target=f"city_{city}",
                            char_start=m.start(),
                            char_end=m.end(),
                            queryable=True,
                        )
                    )

        for street_kw in sorted(KG_KNOWN_STREETS, key=len, reverse=True):
            pat_street = r"\b(" + re.escape(street_kw) + r")\b"
            for m in re.finditer(pat_street, q_lower):
                if _span_covers_pos(m.start()):
                    continue
                prefix_m = re.search(
                    rf"\b({street_type_pat})\s+$",
                    q_lower[: m.start()],
                )
                if prefix_m:
                    full_start = prefix_m.start()
                    full_text = q[full_start : m.end()].strip()
                else:
                    full_start = m.start()
                    full_text = q[m.start() : m.end()].strip()

                spans.append(
                    ExtractedSpan(
                        text=full_text,
                        normalized_text=normalize(full_text),
                        span_type="entity_ref",
                        kg_target=f"street_{street_kw.replace(' ', '_')}",
                        char_start=full_start,
                        char_end=m.end(),
                        queryable=True,
                    )
                )
                break

        return spans, detected_full, covered
    # ------------------------------------------------------------------
    # R4 — COVID Test visit IDs
    # ------------------------------------------------------------------
    def _extract_covid_test_ids(self, q: str, q_lower: str) -> List[ExtractedSpan]:
        """
        Détecte covid:covid_test_visit_<NNNNN>.
        Patterns: "covid test visit 00282", "test visit 00134", "test visit ID 00061"
        """
        spans = []
        pat = r'\b((?:covid(?:[- ]?19)?\s+)?test\s+(?:visit\s+)?(?:id\s+)?(\d{4,6}))\b'
        for m in re.finditer(pat, q_lower):
            test_id = m.group(2).zfill(5)
            spans.append(ExtractedSpan(
                text=q[m.start():m.end()],
                normalized_text=normalize(m.group(1)),
                span_type="entity_ref",
                kg_target=f"covid_test_visit_{test_id}",
                char_start=m.start(),
                char_end=m.end(),
                queryable=True,
            ))
        return spans

    # ------------------------------------------------------------------
    # R5 — Vaccination course IDs
    # ------------------------------------------------------------------
    def _extract_vaccination_course_ids(self, q: str, q_lower: str) -> List[ExtractedSpan]:
        """
        Détecte covid:vaccination_course_<NNNNN>.
        Patterns: "vaccination course 00388", "vaccination course 00042"
        """
        spans = []
        pat = r'\b(vaccination\s+course\s+(\d{4,6}))\b'
        for m in re.finditer(pat, q_lower):
            course_id = m.group(2).zfill(5)
            spans.append(ExtractedSpan(
                text=q[m.start():m.end()],
                normalized_text=normalize(m.group(1)),
                span_type="entity_ref",
                kg_target=f"vaccination_course_{course_id}",
                char_start=m.start(),
                char_end=m.end(),
                queryable=True,
            ))
        return spans

    def _extract_contact_event_ids(self, q: str, q_lower: str) -> List[ExtractedSpan]:
        """
        ``contact 00023`` → covid contact_event instance (dictionary alias ``contact 00023``).
        """
        spans: List[ExtractedSpan] = []
        for m in _CONTACT_ID.finditer(q_lower):
            cid = m.group(2).zfill(5)
            surface = m.group(1)
            spans.append(
                ExtractedSpan(
                    text=q[m.start() : m.end()],
                    normalized_text=normalize(surface),
                    span_type="entity_ref",
                    kg_target=f"contact_event_{cid}",
                    char_start=m.start(),
                    char_end=m.end(),
                    queryable=True,
                )
            )
        return spans

    def _extract_resource_item_refs(self, q: str, q_lower: str) -> List[ExtractedSpan]:
        """
        Détecte des références de type resource_item_<NNNNN>.
        Patterns: "resource item 00042", "resource items 42"
        """
        spans = []
        pat = r'\b(resource\s+items?\s+(\d{1,6}))\b'
        for m in re.finditer(pat, q_lower):
            item_id = m.group(2).zfill(5)
            spans.append(
                ExtractedSpan(
                    text=q[m.start():m.end()],
                    normalized_text=normalize(m.group(1)),
                    span_type="entity_ref",
                    kg_target=f"resource_item_{item_id}",
                    char_start=m.start(),
                    char_end=m.end(),
                    queryable=True,
                )
            )
        return spans

    # ------------------------------------------------------------------
    # R6 — Duration / Age IDs
    # ------------------------------------------------------------------
    def _extract_duration_age_ids(self, q: str, q_lower: str) -> List[ExtractedSpan]:
        """
        Détecte covid:duration_person_<prenom>_<nom> et covid:duration_measure_<NNNNN>.
        Patterns:
          "age duration 01007"  → duration_measure
          "value duration 00406" → durationAge / hasValue
          "aged 58" → contrainte numérique (→ extracted_constraints, pas Chroma)
          "2 years old" → contrainte numérique
        """
        spans = []

        # duration IDs explicites
        for pat, kg_prefix in [
            (r'\b(age\s+duration\s+(\d{4,6}))\b', "duration_measure"),
            (r'\b(value\s+duration\s+(\d{4,6}))\b', "duration_value"),
            (r'\b(duration(?:\s+measure)?\s+(\d{4,6}))\b', "duration_measure"),
        ]:
            for m in re.finditer(pat, q_lower):
                dur_id = m.group(2).zfill(5)
                spans.append(ExtractedSpan(
                    text=q[m.start():m.end()],
                    normalized_text=normalize(m.group(1)),
                    span_type="entity_ref",
                    kg_target=f"{kg_prefix}_{dur_id}",
                    char_start=m.start(),
                    char_end=m.end(),
                    queryable=True,
                ))

        # "aged X" ou "X years old" → constraint, pas Chroma
        for pat in [r'\baged?\s+(\d+)\b', r'\b(\d+)\s+years?\s+old\b']:
            for m in re.finditer(pat, q_lower):
                spans.append(ExtractedSpan(
                    text=q[m.start():m.end()],
                    normalized_text=normalize(q[m.start():m.end()]),
                    span_type="literal_constraint",
                    kg_target="hasAge",
                    char_start=m.start(),
                    char_end=m.end(),
                    queryable=False,   # → extracted_constraints
                ))

        return spans

    # ------------------------------------------------------------------
    # R7 — Calendar day / dates
    # ------------------------------------------------------------------
    def _extract_calendar_day_refs(self, q: str, q_lower: str) -> List[ExtractedSpan]:
        """
        Détecte covid:calendar_day_<YYYY>_<MM>_<DD>_<N>.
        Patterns:
          "April 9, 2021" / "May 3, 2021" / "October 26, 2020" / "August 15, 2021"
          "2021-04-09" / "April 9th 2021"
        """
        spans = []

        # English dates → ISO-normalized literals (linked as calendar_day via alias / filters).
        for m in DATE_EN.finditer(q):
            iso = english_date_match_to_iso(m)
            spans.append(
                ExtractedSpan(
                    text=q[m.start() : m.end()].strip(),
                    normalized_text=iso,
                    span_type="literal_constraint",
                    kg_target="calendarDay",
                    char_start=m.start(),
                    char_end=m.end(),
                    queryable=False,
                )
            )

        # ISO: "2021-04-09"
        pat_iso = r'\b(\d{4})-(\d{2})-(\d{2})\b'
        for m in re.finditer(pat_iso, q_lower):
            y, mo, d = m.group(1), m.group(2), m.group(3)
            spans.append(ExtractedSpan(
                text=q[m.start():m.end()],
                normalized_text=q_lower[m.start():m.end()],
                span_type="entity_ref",
                kg_target=f"calendar_day_{y}_{mo}_{d}",
                char_start=m.start(),
                char_end=m.end(),
                queryable=True,
            ))

        return spans

    # ------------------------------------------------------------------
    # R8 — Références de classes OWL
    # ------------------------------------------------------------------
    def _extract_class_refs(self, q: str, q_lower: str) -> List[ExtractedSpan]:
        spans = []
        for pattern, class_name in KG_CLASSES_PATTERNS:
            for m in re.finditer(pattern, q_lower, re.IGNORECASE):
                spans.append(ExtractedSpan(
                    text=q[m.start():m.end()],
                    normalized_text=normalize(m.group(0)),
                    span_type="class_ref",
                    kg_target=class_name,
                    char_start=m.start(),
                    char_end=m.end(),
                    queryable=True,
                ))

        # CamelCase class tokens: normalize to spaced lowercase for alias retrieval (R3).
        for m in _CAMEL_CLASS.finditer(q):
            surface = m.group(1)
            compact = re.sub(r"[^a-zA-Z]", "", surface).lower()
            kg_class = CAMEL_COMPACT_TO_KG.get(compact, surface)
            norm_alias = camel_case_tokens_to_normalized_alias(surface)
            spans.append(
                ExtractedSpan(
                    text=q[m.start() : m.end()],
                    normalized_text=norm_alias,
                    span_type="class_ref",
                    kg_target=kg_class,
                    char_start=m.start(),
                    char_end=m.end(),
                    queryable=True,
                )
            )
        return spans

    # ------------------------------------------------------------------
    # R8b — Contraintes littérales (âge, code postal, opérateurs, etc.)
    # ------------------------------------------------------------------
    def _extract_literal_constraints(
        self,
        q: str,
        q_lower: str,
        address_spans: List[ExtractedSpan],
        address_covered: List[Tuple[int, int]],
    ) -> List[ExtractedSpan]:
        """
        Valeurs littérales et opérateurs → literal_constraint (pas Chroma).
        Appelé avant _extract_property_refs (ex. opérateurs retirés de KG_PROPERTY_PATTERNS).
        """
        spans: List[ExtractedSpan] = []
        seen: set[Tuple[int, int]] = set()

        def _clause_end_idx(start: int) -> int:
            n = len(q_lower)
            j = start
            while j < n and q_lower[j] not in ".?!;":
                j += 1
            return j

        def _sentence_start(idx: int) -> int:
            j = idx - 1
            while j >= 0 and q_lower[j] not in ".?!;":
                j -= 1
            return j + 1

        def _range_overlaps_any(r0: int, r1: int, ranges: List[Tuple[int, int]]) -> bool:
            for a, b in ranges:
                if max(r0, a) < min(r1, b):
                    return True
            return False

        def _digit_span_handled_by_address(d0: int, d1: int) -> bool:
            for s in address_spans:
                if s.span_type == "entity_ref" and s.kg_target.startswith("building_"):
                    if s.char_start <= d0 and s.char_end >= d1:
                        return True
            return _range_overlaps_any(d0, d1, address_covered)

        def _append(t0: int, t1: int, kg_target: str) -> None:
            if t1 <= t0:
                return
            key = (t0, t1)
            if key in seen:
                return
            seen.add(key)
            spans.append(
                ExtractedSpan(
                    text=q[t0:t1],
                    normalized_text=normalize(q[t0:t1]),
                    span_type="literal_constraint",
                    kg_target=kg_target,
                    char_start=t0,
                    char_end=t1,
                    queryable=False,
                )
            )

        # --- Postal codes (4–6 digits within 6 tokens of trigger; bare 5-digit) ---
        postal_triggers = (
            r"\bpostal\s+code\b",
            r"\bzip\s+code\b",
            r"\bcode\s+postal\b",
        )
        for trig_re in postal_triggers:
            for tm in re.finditer(trig_re, q_lower):
                ss = _sentence_start(tm.start())
                ce = _clause_end_idx(ss)
                clause = q_lower[ss:ce]
                tokens: List[Tuple[str, int, int]] = []
                for wm in re.finditer(r"\S+", clause):
                    tokens.append((wm.group(0), ss + wm.start(), ss + wm.end()))
                trigger_idxs: set[int] = set()
                for i, (_, abs_s, abs_e) in enumerate(tokens):
                    if max(abs_s, tm.start()) < min(abs_e, tm.end()):
                        trigger_idxs.add(i)
                if not trigger_idxs:
                    k = tm.end()
                    for i, (_, abs_s, _) in enumerate(tokens):
                        if abs_s >= k:
                            trigger_idxs.add(i)
                            break
                for i, (txt, abs_s, abs_e) in enumerate(tokens):
                    if not re.fullmatch(r"\d{4,6}", txt):
                        continue
                    if not any(abs(i - ti) <= 6 for ti in trigger_idxs):
                        continue
                    if _digit_span_handled_by_address(abs_s, abs_e):
                        continue
                    _append(abs_s, abs_e, "hasPostalCode")

        postal_signal = re.search(
            r"\bpostal\s+code\b|\bzip\s+code\b|\bcode\s+postal\b",
            q_lower,
        )
        if postal_signal:
            for dm in re.finditer(r"\b(\d{5})\b", q_lower):
                d0, d1 = dm.start(1), dm.end(1)
                if _digit_span_handled_by_address(d0, d1):
                    continue
                raw_before = q_lower[: dm.start(1)]
                if re.search(
                    r"(?:vaccination\s+course|(?:covid(?:[- ]?19)?\s+)?test\s+visit|test\s+visit\s+id|"
                    r"age\s+duration|value\s+duration|duration(?:\s+measure)?)\s+$",
                    raw_before,
                ):
                    continue
                _append(d0, d1, "hasPostalCode")

        # Legacy: bare "code" trigger (not postal/zip) + 5 digits in same clause
        for cm in re.finditer(r"\bcode\b", q_lower):
            before = q_lower[: cm.start()].rstrip()
            prev_tok = before.split()[-1] if before.split() else ""
            if prev_tok in ("postal", "zip"):
                continue
            c0 = cm.end()
            c1 = _clause_end_idx(c0)
            clause = q_lower[c0:c1]
            dm = re.search(r"\b(\d{5})\b", clause)
            if not dm:
                continue
            d0 = c0 + dm.start(1)
            d1 = c0 + dm.end(1)
            if _digit_span_handled_by_address(d0, d1):
                continue
            _append(d0, d1, "hasPostalCode")

        # --- Standalone building (not address sub-span) ---
        for m in re.finditer(r"\bbuilding(?:\s+number)?\s+(\d+)\b", q_lower):
            d0, d1 = m.start(1), m.end(1)
            if _digit_span_handled_by_address(d0, d1):
                continue
            _append(d0, d1, "hasBuilding")

        # --- Age (additions; "aged X" / "X years old" stay in _extract_duration_age_ids) ---
        for m in re.finditer(r"\bwho\s+is\s+(\d+\s+years?\s+old)\b", q_lower):
            _append(m.start(1), m.end(1), "hasAge")
        for m in re.finditer(r"\bage\s+of\s+\d+\b", q_lower):
            _append(m.start(), m.end(), "hasAge")
        for m in re.finditer(r"\bage\s+(\d+)\b(?!\s+duration)", q_lower):
            _append(m.start(), m.end(), "hasAge")

        # --- Test outcome: standalone positive / negative ---
        for m in re.finditer(r"\b(positive|negative)\b", q_lower):
            before = q_lower[: m.start()]
            prev_words = re.findall(r"\b\w+\b", before)
            if prev_words and prev_words[-1] in ("test", "result", "outcome"):
                continue
            _append(m.start(), m.end(), "hasOutcomeTest")

        # --- Day counts (not "calendar day") ---
        for m in re.finditer(r"(?<!\bcalendar\s)\b(\d+)\s+days?\b", q_lower):
            _append(m.start(), m.end(), "days")

        # --- Sex (person-context) ---
        if re.search(
            r"\b(?:persons?|people|individual|patients?|the\s+person|person|who|he|she|they)\b",
            q_lower,
        ):
            for m in re.finditer(r"\b(male|female)\b", q_lower):
                _append(m.start(), m.end(), "hasSex")

        # --- Comparison / aggregation operators ---
        comp_re = re.compile(
            r"\b(?:earliest|latest|smallest|largest|minimum|maximum|most\s+recent|"
            r"oldest|highest|lowest)\b",
            re.IGNORECASE,
        )
        for m in comp_re.finditer(q_lower):
            _append(m.start(), m.end(), "comparison_operator")

        return spans

    # ------------------------------------------------------------------
    # R9 — Références de propriétés OWL
    # ------------------------------------------------------------------
    def _extract_property_refs(self, q: str, q_lower: str) -> List[ExtractedSpan]:
        spans = []
        for pattern, prop_name in KG_PROPERTY_PATTERNS:
            for m in re.finditer(pattern, q_lower, re.IGNORECASE):
                # Ne pas créer un span properté si le texte fait ≤ 2 tokens génériques
                text = q[m.start():m.end()]
                spans.append(ExtractedSpan(
                    text=text,
                    normalized_text=normalize(text),
                    span_type="property_ref",
                    kg_target=prop_name,
                    char_start=m.start(),
                    char_end=m.end(),
                    queryable=True,
                ))
        return spans


# ---------------------------------------------------------------------------
# Intégration avec le pipeline existant
# ---------------------------------------------------------------------------

def extract_spans_for_pipeline(question: str,
                                ernie_spans: list = None,
                                extracted_constraints: list = None,
                                debug: bool = False) -> dict:
    """
    Wrapper compatible avec le format du pipeline existant.

    Retourne:
    {
        "rule_spans":  [str, ...],        # spans textuels rule-based
        "ernie_spans": [str, ...],        # spans ERNIE (inchangés)
        "final_spans": [str, ...],        # union dédupliquée
        "span_details": [ExtractedSpan],  # objets enrichis avec kg_target
        "literal_constraints": [dict],    # valeurs numériques/dates → pas Chroma
    }
    """
    extractor = KGSpanExtractor(debug=debug)
    all_spans = extractor.extract(question, debug=debug)

    rule_spans_queryable = [s for s in all_spans if s.queryable and s.span_type != "literal_constraint"]
    literal_constraints = [s for s in all_spans if not s.queryable]

    rule_span_texts = list(dict.fromkeys(s.normalized_text for s in rule_spans_queryable))

    ernie_span_texts = ernie_spans or []

    # Union : ERNIE apporte les noms propres hors-KG ou non détectés par les règles
    final_spans_set = list(dict.fromkeys(rule_span_texts + [
        normalize(e) for e in ernie_span_texts
        if normalize(e) not in set(rule_span_texts)
    ]))

    return {
        "rule_spans": rule_span_texts,
        "ernie_spans": ernie_span_texts,
        "final_spans": final_spans_set,
        "span_details": rule_spans_queryable,
        "literal_constraints": [
            {
                "text": s.text,
                "normalized_text": s.normalized_text,
                "constraint_type": s.kg_target,
            }
            for s in literal_constraints
        ],
    }


# ---------------------------------------------------------------------------
# Test rapide sur les 20 questions de l'eval
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    questions = [
        ("Q1",  "Is the postal code 20696 for the address at 7 Boulevard Anfa, Casablanca, associated with a person who is a member of household family 0014?"),
        ("Q2",  "What postal code is associated with the household of person adam amrani 3, obtained through their household and address?"),
        ("Q3",  "What is the total number of non-infected states?"),
        ("Q4",  "Is Bilal Filali, who is 2 years old, free of symptoms?"),
        ("Q5",  "Does the person aged 58 have no symptoms?"),
        ("Q6",  "What is the building number of the address on avenue de Julien?"),
        ("Q7",  "Is the person who completed vaccination course 00388 free of symptoms?"),
        ("Q8",  "Does the date April 9, 2021, correspond to the individual whose COVID-19 test commenced on that specific day?"),
        ("Q9",  "Is the postal code for 34 Boulevard Zerktouni, Casablanca 3, where a member of household family 0018 lives, 62896?"),
        ("Q10", "How many individuals belong to at least one of the categories SeniorPerson or PersonAtRisk?"),
        ("Q11", "Is the person linked to COVID-19 test visit 00282 symptom-free?"),
        ("Q12", "What is the number of senior persons residing in Tangier as determined through their household and address?"),
        ("Q13", "From the person associated with the COVID-19 test visit ID 00134 on August 15, 2021, which target has the earliest date?"),
        ("Q14", "How many addresses can be reached from the senior person who is a member of household family 0012 at 22 Avenue Mohammed V, Tangier 2?"),
        ("Q15", "Could you provide the street name for the address 5 rue Agdal Rabat 2, associated with a senior person who is part of household family 0011?"),
        ("Q16", "Is Adam Filali, who is 2 years old, free of symptoms?"),
        ("Q17", "Do you know the street for the address with building 398?"),
        ("Q18", "Out of the targets connected to the senior person with an age duration of 01007 and a value duration of 00406, which has the smallest numerical value?"),
        ("Q19", "Starting with the senior person who had a COVID-19 test visit 00061 on May 3, 2021, which target has the smallest date?"),
        ("Q20", "What is the date for the calendar day on which the vaccination course 00042 began on October 26, 2020?"),
    ]

    extractor = KGSpanExtractor()

    print("=" * 80)
    print("KG SPAN EXTRACTOR — EVAL 20 QUESTIONS")
    print("=" * 80)

    total_spans = 0
    total_literal = 0

    for qid, question in questions:
        result = extract_spans_for_pipeline(question)
        n_query  = len(result["rule_spans"])
        n_lit    = len(result["literal_constraints"])
        total_spans += n_query
        total_literal += n_lit

        print(f"\n{qid}: {question[:80]}...")
        print(f"  → {n_query} Chroma spans  |  {n_lit} literal constraints")

        for s in result["span_details"]:
            tag = f"[{s.span_type[:3].upper()}]"
            print(f"    {tag}  \"{s.text}\"  →  KG:{s.kg_target}")

        if result["literal_constraints"]:
            print("  CONSTRAINTS (→ SPARQL direct, pas Chroma):")
            for c in result["literal_constraints"]:
                print(f"    [LIT]  \"{c['text']}\"  →  {c['constraint_type']}")

    print()
    print("=" * 80)
    print(f"TOTAL : {total_spans} Chroma spans + {total_literal} literal constraints")
    print(f"        pour 20 questions = {total_spans/20:.1f} spans/question en moyenne")
    print("=" * 80)
