"""Rule-based question-type routing for the KGQA single-hop entry path (router v4, 2026-12-02).

Router v3 (question_type_detector_v3.py) with the hop structure estimated by routing.structural_hop_estimator_v4
(rules L1-L6 documented there) and an extended aggregation lexicon (L4). Tuned on dev questions only.
Routers v1, v2 and v3 remain importable and unchanged.
"""

from __future__ import annotations

import re
from typing import Final

QuestionType = str
RoutingReason = str

_COUNT_PATTERN: Final = re.compile(
    r"\b(how many|total number|count(?: of)?|number of|how large|how often|headcount|tally|size(?: of| for)?|total(?: amount)?(?: of)?)\b",  # L4
    re.IGNORECASE,
)
_YEAR_PATTERN: Final = re.compile(r"\b(?:in|during)\s+(19|20)\d{2}\b", re.IGNORECASE)
_LIVE_IN_PATTERN: Final = re.compile(
    r"\b(?:live|living|reside|residing|located)\s+in\b",
    re.IGNORECASE,
)
_TEMPORAL_REIFICATION_PATTERN: Final = re.compile(
    r"(?:"
    r"\b(?:at what date|on what date|what date did|when (?:was|did))\b.*\b(?:vaccination|vaccinated|covid-?19 test|test conducted)\b"
    r"|"
    r"\b(?:vaccination|covid-?19 test)\b.*\b(?:on what date|when (?:was|did))\b"
    r")",
    re.IGNORECASE,
)
_CHAINING_PATTERN: Final = re.compile(
    r"(?:"
    r"\bwhose\s+household\b"
    r"|"
    r"\bhousehold\s+membership\s+is\s+linked\b"
    r"|"
    r"\bliving\s+at\b.+\bwhose\b"
    r"|"
    r"\blinked\s+to\s+address\b"
    r"|"
    r"\bthrough\s+their\s+household\b"
    r"|"
    r"\bobtained\s+through\s+their\s+household\b"
    r")",
    re.IGNORECASE,
)
_GLOBAL_COMPARISON_PATTERN: Final = re.compile(
    r"^\s*which\s+(?:time\s+instant|measure)\b.*\b(?:most\s+recent|highest|lowest|maximum|minimum|largest|smallest)\b",
    re.IGNORECASE,
)
_TRAVERSAL_COMPARISON_PATTERN: Final = re.compile(
    r"\b(?:starting\s+from|from\s+the\s+person|accessible\s+from|linked\s+by)\b",
    re.IGNORECASE,
)
_CLASSIFIED_COUNT_PATTERN: Final = re.compile(
    r"\bclassified\s+as\b|\bboth\s+.+\s+and\s+",
    re.IGNORECASE,
)
_DIRECT_AGGREGATION_PATTERN: Final = re.compile(
    r"\bhow\s+many\s+(?:households|super\s*spreaders|vaccinations)\b",
    re.IGNORECASE,
)


def detect_question_type(question: str) -> tuple[QuestionType, RoutingReason]:
    """
    Classify a natural-language question for pipeline routing (router v4, 2026-12-02).

    Returns one of:
      single_hop, single_hop_count, multi_hop, multi_hop_count
    and a short routing reason string for logging/diagnostics.

    v2 decides the two dimensions independently (see eval/outputs/checks/routing_root_causes.md, section 5):
      * aggregation: COUNT operator (_COUNT_PATTERN); it no longer short-circuits the hop decision;
      * hop structure: routing.structural_hop_estimator.estimate_hops (schema depth of the elements the question
        refers to; class/value constraints add no arc; lemma-based cues), plus the explicit chaining and temporal
        reification phrases of v1, which describe schema paths of 2+ arcs.
    The v1 router is kept in question_type_detector_v1.py.
    """
    from routing.structural_hop_estimator_v4 import estimate_hops

    text = (question or "").strip()
    if not text:
        return "single_hop", "empty_question_default"
    is_count = bool(_COUNT_PATTERN.search(text))
    suffix = "_count" if is_count else ""

    if not is_count:
        if _GLOBAL_COMPARISON_PATTERN.search(text) and not _TRAVERSAL_COMPARISON_PATTERN.search(text):
            return "single_hop", "global_comparison_superlative"
        if _TRAVERSAL_COMPARISON_PATTERN.search(text) and re.search(
            r"(?:most\s+recent|highest|lowest|latest|maximum|minimum)", text.lower()
        ):
            return "multi_hop", "anchored_comparison_superlative"

    if _TEMPORAL_REIFICATION_PATTERN.search(text):
        return "multi_hop" + suffix, "temporal_reification"
    if _CHAINING_PATTERN.search(text):
        return "multi_hop" + suffix, "linguistic_chaining"

    est = estimate_hops(text)
    cues = ",".join(f"{c}:{d}" for c, _p, d in est.matched) or "none"
    reason = f"structural_arcs={est.arcs}[{cues}]" + (f"[{','.join(est.notes)}]" if est.notes else "")
    qtype = ("multi_hop" if est.is_multi_hop else "single_hop") + suffix
    # City fixes C3 + C8 (KGQA_CITY_FIXES=1): a place of the KG named in the question ("in / from / of <City>")
    # is a 3-arc chain (person -> household -> address -> place): multi-hop. Unchanged when the flag is off.
    import city_fixes

    qtype, upgraded = city_fixes.route_with_city(text, qtype)
    if upgraded:
        reason += "[city_fix_c3_place_mention]"
    return qtype, reason
