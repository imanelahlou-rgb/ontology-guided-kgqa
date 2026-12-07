"""Generation fixes v1 (2026-12-03): shared helpers for SPARQL generation and checking.

All fixes are behind one flag so the previous behaviour stays available and reproducible:
    environment variable KGQA_GENERATION_FIXES = "1"  -> fixes enabled
    unset or any other value                         -> previous behaviour (default)

Fixes (see System/eval/DIAGNOSIS_generation_2026-12-03.md):
  1. linked literal constants (cities and other literals) are given to the class-anchor prompt, with the city filter
     (pipeline_class_anchor.py, multi_hop/pipeline.py, multi_hop/pipeline_count.py);
  2. IRI grounding check: every IRI in a generated query must occur in the graph (check_and_correct below);
  3. empty-result policy: an empty result or a COUNT of 0 triggers one correction round with feedback; if the
     corrected query is still empty (or not grounded), the empty answer is kept; no general-knowledge fallback is used
     for empty results (check_and_correct below);
  4. yes/no questions: an ASK query is requested (is_boolean_question, BOOLEAN_PROMPT_BLOCK);
  5. counted variable for counts of dates or values (pipeline_class_anchor.py, uses counts_literal_values below).
Dev tuning 2026-12-03 (on data/dev_set_generation_v1.json only; same flag):
  3b. a counted variable that does not occur in the WHERE clause (count always 0) is reported to the correction round;
  4b. the ASK instruction also reaches the single-hop COUNT prompt, where it overrides the COUNT template;
  5b. COUNTED OBJECT rule in the single-hop COUNT prompt: a count of the things that the anchor or the class members
      have (tests, contacts, states, ...) counts the objects of the property, not the members.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any

import rdflib
from rdflib.term import URIRef

log = logging.getLogger(__name__)

FLAG_ENV = "KGQA_GENERATION_FIXES"

# Vocabularies whose terms need not occur as triples in the data graph.
_STANDARD_NAMESPACES = (
    "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "http://www.w3.org/2000/01/rdf-schema#",
    "http://www.w3.org/2001/XMLSchema#",
    "http://www.w3.org/2002/07/owl#",
)

# Yes/no question: auxiliary verb first; an alternative question ("... X or Y?") is not a yes/no question.
_BOOLEAN_START = re.compile(
    r"^\s*(?:does|do|did|is|are|was|were|has|have|had|can|could|will|would|should)\b", re.IGNORECASE
)
_ALTERNATIVE = re.compile(r"\bor\b", re.IGNORECASE)

BOOLEAN_PROMPT_BLOCK = (
    "YES/NO QUESTION — the question asks whether a statement is true.\n"
    "Generate a SPARQL ASK query (ASK { ... }) that is true exactly when the statement holds,\n"
    "instead of a SELECT query; the SELECT shape rules above do not apply to this question.\n"
    "Keep the PREFIX declarations and use only URIs from the context."
)

# Counting dates / days / values: the counted noun of the question.
_COUNTS_DATES = re.compile(
    r"\b(?:how many|number of|count(?:\s+of|\s+the)?|total(?:\s+number)?\s+of)\s+(?:[\w-]+\s+){0,3}?(?:dates?|days?)\b",
    re.IGNORECASE,
)
_COUNTS_VALUES = re.compile(
    r"\b(?:how many|number of|count(?:\s+of|\s+the)?)\s+(?:[\w-]+\s+){0,3}?(?:values?|ages?|amounts?)\b",
    re.IGNORECASE,
)


def generation_fixes_enabled() -> bool:
    return os.environ.get(FLAG_ENV, "").strip() == "1"


# ── fix 4: yes/no questions ───────────────────────────────────────────────────────
def is_boolean_question(question: str) -> bool:
    q = str(question or "").strip()
    if bool(_BOOLEAN_START.match(q)) and not _ALTERNATIVE.search(q):
        return True
    import v8_improvements as _v8  # v8 improvement 7 (flag KGQA_V8_IMPROVEMENTS): "... whether X is Y" is yes/no

    return _v8.enabled() and _v8.whether_yes_no(q)


def append_boolean_prompt_parts(prompt_parts: list[str], question: str, count_prompt: bool = False) -> None:
    """Append the ASK instruction when the fixes are enabled and the question is a yes/no question.
    count_prompt=True (single-hop COUNT prompt, fix 4b): the ASK query replaces the COUNT template."""
    if generation_fixes_enabled() and is_boolean_question(question):
        prompt_parts.extend(["", BOOLEAN_PROMPT_BLOCK])
        if count_prompt:
            prompt_parts.append("For this yes/no question the ASK query replaces the COUNT template and the COUNT rules.")


# ── fix 5b: counted object in the single-hop COUNT prompt ────────────────────────
COUNTED_OBJECT_BLOCK = (
    "COUNTED OBJECT RULE — decide what the question counts.\n"
    "If the question counts things that the anchor or the members of the anchor class have or did (tests, contacts,\n"
    "contact events, states, symptoms, households, vaccinations, ...), the counted variable ?x must be the OBJECT of\n"
    "that property: put the anchor (or `?p rdf:type <CLASS_URI> .`) as the subject and write `?p <PROPERTY_URI> ?x .`\n"
    "Count the members of the class themselves only when the question asks how many persons / members there are."
)


def append_counted_object_prompt_parts(prompt_parts: list[str], question: str) -> None:
    """Fix 5b: append the COUNTED OBJECT rule (fixes enabled, not a yes/no question)."""
    if generation_fixes_enabled() and not is_boolean_question(question):
        prompt_parts.extend(["", COUNTED_OBJECT_BLOCK])


# ── fix 3b: counted variable absent from the WHERE clause ────────────────────────
_COUNT_VAR = re.compile(r"COUNT\s*\(\s*(?:DISTINCT\s+)?(\?\w+)\s*\)", re.IGNORECASE)


def unbound_count_variables(query: str) -> list[str]:
    """Counted variables that do not occur in the WHERE clause (their count is always 0)."""
    m = re.search(r"\bWHERE\s*\{", query or "", re.IGNORECASE)
    if not m:
        return []
    body = query[m.end():]
    return [v for v in _COUNT_VAR.findall(query[: m.start()]) if not re.search(re.escape(v) + r"\b", body)]


# ── fix 5: counted variable ───────────────────────────────────────────────────────
def counts_literal_values(question: str, count_sq: str | None = None) -> str | None:
    """'date' or 'value' when the question counts dates/days or values, else None."""
    text = f"{question or ''} {count_sq or ''}"
    if _COUNTS_DATES.search(text):
        return "date"
    if _COUNTS_VALUES.search(text):
        return "value"
    return None


def is_value_wrapper(prop: str) -> str | None:
    """'date' for a date wrapper property, 'value' for a value wrapper property, else None."""
    p = str(prop or "")
    if p.endswith("inXSDDate") or p.endswith("inXSDDateTime"):
        return "date"
    if p.endswith("hasNumericalValue") or p.endswith("hasValue"):
        return "value"
    return None


# ── fixes 2 and 3: grounding and empty results ────────────────────────────────────
def _query_iris(query: str, known_prefixes: dict[str, str] | None) -> set[str] | None:
    """IRIs used in a query (None when the query cannot be parsed)."""
    from rdflib.plugins.sparql import prepareQuery
    from rdflib.plugins.sparql.algebra import traverse

    from sparql_postprocess import postprocess_sparql

    try:
        cleaned = postprocess_sparql(query, fallback_prefixes=known_prefixes)
        prepared = prepareQuery(cleaned)
    except Exception:  # noqa: BLE001 — unparsable query: no grounding verdict
        return None
    found: set[str] = set()

    def visit(node: Any) -> None:
        if isinstance(node, URIRef):
            found.add(str(node))

    traverse(prepared.algebra, visitPre=visit)
    return found


def unknown_iris(query: str, graph: rdflib.Graph, known_prefixes: dict[str, str] | None = None) -> list[str]:
    """IRIs of the query that occur nowhere in the graph (standard vocabularies excepted)."""
    iris = _query_iris(query, known_prefixes)
    if not iris:
        return []
    missing = []
    for iri in sorted(iris):
        if iri.startswith(_STANDARD_NAMESPACES):
            continue
        u = URIRef(iri)
        if (u, None, None) in graph or (None, u, None) in graph or (None, None, u) in graph:
            continue
        missing.append(iri)
    return missing


def is_empty_result(results: Any) -> bool:
    """True for a SELECT with no binding, or a single COUNT/aggregate value equal to 0. ASK results are never empty."""
    if results is None:
        return True
    if getattr(results, "type", None) == "ASK":
        return False
    rows = list(results)
    if not rows:
        return True
    values = [v for row in rows for v in row if v is not None]
    if not values:
        return True
    if len(rows) == 1 and len(values) == 1:
        try:
            return float(str(values[0])) == 0.0
        except ValueError:
            return False
    return False


def correct_sparql_feedback(prompt_package: dict[str, Any], previous_sparql: str, feedback: str) -> str:
    """One correction call: the original generation prompt plus the previous query and the feedback."""
    from sparql_generator import _default_chat_model, _get_openai_client, _strip_markdown_code_blocks

    user = (
        str(prompt_package.get("user", ""))
        + "\n\nPREVIOUS ATTEMPT (to be corrected):\n"
        + str(previous_sparql)
        + "\n\nPROBLEM WITH THE PREVIOUS ATTEMPT:\n"
        + feedback
        + "\n\nCheck the direction of every triple pattern, the path through intermediate nodes, the counted or"
        " projected variable, and that every URI is copied exactly from the context. Return ONLY the corrected"
        " SPARQL query."
    )
    import v8_improvements as _v8

    client = _get_openai_client()
    model = _v8.sparql_model(_default_chat_model())  # KGQA_SPARQL_MODEL (unset: unchanged)
    response = client.chat.completions.create(
        model=model,
        **_v8.sampling_kwargs(model, 0.0),
        messages=[{"role": "system", "content": str(prompt_package.get("system", ""))}, {"role": "user", "content": user}],
    )
    content = response.choices[0].message.content if response.choices else ""
    return _strip_markdown_code_blocks(content or "")


def check_and_correct(
    sparql: str,
    results: Any,
    prompt_package: dict[str, Any],
    graph: rdflib.Graph,
    known_prefixes: dict[str, str] | None = None,
) -> tuple[str, Any, bool, dict[str, Any]]:
    """Entry point. Flag KGQA_V10_FIXES off: exactly _check_and_correct_base. On (with the generation fixes):
    v10 fix C3 (grounded repairs of an empty count, given to the correction round, and kept as a last resort when the
    correction rounds return nothing) and v10 fix C4 (counted variable aligned with the counted noun)."""
    import v10_fixes as _v10

    if not (generation_fixes_enabled() and _v10.enabled()):
        return _check_and_correct_base(sparql, results, prompt_package, graph, known_prefixes)
    from sparql_generator import execute_sparql

    import v8_improvements as _v8

    candidates: list[dict[str, Any]] = []
    results = _materialize(results)  # iterated more than once below
    if is_empty_result(results):
        try:
            candidates = _v10.repair_candidates(sparql, graph, known_prefixes)
        except Exception as exc:  # noqa: BLE001 — no repair: unchanged behaviour
            log.warning("v10 repair candidates failed: %s", exc)
    out_sparql, out_res, corrected, info = _check_and_correct_base(
        sparql, results, prompt_package, graph, known_prefixes, extra_feedback=_v10.repair_feedback(candidates))
    info["v10_repair_candidates"] = [{k: c[k] for k in ("rank", "kind", "value")} for c in candidates[:5]]
    if candidates and is_empty_result(_materialize(out_res)):
        ok, res, _err = execute_sparql(candidates[0]["query"], graph, known_prefixes=known_prefixes)
        if ok and not is_empty_result(_materialize(res)):
            out_sparql, out_res, corrected = candidates[0]["query"], _materialize(res), True
            info["v10_repair_kept"] = candidates[0]["kind"]
    if not is_empty_result(_materialize(out_res)):
        try:
            new, ainfo = _v10.align_count_variable(_v8.current_question(), out_sparql, graph, known_prefixes)
        except Exception as exc:  # noqa: BLE001
            new, ainfo = None, {"v10_skip": f"alignment failed: {exc}"}
        info.update(ainfo)
        if new:
            ok, res, _err = execute_sparql(new, graph, known_prefixes=known_prefixes)
            if ok and not is_empty_result(_materialize(res)):
                out_sparql, out_res, corrected = new, _materialize(res), True
                info["v10_count_variable_realigned"] = True
        # v10 fix C5 (step 8): projected variables aligned with the requested nouns (plain SELECT lists only)
        try:
            new, pinfo = _v10.align_projection(_v8.current_question(), out_sparql, graph, known_prefixes)
        except Exception as exc:  # noqa: BLE001
            new, pinfo = None, {"v10_projection_skip": f"projection alignment failed: {str(exc)[:100]}"}
        info.update(pinfo)
        if new:
            ok, res, _err = execute_sparql(new, graph, known_prefixes=known_prefixes)
            if ok and not is_empty_result(_materialize(res)):
                out_sparql, out_res, corrected = new, _materialize(res), True
                info["v10_projection_realigned"] = True
    return out_sparql, out_res, corrected, info


def _check_and_correct_base(
    sparql: str,
    results: Any,
    prompt_package: dict[str, Any],
    graph: rdflib.Graph,
    known_prefixes: dict[str, str] | None = None,
    extra_feedback: str = "",
) -> tuple[str, Any, bool, dict[str, Any]]:
    """Fixes 2 and 3 for a query that executed: returns (sparql, results, corrected, info).

    One correction round when the query uses IRIs absent from the graph or its result is empty / a COUNT of 0.
    The corrected query is kept only if it executes, is grounded and is not empty; otherwise the original query and
    its (possibly empty) result are kept. No general-knowledge fallback is called here.
    """
    from sparql_generator import execute_sparql

    import v8_improvements as _v8
    import v9_fixes as _v9

    info: dict[str, Any] = {"unknown_iris": [], "empty": False, "correction_attempted": False, "correction_kept": False}
    if not generation_fixes_enabled():
        return sparql, results, False, info
    v8_on = _v8.enabled()
    missing = unknown_iris(sparql, graph, known_prefixes)
    empty = is_empty_result(results)
    unbound = unbound_count_variables(sparql)
    info.update(unknown_iris=missing, empty=empty, unbound_count_variables=unbound)
    # v8 improvements 1 and 11 (flag KGQA_V8_IMPROVEMENTS): vocabulary check and expected answer type
    vocab = _v8.vocabulary_problems(sparql, graph, known_prefixes) if v8_on else []
    if v8_on:
        results = _materialize(results)
    type_problem = _v8.answer_type_problem(_v8.current_question(), results) if v8_on and not empty else None
    info.update(v8_vocabulary_problems=vocab, v8_answer_type_problem=type_problem)
    if not missing and not empty and not vocab and not type_problem:
        return _v8_shaped(sparql, results, False, info, graph, known_prefixes)
    problems = []
    if missing:
        problems.append("These URIs do not exist in the knowledge graph: " + ", ".join(missing[:10]) + ".")
    if vocab:
        problems.append(_v8.vocabulary_feedback(vocab))
    if unbound:
        problems.append("The counted variable " + ", ".join(unbound) + " does not occur in the WHERE clause, so the "
                        "count is always 0; count the variable that stands for what the question asks to count.")
    if empty:
        problems.append("The query executed but returned no result (or a count of 0).")
        if _v9.enabled():  # v9 fix A: ontology-guided path diagnosis instead of the bare "no result" message
            _fb = _v9.empty_result_feedback(sparql, str(prompt_package.get("user", "")), graph, known_prefixes)
            if _fb:
                problems.append(_fb)
        if extra_feedback:  # v10 fix C3: grounded repairs (empty only when the v10 flag is off)
            problems.append(extra_feedback)
    if type_problem:
        problems.append(type_problem)
    info["correction_attempted"] = True
    try:
        corrected = correct_sparql_feedback(prompt_package, sparql, " ".join(problems))
    except Exception as exc:  # noqa: BLE001 — API failure: keep the original result
        log.warning("correction after empty/ungrounded result failed: %s", exc)
        return _v8_shaped(sparql, results, False, info, graph, known_prefixes)
    ok, res2, _err = execute_sparql(corrected, graph, known_prefixes=known_prefixes)
    if _v9.enabled() and empty and (not ok or is_empty_result(res2)):
        # v9 fix A: one more round when the first corrected query is still empty (or fails), with a new diagnosis
        _base = corrected if ok else sparql
        _fb2 = ("The corrected query still returned no result (or a count of 0)." if ok else
                f"The corrected query failed to execute: {str(_err)[:300]}")
        _diag2 = _v9.empty_result_feedback(_base, str(prompt_package.get("user", "")), graph, known_prefixes)
        info["v9_second_round"] = True
        try:
            corrected2 = correct_sparql_feedback(prompt_package, _base, " ".join([_fb2, _diag2]).strip())
            ok2, res3, _err2 = execute_sparql(corrected2, graph, known_prefixes=known_prefixes)
            if ok2 and not is_empty_result(res3):
                corrected, ok, res2 = corrected2, ok2, res3
        except Exception as exc:  # noqa: BLE001 — API failure: keep the first round
            log.warning("v9 second correction round failed: %s", exc)
    if not v8_on:
        if ok and not is_empty_result(res2) and not unknown_iris(corrected, graph, known_prefixes):
            info["correction_kept"] = True
            return corrected, res2, True, info
        return sparql, results, False, info
    # v8: the corrected query is kept when it executes, is not empty, is grounded, and has fewer problems
    if ok and not is_empty_result(res2) and not unknown_iris(corrected, graph, known_prefixes):
        res2 = _materialize(res2)
        n_before = bool(missing) + bool(vocab) + bool(empty) + bool(type_problem)
        n_after = bool(_v8.vocabulary_problems(corrected, graph, known_prefixes)) + bool(
            _v8.answer_type_problem(_v8.current_question(), res2))
        if n_after < n_before:
            info["correction_kept"] = True
            return _v8_shaped(corrected, res2, True, info, graph, known_prefixes)
    return _v8_shaped(sparql, results, False, info, graph, known_prefixes)


class _Materialized(list):
    """A SELECT result kept as a list of rows (it can be iterated several times); `type` and `vars` are kept."""

    def __init__(self, results: Any) -> None:
        super().__init__(list(results))
        self.type = getattr(results, "type", "SELECT")
        self.vars = getattr(results, "vars", None)


def _materialize(results: Any) -> Any:
    if results is None or getattr(results, "type", None) == "ASK" or isinstance(results, _Materialized):
        return results
    return _Materialized(results)


def _v8_shaped(sparql: str, results: Any, corrected: bool, info: dict[str, Any], graph: rdflib.Graph,
               known_prefixes: dict[str, str] | None) -> tuple[str, Any, bool, dict[str, Any]]:
    """v8 improvement 3 (answer shaping): the value rather than its label. No-op when the flag is off."""
    import v8_improvements as _v8

    shaped_sparql, shaped_results, changed = _v8.shape_results(sparql, results, graph, known_prefixes)
    if changed:
        info["v8_answer_shaped"] = True
        return shaped_sparql, _materialize(shaped_results), True, info
    return sparql, results, corrected, info
