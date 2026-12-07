"""Improvements for test v8 (2026-12-03). Tuned on data/dev_set_improvements_v1.json only.

All improvements are behind one flag, so the frozen system (_frozen_2026-12-03_city_fixes) and the behaviour used for
test v7 stay unchanged and reproducible:
    KGQA_V8_IMPROVEMENTS = "1"     -> improvements enabled (requires KGQA_GENERATION_FIXES = "1": they extend its
                                      correction round)
    KGQA_V8_SELF_CONSISTENCY = "1" -> optional sub-flag: self-consistency (improvement 8), only with the main flag
    KGQA_SPARQL_MODEL = "<model>"  -> model of the SPARQL generation / correction calls only (any other call keeps
                                      OPENAI_CHAT_MODEL, default gpt-4o); unset -> unchanged

Improvements:
  1. vocabulary check: every predicate of a triple pattern must be used as a predicate in the graph and every class
     after rdf:type must be a class of the graph; otherwise one correction round lists the nearest valid terms;
  2. schema subgraph prompt: the predicates actually used by the instances of the linked entity's type (outgoing and
     incoming) are given to the generation prompt;
  3. answer shaping: a projected rdfs:label variable is replaced by (or dropped in favour of) the entity it labels,
     so that the value is returned rather than its label;
  5. entity-linking fallback: when no anchor is selected, an exact (normalised) rdfs:label match in the question, with
     a type filter from the question noun (person / household / contact), gives the anchor if it is unique;
  (6/9, dynamic few-shot, was DROPPED on 2026-12-03 by design decision: the system must not rely on few-shot
     examples; no example bank is built or read)
  7. "whether" cue: "... whether X is Y" is read as a yes/no question (ASK);
  11. expected answer type: number (how many / number of / count / tally), boolean (yes/no), date (date / day / when);
     a result of another type triggers the correction round;
  8. self-consistency (sub-flag): 3 generations (the first deterministic), executed; the answer shared by most
     executable non-empty candidates wins (ties: the earliest candidate).
No API call is made by this module except through the generation calls it wraps.
"""

from __future__ import annotations

import difflib
import logging
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any

import rdflib
from rdflib.namespace import OWL, RDF, RDFS
from rdflib.term import Literal, URIRef

log = logging.getLogger(__name__)

FLAG_ENV = "KGQA_V8_IMPROVEMENTS"
SC_FLAG_ENV = "KGQA_V8_SELF_CONSISTENCY"
MODEL_ENV = "KGQA_SPARQL_MODEL"
SC_SAMPLES = 3
SC_TEMPERATURE = 0.7

_STANDARD = ("http://www.w3.org/1999/02/22-rdf-syntax-ns#", "http://www.w3.org/2000/01/rdf-schema#",
             "http://www.w3.org/2001/XMLSchema#", "http://www.w3.org/2002/07/owl#")
_GRAPH: rdflib.Graph | None = None
_CURRENT_QUESTION: str = ""


def enabled() -> bool:
    return os.environ.get(FLAG_ENV, "").strip() == "1"


def self_consistency_enabled() -> bool:
    return enabled() and os.environ.get(SC_FLAG_ENV, "").strip() == "1"


# ── configurable SPARQL model ───────────────────────────────────────────────────────
def sparql_model(default: str) -> str:
    return (os.environ.get(MODEL_ENV) or "").strip() or default


def is_reasoning_model(model: str) -> bool:
    """Models that reject a non-default temperature (OpenAI reasoning models)."""
    m = (model or "").lower()
    return bool(re.match(r"^(o\d|gpt-5|gpt-6)", m))


def sampling_kwargs(model: str, temperature: float) -> dict[str, Any]:
    return {} if is_reasoning_model(model) else {"temperature": temperature}


# ── shared state: graph and current question ───────────────────────────────────────
def register_graph(graph: rdflib.Graph | None) -> None:
    global _GRAPH
    if graph is not None and len(graph) > 0:
        _GRAPH = graph


def get_graph() -> rdflib.Graph | None:
    global _GRAPH
    if _GRAPH is None:
        try:
            from kg_config import load_kg_graph

            _GRAPH = load_kg_graph()[0]
        except Exception as exc:  # noqa: BLE001
            log.warning("v8: no graph available: %s", exc)
    return _GRAPH


def set_current_question(question: str) -> None:
    global _CURRENT_QUESTION
    _CURRENT_QUESTION = str(question or "")


def current_question() -> str:
    return _CURRENT_QUESTION


# ── improvement 7: "whether" as a yes/no cue ───────────────────────────────────────
_WHETHER = re.compile(r"\bwhether\b", re.IGNORECASE)
_WHETHER_ALTERNATIVE = re.compile(r"\bwhether\b.*\bor\b", re.IGNORECASE)


def whether_yes_no(question: str) -> bool:
    q = str(question or "")
    return bool(_WHETHER.search(q)) and not _WHETHER_ALTERNATIVE.search(q)


# ── improvement 11: expected answer type ───────────────────────────────────────────
_NUMBER_CUE = re.compile(r"\b(?:how many|number of|count|tally|total of|how large)\b", re.IGNORECASE)
_DATE_CUE = re.compile(r"\b(?:when|dates?|days?)\b", re.IGNORECASE)
_DATE_TYPES = {str(rdflib.XSD.date), str(rdflib.XSD.dateTime)}


def expected_answer_type(question: str) -> str | None:
    from sparql_guard import is_boolean_question

    q = str(question or "")
    if is_boolean_question(q):
        return "boolean"
    if _NUMBER_CUE.search(q):
        return "number"
    if _DATE_CUE.search(q):
        return "date"
    return None


def _is_date(v: Any) -> bool:
    if isinstance(v, Literal):
        if v.datatype is not None and str(v.datatype) in _DATE_TYPES:
            return True
        return bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}(T.*)?", str(v)))
    return False


def result_answer_type(results: Any) -> str | None:
    if results is None:
        return None
    if getattr(results, "type", None) == "ASK":
        return "boolean"
    rows = [r for r in list(results)]
    values = [v for row in rows for v in row if v is not None]
    if not values:
        return None
    if len(rows) == 1 and len(values) == 1 and isinstance(values[0], Literal):
        try:
            float(str(values[0]))
            if not _is_date(values[0]):
                return "number"
        except ValueError:
            pass
    if any(_is_date(v) for v in values):
        return "date"
    return "entity"


def answer_type_problem(question: str, results: Any) -> str | None:
    exp, got = expected_answer_type(question), result_answer_type(results)
    if exp is None or got is None or exp == got:
        return None
    if exp == "date" and got == "number":  # a count of dates is a number: the number cue is checked first
        return None
    wanted = {"boolean": "a yes/no answer (an ASK query)", "number": "a single number (a COUNT query)",
              "date": "dates (follow the time node to its xsd:date value)"}[exp]
    return f"The question expects {wanted}, but the query returned {got} values."


# ── improvement 1: vocabulary check ────────────────────────────────────────────────
_VOCAB_CACHE: dict[int, tuple[set[str], set[str]]] = {}


def vocabulary(graph: rdflib.Graph) -> tuple[set[str], set[str]]:
    key = id(graph)
    if key not in _VOCAB_CACHE:
        preds = {str(p) for p in graph.predicates(unique=True)}
        classes = {str(o) for o in graph.objects(None, RDF.type) if isinstance(o, URIRef)}
        classes |= {str(s) for s in graph.subjects(RDF.type, OWL.Class) if isinstance(s, URIRef)}
        classes |= {str(s) for s in graph.subjects(RDF.type, RDFS.Class) if isinstance(s, URIRef)}
        _VOCAB_CACHE[key] = (preds, classes)
    return _VOCAB_CACHE[key]


def _local(iri: str) -> str:
    return re.split(r"[#/]", iri.rstrip("/#"))[-1]


def nearest_terms(iri: str, candidates: set[str], n: int = 3) -> list[str]:
    by_local: dict[str, list[str]] = {}
    for c in candidates:
        if not c.startswith(_STANDARD):
            by_local.setdefault(_local(c).lower(), []).append(c)
    hits = difflib.get_close_matches(_local(iri).lower(), list(by_local), n=n, cutoff=0.5)
    return [c for h in hits for c in sorted(by_local[h])][:n]


def _bgp_triples(query: str, known_prefixes: dict[str, str] | None) -> list[tuple[Any, Any, Any]] | None:
    from rdflib.plugins.sparql import prepareQuery
    from rdflib.plugins.sparql.algebra import traverse

    from sparql_postprocess import postprocess_sparql

    try:
        prepared = prepareQuery(postprocess_sparql(query, fallback_prefixes=known_prefixes))
    except Exception:  # noqa: BLE001
        return None
    triples: list[tuple[Any, Any, Any]] = []

    def visit(node: Any) -> None:
        if getattr(node, "name", None) == "BGP":
            triples.extend(node.triples)

    traverse(prepared.algebra, visitPre=visit)
    return triples


def vocabulary_problems(query: str, graph: rdflib.Graph, known_prefixes: dict[str, str] | None = None) -> list[dict]:
    """[{'iri', 'role': 'predicate'|'class', 'nearest': [...]}] for terms not valid in that role."""
    triples = _bgp_triples(query, known_prefixes)
    if not triples:
        return []
    preds, classes = vocabulary(graph)
    out, seen = [], set()
    for s, p, o in triples:
        if isinstance(p, URIRef) and not str(p).startswith(_STANDARD) and str(p) not in preds:
            if ("predicate", str(p)) not in seen:
                seen.add(("predicate", str(p)))
                out.append({"iri": str(p), "role": "predicate", "nearest": nearest_terms(str(p), preds)})
        if p == RDF.type and isinstance(o, URIRef) and not str(o).startswith(_STANDARD) and str(o) not in classes:
            if ("class", str(o)) not in seen:
                seen.add(("class", str(o)))
                out.append({"iri": str(o), "role": "class", "nearest": nearest_terms(str(o), classes)})
    return out


def vocabulary_feedback(problems: list[dict]) -> str:
    parts = []
    for pr in problems:
        near = ", ".join(f"<{x}>" for x in pr["nearest"]) or "none found"
        plural = {"class": "classes", "predicate": "predicates"}[pr["role"]]
        parts.append(f"<{pr['iri']}> is not a valid {pr['role']} of the knowledge graph (nearest valid {plural}: "
                     f"{near}).")
    return " ".join(parts)


# ── improvement 2: schema subgraph of the linked entity's type ─────────────────────
_SCHEMA_CACHE: dict[tuple[int, str], tuple[list[str], list[str]]] = {}
_IRI_IN_TEXT = re.compile(r"<?(https?://[^\s<>\"'|,;)]+)>?")


def _type_predicates(graph: rdflib.Graph, cls: URIRef, sample: int = 200) -> tuple[list[str], list[str]]:
    key = (id(graph), str(cls))
    if key not in _SCHEMA_CACHE:
        out_c, in_c = Counter(), Counter()
        for i, inst in enumerate(graph.subjects(RDF.type, cls)):
            if i >= sample:
                break
            out_c.update({str(p) for p in graph.predicates(inst, None)})
            in_c.update({str(p) for p in graph.predicates(None, inst)})
        drop = {str(RDF.type), str(RDFS.label), str(OWL.sameAs)}
        _SCHEMA_CACHE[key] = ([p for p, _ in out_c.most_common() if p not in drop][:25],
                              [p for p, _ in in_c.most_common() if p not in drop][:15])
    return _SCHEMA_CACHE[key]


def linked_entities_in_prompt(text: str, graph: rdflib.Graph) -> list[URIRef]:
    preds, classes = vocabulary(graph)
    found = []
    for m in _IRI_IN_TEXT.finditer(text or ""):
        iri = m.group(1).rstrip(".")
        if iri.startswith(_STANDARD) or iri in preds or URIRef(iri) in found:
            continue
        u = URIRef(iri)
        if iri in classes or (u, RDF.type, None) in graph:
            found.append(u)
    return found[:4]


def schema_subgraph_block(user_prompt: str, graph: rdflib.Graph) -> str:
    _, classes = vocabulary(graph)
    lines = []
    for ent in linked_entities_in_prompt(user_prompt, graph):
        types = [ent] if str(ent) in classes else [t for t in graph.objects(ent, RDF.type)
                                                    if isinstance(t, URIRef) and not str(t).startswith(_STANDARD)]
        for t in types[:3]:
            out_p, in_p = _type_predicates(graph, t)
            if not out_p and not in_p:
                continue
            lines.append(f"- members of <{t}>: outgoing predicates " + ", ".join(f"<{p}>" for p in out_p)
                         + ("; incoming predicates " + ", ".join(f"<{p}>" for p in in_p) if in_p else ""))
    if not lines:
        return ""
    return ("SCHEMA OF THE LINKED ENTITIES — predicates actually used in the knowledge graph by the members of the "
            "types of the linked entities (use these predicates; do not invent others):\n" + "\n".join(dict.fromkeys(lines)))


def augment_user_prompt(user_prompt: str) -> str:
    """Improvement 2 appended to a generation prompt (flag on)."""
    if not enabled():
        return user_prompt
    extra = []
    g = get_graph()
    if g is not None:
        block = schema_subgraph_block(user_prompt, g)
        if block:
            extra.append(block)
    return user_prompt + ("\n\n" + "\n\n".join(extra) if extra else "")


# ── improvement 3: answer shaping ──────────────────────────────────────────────────
_SELECT = re.compile(r"(SELECT\s+(?:DISTINCT\s+|REDUCED\s+)?)((?:\?\w+\s*)+)(WHERE\b|\{)", re.IGNORECASE)


def shape_query(sparql: str) -> str | None:
    """Projected label variables -> the labelled entity (value rather than label). None when nothing changes."""
    m = _SELECT.search(sparql or "")
    if not m:
        return None
    proj = re.findall(r"\?\w+", m.group(2))
    label_of = {lab: ent for ent, lab in
                re.findall(r"(\?\w+)\s+(?:rdfs:label|<http://www\.w3\.org/2000/01/rdf-schema#label>)\s+(\?\w+)", sparql)}
    new = []
    for v in proj:
        ent = label_of.get(v)
        if ent is None:
            new.append(v)
        elif ent not in proj and ent not in new:
            new.append(ent)
    if new == proj or not new:
        return None
    return sparql[: m.start(2)] + " ".join(new) + " " + sparql[m.end(2):]


def shape_results(sparql: str, results: Any, graph: rdflib.Graph,
                  known_prefixes: dict[str, str] | None = None) -> tuple[str, Any, bool]:
    if not enabled() or getattr(results, "type", None) == "ASK":
        return sparql, results, False
    shaped = shape_query(sparql)
    if not shaped:
        return sparql, results, False
    from sparql_generator import execute_sparql
    from sparql_guard import is_empty_result

    ok, res2, _ = execute_sparql(shaped, graph, known_prefixes=known_prefixes)
    if ok and not is_empty_result(res2):
        return shaped, res2, True
    return sparql, results, False


# ── improvement 5: exact label lookup with a type filter ───────────────────────────
_LABEL_INDEX: dict[int, dict[str, list[tuple[str, set[str]]]]] = {}
_TYPE_CUES = (("contact", "contact"), ("household", "household"), ("family", "household"))


def _norm(s: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", str(s).lower()).split())


def label_index(graph: rdflib.Graph) -> dict[str, list[tuple[str, set[str]]]]:
    key = id(graph)
    if key not in _LABEL_INDEX:
        idx: dict[str, list[tuple[str, set[str]]]] = {}
        for s, lab in graph.subject_objects(RDFS.label):
            if not isinstance(s, URIRef) or (s, RDF.type, OWL.Class) in graph:
                continue
            types = {_local(str(t)).lower() for t in graph.objects(s, RDF.type)}
            if not types or types <= {"namedindividual"}:
                continue
            idx.setdefault(_norm(lab), []).append((str(s), types))
        _LABEL_INDEX[key] = idx
    return _LABEL_INDEX[key]


def exact_label_anchor(question: str, graph: rdflib.Graph) -> dict[str, Any] | None:
    idx = label_index(graph)
    qn = _norm(question)
    quoted = [_norm(x) for x in re.findall(r"'([^']+)'|\"([^\"]+)\"", question) for x in x if x]
    toks = qn.split()
    spans = quoted + [" ".join(toks[i:j]) for n in range(min(8, len(toks)), 1, -1)
                      for i in range(len(toks) - n + 1) for j in [i + n]]
    want = next((t for cue, t in _TYPE_CUES if re.search(rf"\b{cue}\b", qn)), "person")
    for span in spans:
        hits = idx.get(span) or []
        typed = [(u, t) for u, t in hits if any(want in x for x in t)]
        uris = sorted({u for u, _ in typed})
        if len(uris) == 1:
            return {"uri": uris[0], "label": span, "mention": span, "functional_type": "instance",
                    "anchor_score": 1.0, "reason": f"v8_exact_label_fallback(type={want})", "selected": True}
        if len(uris) > 1:
            return None  # ambiguous exact label: no guess
    return None


# ── improvement 8: self-consistency ────────────────────────────────────────────────
def _result_key(results: Any) -> str | None:
    from sparql_guard import is_empty_result

    if results is None or is_empty_result(results):
        return None
    if getattr(results, "type", None) == "ASK":
        return f"ASK:{bool(results.askAnswer)}"
    return "|".join(sorted(" ".join(str(v) for v in row if v is not None) for row in results))


def vote(candidates: list[tuple[str, Any]]) -> int:
    """Index of the winning candidate: most frequent non-empty executed answer; ties -> earliest; none -> 0."""
    keys = [_result_key(r) if ok else None for ok, r in ((c[1] is not None, c[1]) for c in candidates)]
    counts = Counter(k for k in keys if k is not None)
    if not counts:
        return 0
    best = max(counts.values())
    for i, k in enumerate(keys):
        if k is not None and counts[k] == best:
            return i
    return 0


def self_consistent_generate(sample_fn, n: int = SC_SAMPLES) -> str:
    """sample_fn(i) -> SPARQL text (i = 0 deterministic). Executes each on the registered graph and votes."""
    from sparql_generator import execute_sparql

    g = get_graph()
    queries = [sample_fn(i) for i in range(n)]
    if g is None:
        return queries[0]
    cands = []
    for q in queries:
        ok, res, _ = execute_sparql(q, g)
        cands.append((q, list(res) if ok and getattr(res, "type", None) != "ASK" else (res if ok else None)))
    return queries[vote(cands)]
