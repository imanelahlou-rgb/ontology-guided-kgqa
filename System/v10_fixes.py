"""v10 fixes (2026-12-04), behind the flag KGQA_V10_FIXES=1. Flag off: no behaviour change anywhere.

Target: multi-hop count questions (category D). Diagnosis made on the dev sets (dev_improvements, dev_generation,
dev_city, dev2) and on seen test sets (v7, v8) only; never on the texts of test v9.

Fix C1, named instance before class for counts (anchor selection and class-anchor fast path).
  A count question that names an instance ("How many ... of <full name>") was answered from a class anchor: the count
  rule of the anchor selector forces the class anchor, and the inferred-membership shortcut of the class-anchor fast
  path ("vaccination" -> VaccinatedPerson) wins over the named person. The count then covers the whole class.
  With the flag on, a linked instance whose own label occurs in the question (at least two words) is kept as the
  anchor, and the class fast path is not taken.

Fix C2, identifier names of instances (entity linking).
  Some records are named by an identifier, not by their label (for example a household identified as
  "household family 0047"). The linker reads labels only, so nothing is linked and the count falls back to the class.
  With the flag on, an instance whose IRI local name, split into words, occurs in the question is added to the linked
  entities. Only local names of at least two words with a digit (identifiers) are indexed, so plain words never match.

Fix C3, path repair of an empty count (correction round, sparql_guard.check_and_correct).
  A count returned 0 because one triple pattern of the generated path does not hold at that point of the graph: the
  predicate exists under another namespace, or an intermediate node is missing (a contact record between a person and
  the contacted person, a vaccination between a person and the vaccine product). With the flag on, the first empty
  pattern of the query is located (v9 join), and repaired candidates are built from the graph only:
    (a) the same predicate name in another namespace;
    (b) a bridge: one intermediate node inserted, the failing predicate kept (N -q-> ?b, ?b p o; or ?b -q-> N);
    (c) a substitution by a predicate that the bound nodes actually have and whose name shares a word with the
        failing predicate.
  The candidates that give a non-empty result are executed and their values are given to the correction round. When
  the correction rounds still return nothing, the best candidate (order a, b, c) is kept: an empty count is never
  right on these sets, so a grounded non-empty repair cannot make a correct answer wrong.

Fix C4, counted variable aligned with the counted noun (correction round).
  "How many symptoms / tests / contact records do <class> have" was counted on the persons (?target) instead of the
  objects. With the flag on, the counted noun of the question ("how many X", "number of X") is compared with the
  types of the values of each variable of the query (class names and labels, and the name of the predicate that
  leads to the variable). When the counted variable shares no word with the noun and exactly one other variable does,
  the COUNT is moved to that variable.

No question template, no few-shot example and no test specification is used: only the question text, the query and
the knowledge graph.
"""
from __future__ import annotations

import os
import re
from typing import Any

import rdflib
from rdflib import OWL, RDF, RDFS, Literal, URIRef, Variable

FLAG_ENV = "KGQA_V10_FIXES"
_STANDARD = ("http://www.w3.org/1999/02/22-rdf-syntax-ns#", "http://www.w3.org/2000/01/rdf-schema#",
             "http://www.w3.org/2002/07/owl#", "http://www.w3.org/2001/XMLSchema#")
MAX_NODES = 50
MAX_CANDIDATES = 40


def enabled() -> bool:
    return os.environ.get(FLAG_ENV, "").strip() == "1"


def _local(iri: Any) -> str:
    return re.split(r"[#/]", str(iri).rstrip("/#"))[-1]


def _norm(text: str) -> str:
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(text))
    return " ".join(re.sub(r"[^\w\s]|_", " ", text.lower()).split())


def _contains_phrase(question: str, phrase: str) -> bool:
    q, p = f" {_norm(question)} ", f" {_norm(phrase)} "
    return len(p.split()) >= 2 and p in q


# ── fix C1: named instance before class ────────────────────────────────────────────
def named_instance_in_question(entities: list[dict[str, Any]] | None, question: str) -> dict[str, Any] | None:
    """The linked instance with the longest label (or identifier mention) occurring in the question, else None
    (step 8: the longest match, so 'Household of <person>' wins over the person)."""
    best, best_len = None, 0
    for e in entities or []:
        kind = str(e.get("node_type") or e.get("functional_type") or e.get("type_functional")
                   or e.get("operational_type") or "").strip().lower()
        if kind != "instance":
            continue
        for text in (e.get("label"), e.get("mention"), e.get("surface_form"), e.get("span")):
            if text and _contains_phrase(question, str(text)) and len(_norm(str(text))) > best_len:
                best, best_len = e, len(_norm(str(text)))
    return best


# ── fix C2: identifier names of instances ──────────────────────────────────────────
_ID_INDEX: dict[int, dict[str, str]] = {}


def identifier_index(graph: rdflib.Graph) -> dict[str, str]:
    """Normalised IRI local name -> IRI, for typed individuals whose local name is an identifier."""
    key = id(graph)
    if key in _ID_INDEX:
        return _ID_INDEX[key]
    classes = set(graph.subjects(RDF.type, OWL.Class)) | set(graph.subjects(RDF.type, RDFS.Class)) | set(
        graph.objects(None, RDF.type))
    idx: dict[str, str] = {}
    seen: set[str] = set()
    for s in set(graph.subjects(RDF.type, None)):  # one entry per individual (it may have several types)
        if not isinstance(s, URIRef) or s in classes or str(s).startswith(_STANDARD):
            continue
        name = _norm(_local(s))
        if len(name.split()) < 2 or not re.search(r"\d", name):
            continue
        if name in seen:  # the same identifier for two IRIs: ambiguous, not indexed
            idx.pop(name, None)
            continue
        seen.add(name)
        idx[name] = str(s)
    _ID_INDEX[key] = idx
    return idx


def identifier_entities(question: str, graph: rdflib.Graph, known_uris: set[str] | None = None) -> list[dict[str, Any]]:
    """Linked-entity entries (instance) for identifiers of the graph that occur in the question."""
    q = f" {_norm(question)} "
    out = []
    for name, uri in identifier_index(graph).items():
        if f" {name} " in q and uri not in (known_uris or set()):
            label = next((str(x) for x in graph.objects(URIRef(uri), RDFS.label)), name)
            out.append({"span": name, "mention": name, "uri": uri, "label": label, "type_functional": "instance",
                        "operational_type": "instance", "final_score": 1.0, "property": None, "filter_role": None,
                        "score_summary": {"final_score": 1.0, "source": "v10_identifier"}})
    return out


# ── fix C4: counted variable aligned with the counted noun ─────────────────────────
_COUNT_CUE = re.compile(r"\b(?:how many|number of|count of|count the|total of)\s+(.*)", re.IGNORECASE)
_PHRASE_STOP = {"the", "a", "an", "of", "in", "from", "do", "does", "did", "are", "is", "were", "was", "have", "has",
                "had", "that", "which", "who", "whose", "among", "with", "for", "at", "by", "per", "on", "to", "there",
                "can", "could", "be", "been", "linked", "recorded", "registered", "associated", "belonging", "this",
                "these", "those", "all", "distinct", "different", "unique", "total", "and", "or"}
_PERSON_NOUNS = {"people", "persons", "person", "individuals", "individual", "members", "member", "housemates",
                 "housemate", "residents", "resident", "women", "men", "woman", "man", "patients", "patient"}


def _singular(w: str) -> str:
    if w in _PERSON_NOUNS:
        return "person"
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        return w[:-1]
    return w


def counted_phrase_words(question: str) -> list[str]:
    """Words of the counted noun phrase, head noun last ('how many COVID tests the ...' -> ['covid', 'test']).
    The phrase stops at a function word or right after its first plural noun (the head of 'how many X')."""
    m = _COUNT_CUE.search(str(question or ""))
    if not m:
        return []
    words: list[str] = []
    for w in re.findall(r"[A-Za-z][A-Za-z\-]*", m.group(1)):
        lw = w.lower()
        if lw in _PHRASE_STOP:
            break
        words.append(_singular(lw))
        if _singular(lw) != lw or lw in _PERSON_NOUNS or len(words) == 4:
            break
    return words


def _words(text: str) -> set[str]:
    return {_singular(w) for w in _norm(text).split() if len(w) > 2 and w not in ("has", "is", "of", "the")}


def _var_words(graph: rdflib.Graph, var: str, nodes: list[Any], preds_into: list[Any]) -> set[str]:
    words: set[str] = set()
    for p in preds_into:
        words |= _words(_local(p))
    for n in nodes[:MAX_NODES]:
        if isinstance(n, Literal):
            if n.datatype and "date" in str(n.datatype).lower() or re.match(r"\d{4}-\d{2}-\d{2}", str(n)):
                words |= {"date", "day"}
            continue
        for t in graph.objects(n, RDF.type):
            if t == OWL.NamedIndividual:
                continue
            words |= _words(_local(t))
            for lab in graph.objects(t, RDFS.label):
                words |= _words(str(lab))
        if (n, RDF.type, None) in graph and any(_local(t).endswith("Person") for t in graph.objects(n, RDF.type)):
            words.add("person")
    return words


_COUNT_SEL = re.compile(r"COUNT\s*\(\s*DISTINCT\s+\?(\w+)\s*\)", re.IGNORECASE)


def align_count_variable(question: str, query: str, graph: rdflib.Graph,
                         known_prefixes: dict[str, str] | None = None) -> tuple[str | None, dict[str, Any]]:
    """(rewritten query or None, info). Moves COUNT(DISTINCT ?v) to the variable that the counted noun names."""
    info: dict[str, Any] = {}
    m = _COUNT_SEL.search(query or "")
    noun = counted_phrase_words(question)
    if not m or not noun:
        return None, info
    import v8_improvements as _v8
    from sparql_postprocess import postprocess_sparql

    triples = _v8._bgp_triples(query, known_prefixes) or []
    variables = sorted({str(x) for tr in triples for x in tr if isinstance(x, Variable)})
    current = m.group(1)
    if current not in variables or len(variables) < 2:
        info["v10_skip"] = "counted variable not in the basic graph pattern"
        return None, info
    try:
        full = postprocess_sparql(query, fallback_prefixes=known_prefixes)
        body = full[full.upper().find("WHERE"):]
        pre = full[: full.upper().find("SELECT")]
        body = re.sub(r"\b(GROUP\s+BY|ORDER\s+BY|LIMIT|OFFSET|HAVING)\b[^}]*$", "", body, flags=re.IGNORECASE)
        rows = list(graph.query(f"{pre} SELECT DISTINCT {' '.join('?' + v for v in variables)} {body} LIMIT 2000"))
    except Exception as exc:  # noqa: BLE001 — no verdict when the projection cannot be run
        info["v10_skip"] = f"projection failed: {str(exc)[:120]}"
        return None, info
    if not rows:
        return None, info
    scores, var_words = {}, {}
    nounset = set(noun)
    for k, v in enumerate(variables):
        nodes = list(dict.fromkeys(r[k] for r in rows if r[k] is not None))
        preds_into = [p for s, p, o in triples if isinstance(o, Variable) and str(o) == v and isinstance(p, URIRef)
                      and p != RDF.type]
        var_words[v] = _var_words(graph, v, nodes, preds_into)
        scores[v] = len(var_words[v] & nounset)
    head = noun[-1]
    info.update(v10_counted_noun=noun, v10_variable_scores=scores)
    has_head = [v for v in variables if head in var_words[v]]
    if len(has_head) == 1:  # the head noun names exactly one variable
        if head in var_words[current]:
            return None, info
        new = has_head[0]
    elif not has_head:  # no variable carries the head noun: the other words of the phrase decide
        best = max(scores.values())
        winners = [v for v, s in scores.items() if s == best]
        if scores.get(current, 0) > 0 or best == 0 or len(winners) != 1:
            return None, info
        new = winners[0]
    else:
        return None, info
    info["v10_count_variable_moved"] = f"?{current} -> ?{new}"
    return _COUNT_SEL.sub(f"COUNT(DISTINCT ?{new})", query, count=1), info


# ── fix C3: path repair of an empty count ──────────────────────────────────────────
def _prepared(query: str, known_prefixes: dict[str, str] | None):
    from rdflib.plugins.sparql import prepareQuery

    from sparql_postprocess import postprocess_sparql

    try:
        return prepareQuery(postprocess_sparql(query, fallback_prefixes=known_prefixes))
    except Exception:  # noqa: BLE001
        return None


def _bgps(prepared) -> list[Any]:
    from rdflib.plugins.sparql.algebra import traverse

    found = []

    def visit(node: Any) -> None:
        if getattr(node, "name", None) == "BGP":
            found.append(node)

    traverse(prepared.algebra, visitPre=visit)
    return found


def _replace_and_text(query: str, known_prefixes: dict[str, str] | None, old: tuple, new: list[tuple]) -> str | None:
    from rdflib.plugins.sparql.algebra import translateAlgebra

    pq = _prepared(query, known_prefixes)  # a fresh algebra (CompValue trees cannot be deep-copied)
    if pq is None:
        return None
    for bgp in _bgps(pq):
        if old in bgp.triples:
            i = bgp.triples.index(old)
            bgp["triples"] = bgp.triples[:i] + new + bgp.triples[i + 1:]
            try:
                return translateAlgebra(pq)
            except Exception:  # noqa: BLE001
                return None
    return None


def _first_value(results: Any) -> Any:
    for row in results:
        for v in row:
            if v is not None:
                return v
    return None


def _non_empty(graph: rdflib.Graph, text: str) -> Any:
    from sparql_guard import is_empty_result

    try:
        res = list(graph.query(text))
    except Exception:  # noqa: BLE001
        return None
    return None if is_empty_result(res) else res


def repair_candidates(query: str, graph: rdflib.Graph, known_prefixes: dict[str, str] | None = None,
                      max_rounds: int = 2) -> list[dict[str, Any]]:
    """Grounded repairs of the first empty triple pattern; each with its kind, the new query text and its value."""
    import v9_fixes as _v9

    pq = _prepared(query, known_prefixes)
    if pq is None:
        return []
    bgps = _bgps(pq)
    triples = [tr for b in bgps for tr in b.triples]
    if not triples:
        return []
    order = _v9.order_patterns(triples)
    prev: list[dict] = [{}]
    failing = None
    for k, tr in enumerate(order):
        rows = _v9._join(graph, order[: k + 1])
        if rows is None:
            return []
        if not rows:
            failing = tr
            break
        prev = rows
    if failing is None:
        return []
    s, p, o = failing
    if not isinstance(p, URIRef) or p == RDF.type:
        return []

    def bound_nodes(term: Any) -> list[Any]:
        if isinstance(term, URIRef) and not str(term).startswith(_STANDARD):
            return [term]
        if isinstance(term, Variable) and prev and str(term) in prev[0]:
            return [n for n in dict.fromkeys(r[str(term)] for r in prev if str(term) in r) if isinstance(n, URIRef)][
                :MAX_NODES]
        return []

    s_nodes, o_nodes = bound_nodes(s), bound_nodes(o)
    p_words = _words(_local(p))
    raw: list[tuple[int, str, list[tuple]]] = []
    all_preds = {x for x in graph.predicates() if x not in (RDF.type, RDFS.label, OWL.sameAs)}
    # (a) same name, another namespace
    for q in all_preds:
        if q != p and _local(q) == _local(p):
            raw.append((0, f"same predicate name <{q}>", [(s, q, o)]))
    b = Variable("v10_bridge")
    if s_nodes:
        out_preds = {q for n in s_nodes for q in graph.predicates(n, None)} - {RDF.type, RDFS.label, OWL.sameAs}
        in_preds = {q for n in s_nodes for q in graph.predicates(None, n)} - {RDF.type, RDFS.label, OWL.sameAs}
        p_subjects = set(graph.subjects(p, None))
        for q in out_preds:  # (b) s -q-> ?b, ?b p o
            if any(x in p_subjects for n in s_nodes for x in graph.objects(n, q)):
                raw.append((1, f"bridge <{q}> then <{p}>", [(s, q, b), (b, p, o)]))
        for q in in_preds:  # (b) ?b -q-> s, ?b p o
            if any(x in p_subjects for n in s_nodes for x in graph.subjects(q, n)):
                raw.append((1, f"bridge inverse <{q}> then <{p}>", [(b, q, s), (b, p, o)]))
        for q in out_preds:  # (c) substitution sharing a word with p
            if q != p and _words(_local(q)) & p_words:
                raw.append((2, f"substitution <{q}>", [(s, q, o)]))
    if o_nodes:
        in_preds = {q for n in o_nodes for q in graph.predicates(None, n)} - {RDF.type, RDFS.label, OWL.sameAs}
        p_objects = set(graph.objects(None, p))
        for q in in_preds:  # (b) s p ?b, ?b -q-> o
            if any(x in p_objects for n in o_nodes for x in graph.subjects(q, n)):
                raw.append((1, f"bridge <{p}> then <{q}>", [(s, p, b), (b, q, o)]))
        for q in in_preds:
            if q != p and _words(_local(q)) & p_words:
                raw.append((2, f"substitution <{q}>", [(s, q, o)]))
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for rank, kind, new in sorted(raw, key=lambda x: (x[0], x[1]))[:MAX_CANDIDATES]:
        text = _replace_and_text(query, known_prefixes, failing, new)
        if not text or text in seen:
            continue
        seen.add(text)
        res = _non_empty(graph, text)
        if res is not None:
            out.append({"rank": rank, "kind": kind, "query": text, "value": str(_first_value(res)),
                        "failing_pattern": " ".join(str(x) for x in failing)})
        elif max_rounds > 1 and rank <= 1:  # a second empty pattern further down the path
            for c in repair_candidates(text, graph, None, max_rounds - 1):
                if c["query"] not in seen:
                    seen.add(c["query"])
                    out.append({**c, "rank": max(rank, c["rank"]), "kind": kind + "; " + c["kind"]})
    out.sort(key=lambda c: c["rank"])
    return out


def repair_feedback(candidates: list[dict[str, Any]], limit: int = 3) -> str:
    if not candidates:
        return ""
    lines = [f"({i + 1}) {c['kind']}: value {c['value']}" for i, c in enumerate(candidates[:limit])]
    return ("GROUNDED REPAIRS of the empty pattern (built from the predicates that the bound nodes actually have, and "
            "executed on the knowledge graph): " + "; ".join(lines) + ". Choose the repair that matches the meaning "
            "of the question, or write a better path; keep the counted variable of the question.")


# ── fix C1b: longest exact instance label (step 8, dev only) ───────────────────────────────────────────────────────
# Diagnosis (offline linking on household labels, 2026-12-04): a question naming "Household of <person>" linked the
# person, whose name is inside the household label, and sometimes not the household at all. With the flag on, the
# individuals whose full label (at least three words, not shared by another individual) occurs in the question are
# added to the linked entities, and a linked instance whose label is contained in a longer matched label is dropped
# (the longest match names the entity).
_LABEL_IDX: dict[int, dict[str, str]] = {}


def long_label_index(graph: rdflib.Graph) -> dict[str, str]:
    key = id(graph)
    if key in _LABEL_IDX:
        return _LABEL_IDX[key]
    seen: dict[str, set[str]] = {}
    for s, lab in graph.subject_objects(RDFS.label):
        if not isinstance(s, URIRef) or (s, RDF.type, OWL.Class) in graph or not any(
                t != OWL.NamedIndividual for t in graph.objects(s, RDF.type)):
            continue
        name = _norm(str(lab))
        if len(name.split()) >= 3:
            seen.setdefault(name, set()).add(str(s))
    _LABEL_IDX[key] = {k: next(iter(v)) for k, v in seen.items() if len(v) == 1}
    return _LABEL_IDX[key]


def long_label_entities(question: str, graph: rdflib.Graph, known_uris: set[str] | None = None) -> list[dict[str, Any]]:
    q = f" {_norm(question)} "
    hits = [(name, uri) for name, uri in long_label_index(graph).items() if f" {name} " in q]
    hits = [(n, u) for n, u in hits if not any(n != m and f" {n} " in f" {m} " for m, _ in hits)]  # longest only
    out = []
    for name, uri in hits:
        if uri in (known_uris or set()):
            continue
        label = next((str(x) for x in graph.objects(URIRef(uri), RDFS.label)), name)
        out.append({"span": name, "mention": name, "uri": uri, "label": label, "type_functional": "instance",
                    "operational_type": "instance", "final_score": 1.0, "property": None, "filter_role": None,
                    "score_summary": {"final_score": 1.0, "source": "v10_long_label"}})
    return out


def drop_contained_instances(entities: list[dict[str, Any]], question: str, graph: rdflib.Graph) -> list[dict[str, Any]]:
    """Drop linked instances whose label lies inside the label of another matched instance (e.g. a person's name
    inside 'Household of <name>'), when that longer label occurs in the question."""
    q = f" {_norm(question)} "
    longs = [_norm(str(e.get("label") or "")) for e in entities
             if str(e.get("type_functional") or e.get("operational_type") or "").lower() == "instance"]
    longs = [l for l in longs if len(l.split()) >= 3 and f" {l} " in q]
    keep = []
    for e in entities:
        lab = _norm(str(e.get("label") or ""))
        kind = str(e.get("type_functional") or e.get("operational_type") or "").lower()
        if kind == "instance" and lab and any(lab != l and f" {lab} " in f" {l} " for l in longs):
            continue
        keep.append(e)
    return keep


# ── fix C5: projected variables aligned with the requested nouns (step 8, dev only) ──────────────────────────────
# Diagnosis on the dev sets (dev_improvements M0/M1, dev2): list questions of category C returned
#   (a) the node instead of the value asked for: the calendar-day node instead of its date, the test node instead of its
#       result ("results of the COVID tests of X" projected ?test);
#   (b) one column only when two are asked ("dates and vaccines", "dates and results").
# With the flag on, the requested nouns are read from the question (the noun phrase after the request verb, split on
# "and" / "together with"), and each is matched with the projected variables by the words of their values (class
# names and labels of the values, the predicate that leads to the variable, "date" for date literals). An unmatched
# noun is served by another variable of the query, else by one predicate (or a value wrapper of a date) from a variable
# of the query; a projected variable that matches no noun is replaced, and a missing noun is added as a column.
# Nothing changes unless the result stays non-empty.
_SYN = {"day": "date", "days": "date", "dates": "date", "when": "date", "outcome": "result", "outcomes": "result",
        "results": "result", "product": "vaccine", "products": "vaccine", "vaccines": "vaccine", "brand": "vaccine",
        "brands": "vaccine"}
_REQ = re.compile(r"\b(?:list|show|retrieve|give(?: me)?|find|get(?: me)?|bring back|reveal|return|enumerate|output|"
                  r"supply|provide|display|present|identify|name|detail|produce|specify|tell (?:me|us)|look up|"
                  r"pull up|bring up|spell out|what (?:are|is|were|was)|which (?:are|is|were|ones are)|"
                  r"what do we have for)\s+(?:me\s+|us\s+)?(?:all\s+)?(?:of\s+)?(?:the\s+|every\s+|each\s+)?(.*)",
                  re.IGNORECASE)
_NP_END = re.compile(r"\s+(?:of|for|when|where|that|who|whom|which|from|in|on|by|to|did|does|do|got|took|received|"
                     r"underwent|are|is|were)\s+", re.IGNORECASE)


def _canon(w: str) -> str:
    w = w.lower()
    return _SYN.get(w, _singular(w))


def requested_nouns(question: str) -> list[str]:
    """Head nouns of the requested columns ('List the test dates and results of X' -> ['date', 'result'])."""
    q = str(question or "")
    m = _REQ.search(q)
    heads: list[str] = []
    if m:
        np = _NP_END.split(m.group(1).rstrip("?. "), maxsplit=1)[0]
        for part in re.split(r"\s+and\s+|\s*,\s*", np):
            words = re.findall(r"[A-Za-z]+", part)
            if words:
                heads.append(_canon(words[-1]))
    for extra in re.findall(r"(?:together with|along with|as well as|with their|with its|with the)\s+(?:the\s+)?"
                            r"([A-Za-z]+)", q, re.IGNORECASE):
        heads.append(_canon(extra))
    out: list[str] = []
    for hd in heads:
        if hd not in out and hd not in _PHRASE_STOP and hd not in _PERSON_NOUNS:
            out.append(hd)
    return out


def _canon_words(words: set[str]) -> set[str]:
    return {_canon(w) for w in words} | words


def _is_date_node(graph: rdflib.Graph, nodes: list[Any]) -> URIRef | None:
    """The literal predicate holding a date for these nodes (e.g. the date of a calendar-day node), else None."""
    preds: set[Any] = set()
    for n in nodes[:MAX_NODES]:
        if not isinstance(n, URIRef):
            return None
        ps = {p for p, o in graph.predicate_objects(n) if isinstance(o, Literal)
              and (o.datatype and "date" in str(o.datatype).lower() or re.match(r"\d{4}-\d{2}-\d{2}$", str(o)))}
        if not ps:
            return None
        preds |= ps
    return next(iter(preds)) if len(preds) == 1 else None


_SELECT_PROJ = re.compile(r"(SELECT\s+(?:DISTINCT\s+|REDUCED\s+)?)((?:\?\w+\s*)+)(?=WHERE|\{|FROM)", re.IGNORECASE)


def align_projection(question: str, query: str, graph: rdflib.Graph,
                     known_prefixes: dict[str, str] | None = None) -> tuple[str | None, dict[str, Any]]:
    """(rewritten query or None, info). Plain SELECT queries only (no aggregate)."""
    info: dict[str, Any] = {}
    m = _SELECT_PROJ.search(query or "")
    heads = requested_nouns(question)
    if not m or not heads or re.search(r"\b(COUNT|SUM|AVG|MIN|MAX|GROUP_CONCAT)\s*\(", query, re.IGNORECASE):
        return None, info
    import v8_improvements as _v8
    from sparql_postprocess import postprocess_sparql

    proj = re.findall(r"\?(\w+)", m.group(2))
    triples = _v8._bgp_triples(query, known_prefixes) or []
    variables = sorted({str(x) for tr in triples for x in tr if isinstance(x, Variable)})
    if not variables or any(p not in variables for p in proj):
        return None, info
    try:
        full = postprocess_sparql(query, fallback_prefixes=known_prefixes)
        body = full[full.upper().find("WHERE"):]
        pre = full[: full.upper().find("SELECT")]
        body = re.sub(r"\b(ORDER\s+BY|LIMIT|OFFSET)\b[^}]*$", "", body, flags=re.IGNORECASE)
        rows = list(graph.query(f"{pre} SELECT DISTINCT {' '.join('?' + v for v in variables)} {body} LIMIT 2000"))
    except Exception as exc:  # noqa: BLE001
        info["v10_projection_skip"] = f"projection failed: {str(exc)[:100]}"
        return None, info
    if not rows:
        return None, info
    nodes = {v: list(dict.fromkeys(r[k] for r in rows if r[k] is not None)) for k, v in enumerate(variables)}
    words = {}
    for v in variables:
        preds_into = [p for s, p, o in triples if isinstance(o, Variable) and str(o) == v and isinstance(p, URIRef)
                      and p != RDF.type]
        words[v] = _canon_words(_var_words(graph, v, nodes[v], preds_into))
    info["v10_requested_nouns"] = heads
    new_proj = list(proj)
    extra_triples: list[str] = []
    changed = False
    served: dict[str, str] = {}
    for hd in heads:
        for v in new_proj:
            if hd in words[v]:
                served[hd] = v
                break
    for hd in heads:
        target = served.get(hd)
        # a date asked, a date node returned: the date literal of the node
        if hd == "date" and target and nodes[target] and not isinstance(nodes[target][0], Literal):
            p = _is_date_node(graph, nodes[target])
            if p is not None:
                nv = f"v10_{target}_value"
                extra_triples.append(f"?{target} <{p}> ?{nv} .")
                new_proj[new_proj.index(target)] = nv
                changed = True
            continue
        if target:
            continue
        # another variable of the query carries the noun
        cands = [v for v in variables if v not in new_proj and hd in words[v]]
        repl = None
        if len(cands) == 1:
            repl = f"?{cands[0]}"
            nv = cands[0]
        else:  # one predicate from a variable of the query (a value wrapper for a date)
            found = []
            for v in variables:
                ns = [n for n in nodes[v] if isinstance(n, URIRef)][:MAX_NODES]
                if not ns:
                    continue
                for p in {p for n in ns for p in graph.predicates(n, None)} - {RDF.type, RDFS.label, OWL.sameAs}:
                    objs = [o for n in ns for o in graph.objects(n, p)][:MAX_NODES]
                    ow = _canon_words(_var_words(graph, "", objs, [p]))
                    if hd in ow:
                        found.append((v, p, objs))
            if hd == "date":
                found = [f for f in found if f[2] and (isinstance(f[2][0], Literal) or _is_date_node(graph, f[2]))]
            if len({(v, p) for v, p, _ in found}) == 1:
                v, p, objs = found[0]
                nv = f"v10_{hd}"
                extra_triples.append(f"?{v} <{p}> ?{nv} .")
                if hd == "date" and not isinstance(objs[0], Literal):
                    dp = _is_date_node(graph, objs)
                    extra_triples.append(f"?{nv} <{dp}> ?{nv}_value .")
                    nv = f"{nv}_value"
                repl = f"?{nv}"
        if repl is None:
            continue
        unmatched = [v for v in new_proj if not any(h in words.get(v, set()) for h in heads)]
        if unmatched and len(new_proj) >= len(heads):
            new_proj[new_proj.index(unmatched[0])] = repl.lstrip("?")
        else:
            new_proj.append(repl.lstrip("?"))
        changed = True
    if not changed:
        return None, info
    new = query[: m.start(2)] + " ".join("?" + v for v in new_proj) + " " + query[m.end(2):]
    if extra_triples:
        k = new.rfind("}")
        new = new[:k] + " " + " ".join(extra_triples) + " " + new[k:]
    info["v10_projection"] = f"{' '.join(proj)} -> {' '.join(new_proj)}"
    return new, info
