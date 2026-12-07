"""v9 fixes (2026-12-04), behind the flag KGQA_V9_FIXES=1. Flag off: no behaviour change anywhere.

Fix A, empty or zero result: ontology-guided path diagnosis for the correction round.
Diagnosis of test v8 (seen set, diagnosis only): 14 count questions returned 0 because a triple pattern of the
generated query used a predicate that does not exist at that point of the path, for example:
  - `?contact covid:hasContact ?o` on a contact node, which only has hasContactWith / beginOf;
  - the count taken over the reified class PersonHealthStateCovid, joined to the person by manifestationOf, instead
    of the person's own covid:hasState.
The correction round of the generation fixes (sparql_guard.check_and_correct) then received only "the query returned
no result (or a count of 0)" and repeated the error.

With the flag on, that feedback is replaced by facts read from the knowledge graph:
  1. the basic graph pattern of the query is joined pattern by pattern, starting from the patterns that contain a
     constant IRI. The first pattern that makes the join empty is reported, together with the predicates that the
     nodes already bound at that point actually have (outgoing and incoming, with their counts and node types);
  2. for every instance named in the query or in the generation prompt (at most 3), its outgoing and incoming
     predicates with counts and the types of the nodes they lead to (one hop).
A second correction round is allowed when the first corrected query is still empty (sparql_guard).
No question template, no few-shot example, no test specification is used: only the query and the graph.
"""
from __future__ import annotations

import os
import re
from collections import Counter
from typing import Any

import rdflib
from rdflib import OWL, RDF, RDFS, Literal, URIRef, Variable

FLAG_ENV = "KGQA_V9_FIXES"
_STANDARD = ("http://www.w3.org/1999/02/22-rdf-syntax-ns#", "http://www.w3.org/2000/01/rdf-schema#",
             "http://www.w3.org/2002/07/owl#", "http://www.w3.org/2001/XMLSchema#")
_DROP = {RDF.type, RDFS.label, OWL.sameAs}
MAX_NODES = 50
MAX_PREDICATES = 12
MAX_INSTANCES = 3


def enabled() -> bool:
    return os.environ.get(FLAG_ENV, "").strip() == "1"


def _local(iri: Any) -> str:
    return re.split(r"[#/]", str(iri).rstrip("/#"))[-1]


def _fmt(t: Any) -> str:
    if isinstance(t, Variable):
        return f"?{t}"
    if isinstance(t, URIRef):
        return f"<{t}>"
    if isinstance(t, Literal):
        return t.n3()
    return str(t)


def _pattern_text(tr: tuple[Any, Any, Any]) -> str:
    return " ".join(_fmt(x) for x in tr) + " ."


def _is_constant_iri(t: Any) -> bool:
    return isinstance(t, URIRef) and not str(t).startswith(_STANDARD)


def order_patterns(triples: list[tuple[Any, Any, Any]]) -> list[tuple[Any, Any, Any]]:
    """Join order: a pattern with a constant IRI first (subject preferred), then patterns sharing a variable."""
    rest = list(triples)
    if not rest:
        return []

    def start_key(tr):
        s, p, o = tr
        return (0 if _is_constant_iri(s) else 1 if _is_constant_iri(o) and p != RDF.type else 2 if p == RDF.type else 3)

    first = min(rest, key=start_key)
    order = [first]
    rest.remove(first)
    bound = {x for x in first if isinstance(x, Variable)}
    while rest:
        nxt = next((tr for tr in rest if any(isinstance(x, Variable) and x in bound for x in tr)), rest[0])
        order.append(nxt)
        rest.remove(nxt)
        bound |= {x for x in nxt if isinstance(x, Variable)}
    return order


def _join(graph: rdflib.Graph, patterns: list[tuple[Any, Any, Any]], limit: int = 500) -> list[dict] | None:
    body = " ".join(_pattern_text(tr) for tr in patterns)
    try:
        return [row.asdict() for row in graph.query(f"SELECT * WHERE {{ {body} }} LIMIT {limit}")]
    except Exception:  # noqa: BLE001 — a pattern that rdflib cannot evaluate alone: no diagnosis
        return None


def _node_profile(graph: rdflib.Graph, nodes: list[Any]) -> str:
    nodes = [n for n in nodes if isinstance(n, URIRef)][:MAX_NODES]
    if not nodes:
        return ""
    types, out_c, in_c = Counter(), Counter(), Counter()
    for n in nodes:
        types.update({_local(t) for t in graph.objects(n, RDF.type) if t != OWL.NamedIndividual})
        out_c.update({p for p in graph.predicates(n, None) if p not in _DROP})
        in_c.update({p for p in graph.predicates(None, n) if p not in _DROP})
    t = ", ".join(x for x, _ in types.most_common(4)) or "untyped"
    out = ", ".join(f"<{p}>" for p, _ in out_c.most_common(MAX_PREDICATES)) or "none"
    inc = ", ".join(f"<{p}>" for p, _ in in_c.most_common(MAX_PREDICATES)) or "none"
    return f"(types: {t}) have these OUTGOING predicates in the graph: {out}; and these INCOMING predicates: {inc}."


def empty_pattern_diagnosis(query: str, graph: rdflib.Graph,
                            known_prefixes: dict[str, str] | None = None) -> str | None:
    import v8_improvements as _v8

    triples = _v8._bgp_triples(query, known_prefixes)
    if not triples:
        return None
    order = order_patterns(triples)
    prev: list[dict] = [{}]
    for k, tr in enumerate(order):
        rows = _join(graph, order[: k + 1])
        if rows is None:
            return None
        if rows:
            prev = rows
            continue
        msg = [f"PATH DIAGNOSIS: the triple pattern `{_pattern_text(tr)}` matches nothing"
               + (f" once the earlier patterns `{' '.join(_pattern_text(x) for x in order[:k])}` are applied."
                  if k else " in the knowledge graph.")]
        s, _p, o = tr
        for name, term in (("subject", s), ("object", o)):
            if isinstance(term, Variable) and k and str(term) in prev[0]:
                nodes = list(dict.fromkeys(r[str(term)] for r in prev if str(term) in r))
                prof = _node_profile(graph, nodes)
                if prof:
                    msg.append(f"The {len(nodes)} node(s) already bound to ?{term} {prof}")
            elif _is_constant_iri(term):
                prof = _node_profile(graph, [term])
                if prof:
                    msg.append(f"The {name} <{term}> {prof}")
        msg.append("Use only predicates that these nodes actually have, in the right direction.")
        return " ".join(msg)
    return None  # the pattern join is not empty: the emptiness comes from a FILTER, an OPTIONAL or the aggregate


_IRI = re.compile(r"<(https?://[^\s<>\"]+)>|\b(\w+):(\w[\w\-.]*)")


def named_instances(texts: list[str], graph: rdflib.Graph,
                    known_prefixes: dict[str, str] | None = None) -> list[URIRef]:
    """Instances (individuals, not classes or properties) whose IRI occurs in the given texts, in order."""
    prefixes = dict(known_prefixes or {})
    for text in texts:  # PREFIX declarations of the texts themselves
        prefixes.update({k: v for k, v in re.findall(r"PREFIX\s+(\w*):\s*<([^>]+)>", text or "", re.IGNORECASE)})
    found: list[URIRef] = []
    for text in texts:
        for m in _IRI.finditer(text or ""):
            if m.group(1):
                iri = m.group(1)
            elif m.group(2) in prefixes:
                iri = prefixes[m.group(2)] + m.group(3)
            else:
                continue
            u = URIRef(iri.rstrip("."))
            if u in found or str(u).startswith(_STANDARD):
                continue
            if (u, RDF.type, OWL.Class) in graph or (u, RDF.type, RDFS.Class) in graph:
                continue
            if (u, RDF.type, OWL.ObjectProperty) in graph or (u, RDF.type, OWL.DatatypeProperty) in graph:
                continue
            if (None, RDF.type, u) in graph:  # used as a class
                continue
            if (u, None, None) in graph or (None, None, u) in graph:
                found.append(u)
    return found[:MAX_INSTANCES]


def instance_facts(instances: list[URIRef], graph: rdflib.Graph) -> str:
    """One-hop facts of the named instances: predicate, number of values and the types of the values."""
    parts = []
    for inst in instances:
        out, inc = [], []
        out_c = Counter(p for p in graph.predicates(inst, None) if p not in _DROP)
        for p, n in out_c.most_common(MAX_PREDICATES):
            ts = Counter(_local(t) for o in graph.objects(inst, p) for t in graph.objects(o, RDF.type)
                         if t != OWL.NamedIndividual)
            kinds = ", ".join(x for x, _ in ts.most_common(2)) or "literal or untyped"
            out.append(f"<{p}> -> {n} value(s) [{kinds}]")
        in_c = Counter(p for p in graph.predicates(None, inst) if p not in _DROP)
        for p, n in in_c.most_common(6):
            inc.append(f"<{p}> <- {n} node(s)")
        if out or inc:
            parts.append(f"<{inst}>: outgoing " + ("; ".join(out) or "none") + ". Incoming " + ("; ".join(inc) or "none")
                         + ".")
    if not parts:
        return ""
    return ("FACTS OF THE NAMED ENTITIES (read from the knowledge graph; when the question counts or lists things "
            "of a named entity, start the path at that entity and follow these predicates): " + " ".join(parts))


def empty_result_feedback(query: str, prompt_text: str, graph: rdflib.Graph,
                          known_prefixes: dict[str, str] | None = None) -> str:
    """Feedback that replaces 'the query returned no result' when the flag is on ('' when nothing is found)."""
    parts = []
    diag = empty_pattern_diagnosis(query, graph, known_prefixes)
    if diag:
        parts.append(diag)
    facts = instance_facts(named_instances([query, prompt_text], graph, known_prefixes), graph)
    if facts:
        parts.append(facts)
    return " ".join(parts)


# ---------------------------------------------------------------------------------------------------------------
# Fix B, literal mid-chain anchor (multi-hop pipeline, multi_hop/pipeline.py, run_diagnostic).
# Root cause: when the chosen path of a non-final hop ends on a literal (for example a test outcome "Positive" or a
# date value), the pipeline drops the propagated anchor and re-runs entity linking on the next sub-question. The
# decomposer writes the next sub-questions with anaphora ("this test", "this instant"), so no entity is linked and the
# question stops with "No anchor found in sq_N during literal mid-chain recovery".
# Fix (flag on): the next anchor is taken from the nodes of the chain built so far. The node whose type names share
# the most words with the next sub-question is chosen; ties go to the most recent node; without any shared word, the
# subject of the literal edge is kept. Only graph types and the sub-question text are used.
# ---------------------------------------------------------------------------------------------------------------
_STOP = {"the", "a", "an", "of", "this", "that", "these", "those", "what", "which", "is", "was", "were", "are", "did",
         "do", "does", "for", "in", "on", "at", "to", "by", "with", "its", "their", "his", "her", "and", "or", "has",
         "have", "had", "when", "who", "whom", "how", "value", "named", "individual", "thing"}


def _words(text: str) -> set[str]:
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(text))
    return {w for w in re.findall(r"[a-z]+", text.lower()) if w not in _STOP and len(w) > 2}


def _type_words(graph: rdflib.Graph, node: URIRef) -> set[str]:
    words: set[str] = set()
    for t in graph.objects(node, RDF.type):
        if t == OWL.NamedIndividual:
            continue
        words |= _words(_local(t))
        for lab in graph.objects(t, RDFS.label):
            words |= _words(str(lab))
    return words


def literal_midchain_anchor(next_sq_text: str, chain: list[tuple], graph: rdflib.Graph) -> tuple[URIRef | None, str]:
    """Return (anchor, reason) for the next hop after a literal tail mid-chain, from the chain's own nodes."""
    nodes: list[URIRef] = []
    for hop in reversed(chain):
        head, tail = hop[0], hop[2]
        for n in (tail, head):  # most recent first
            if isinstance(n, URIRef) and n not in nodes:
                nodes.append(n)
    if not nodes:
        return None, "no_chain_node"
    sq_words = _words(next_sq_text)
    scored = [(len(_type_words(graph, n) & sq_words), -k, n) for k, n in enumerate(nodes)]
    best = max(scored)
    if best[0] > 0:
        return best[2], f"type_word_overlap={best[0]}"
    last = chain[-1]
    head = last[0] if isinstance(last[2], Literal) else None
    if isinstance(head, URIRef):
        return head, "subject_of_literal_edge"
    return nodes[0], "most_recent_chain_node"
