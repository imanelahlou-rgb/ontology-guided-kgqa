# Multi-Hop KGQA Pipeline (Without COUNT)

Technical reference for **multi-hop lookup** questions: decomposition into ordered sub-questions, per-hop KG path retrieval (bi-encoder + cross-encoder), retained chain construction, and LLM SPARQL generation.

**Entry class:** `multi_hop/pipeline.py` → `MultiHopRetrievalPipeline`  
**Primary method:** `run_diagnostic()` (full trace + SPARQL); `run()` returns `RetrievalResult` or raises on error.

---

## 1. Overview

### What it does

1. Links entities on the **full question** (`EntityLinkingPipelineOrchestrator.run()`).
2. Decomposes via `decompose_question()` (GPT-4o; may use schema-aware prompt when bundles route inside the decomposer — see `README_DECOMPOSERS.md`).
3. Routes schema **bundles** again from linked `entity_types` + question (`route_question()`, ~993–998).
4. Extracts **type constraints** from decomposition + linked inferred classes (`_extract_type_constraints`, ~1021–1027).
5. Runs **`detect_class_anchor()`** — if no linked **instance** and `len(subquestions) > 1`, may take the **class-anchor fast path** (no path retrieval; `build_class_anchor_prompt`, ~1153–1227).
6. Otherwise, for each non–class-constraint sub-question: select anchor → rank properties → generate paths → rank paths (CE on verbalized paths) → append hop; optional terminal-hop extension (`chain_hop_selector`).
7. Builds a **retained chain** of `(head, property, tail, direction)` hops (plus synthetic hops for inferred-class `rdf:type` and class-anchored property ranking).
8. Generates and executes SPARQL (`build_prompt_multihop` + `run_sparql_pipeline_multihop`, or city literal synthetic chain on `no_anchor_fallback`).

### When it is triggered

- Eval / tests: `test_pipeline_multihop.py` with `question_type: "multi_hop"` in `data/test_multihop_pipeline.json`.
- Programmatic: `MultiHopRetrievalPipeline(config).run_diagnostic(question)`.
- **Not** used when the COUNT multi-hop path is required (`pipeline_count.py`).

```mermaid
flowchart TB
  Q[Full question] --> EL[Entity linking]
  EL --> DEC[decompose_question]
  DEC --> RT[route_question]
  RT --> CA{detect_class_anchor\nno instance + multi SQ?}
  CA -->|yes| CAP[build_class_anchor_prompt\nPATH A fast path]
  CAP --> SP2[run_sparql_pipeline_multihop]
  CA -->|no| LOOP[SQ loop: skip class-type SQs]
  LOOP --> H1[anchor + bi-encoder + paths + CE]
  H1 --> H2[propagate / subject_change]
  H2 --> HN[SQn]
  HN --> RC[retained_chain]
  RC --> PB[build_prompt_multihop]
  PB --> SP[run_sparql_pipeline_multihop]
  SP --> ANS[Decoded answer string]
  SP2 --> ANS
```

---

## 2. Question decomposition (GPT-4o)

**Module:** `query_decomposer.py`  
**Function:** `decompose_question(question, entities) -> dict`  
**Model:** `gpt-4o`, `temperature=0`, JSON response format.

### Prompt rules (summary)

- Each sub-question should be **one KG hop** when possible.
- **Named entities** only in `entities` lists (not property words like "birth date").
- First sub-question must include at least one named entity from the question.
- Pronoun / anaphora steps use `"entities": []`.
- No meta sub-questions ("identify the entity for X").
- Single-hop questions → exactly **one** sub-question.

### Output shape

```json
{
  "subquestions": [
    {
      "text": "...",
      "entities": ["..."],
      "subject_change": false,
      "expected_anchor_type": "...",
      "expected_property_or_relation": "...",
      "expected_tail_type": "..."
    }
  ],
  "subqueries": ["normalized text", ...],
  "decomposition": [
    {
      "step": 1,
      "sub_question": "...",
      "text": "...",
      "entities": [],
      "subject_change": false,
      "expected_anchor_type": "",
      "expected_property_or_relation": "",
      "expected_tail_type": "",
      "notes": ""
    }
  ]
}
```

Schema fields on `subquestions` / `decomposition` are populated when the decomposer uses the schema-aware prompt; otherwise they may be empty strings (~`query_decomposer.py` 502–521).

Validation: `_validate_payload()` + `validate_decomposition()`; up to **2 attempts** with error feedback; on persistent failure → `_fallback_result()` (single sub-question = full question).

The pipeline passes linked entities as JSON `{"question", "entities"}` with `mention`, `uri`, `label` (~953–962). That list is not a hard constraint on hop predicates, but anchors and type constraints are derived from linking + decomposition.

---

## 3. Module-by-module execution order

### 3.1 Entity linking (full question)

Same stack as single-hop:

| File | Function |
|------|----------|
| `entity_extraction/hybrid_extractor.py` | `extract_spans_for_chroma_retrieval()` |
| `entity_extraction/literal_extractor.py` | `extract_literal_entities()` |
| `entity_linking/pipeline_orchestrator.py` | `EntityLinkingPipelineOrchestrator.run()` |
| `entity_linking/cross_encoder_reranker.py` | `rerank_span_candidates()` |

Pipeline wraps results in `_linked_entities_from_payload()` → `surface_form`, `uri`, `node_type`, `linker_score`.

### 3.2 Decomposition

| File | Function |
|------|----------|
| `query_decomposer.py` | `decompose_question()` |

Normalized texts: `multi_hop/subquestion_normalizer.normalize_subquestion()`.

### 3.3 Bundle routing

| File | Function |
|------|----------|
| `multi_hop/routing/bundle_router.py` | `route_question(question, entity_types, bundles_path)` |

`entity_types` = compact `rdf:type` CURIEs from linked instance/class URIs (`_entity_types_for_routing`).

`decompose_question()` also calls `route_question()` internally before its LLM call; the pipeline’s second `route_question()` (~993–998) supplies bundles for retrieval ranking and SPARQL prompts.

### 3.3b Type-constraint sub-questions

`_extract_type_constraints()` (~621–666) records inferred-class filters when a sub-question’s entities or decomposition step imply an OWL class (`INFERRED_CLASSES`, `rdf:type`, etc.). Indices are stored in `class_sq_indices`.

During the retrieval loop (~1232–1285), SQs in `class_sq_indices` are **skipped** for bi-encoder / path retrieval (`skip_reason: class_type_constraint`). When the class URI is in `INFERRED_CLASSES`, `_maybe_auto_route_inferred_class()` appends a synthetic `?target rdf:type <class>` hop (~820–894) and keeps the class URI as the propagated anchor.

After a skipped class SQ, **CLASS→RESET** (~1287–1330) may set the next anchor from the propagated instance, an entity surface on the current SQ, or the skipped class URI.

### 3.3c Class-anchor fast path (PATH A)

When `detect_class_anchor()` returns true (~1143–1152) — no `node_type == "instance"` in `full_linked_entities`, and `len(subquestions) > 1` — the pipeline skips the retrieval loop and calls `build_class_anchor_prompt(is_count=False)` with `decomposition_steps` rebuilt from `structured_subquestions` (~1166–1186). Schema `expected_*` fields come from the decomposer (not `_enrich_decomposition_steps()`, which remains defined but unused on this path). SPARQL runs via `run_sparql_pipeline_multihop()` with an empty `retained_chain`. On failure, trace flag `class_anchor_sparql_failed` (~1205–1211).

See `multi_hop/pipeline_class_anchor.py` and `README_DECOMPOSERS.md` §6.

### 3.4 Per sub-question: anchor selection

| File | Method |
|------|--------|
| `multi_hop/pipeline.py` | `_select_anchor_for_subquestion()` |

**Priority (see `_select_anchor_for_subquestion`, ~367–497):**

1. **`is_type_constraint`** — use `type_constraint_class_uri` or first class among SQ-linked entities (`class_level_question_anchor`).
2. **Explicit class** on the SQ — allowed as class anchor only if `is_type_constraint`, or SQ1 with no multi-word capitalized person name in the full question (`HAS_MULTIWORD_CAPITALIZED_NAME`); otherwise prefer **propagated instance** or return no anchor.
3. **Explicit instance** on the SQ (`explicit_subquestion_anchor`).
4. **Propagated instance** from previous hop (`fallback_to_propagated_anchor`).
5. **Global backup** from full-question linking (`fallback_to_global_backup_anchor`).
6. For **SQ > 1** with empty `entities` and a propagated anchor (and not just after CLASS→RESET): **`forced_propagated_anchor`** (~1393–1414).
7. **Inferred class** propagated from a prior auto-typed hop: `inferred_class_propagated_anchor` (~1371–1392).

Properties are never anchors (`rejected_property_anchors`).

**Class anchor during retrieval (not PATH A):** when the current node is a **class** URI, `generate_paths` is skipped; top-1 bi-encoder property becomes a **synthetic hop** `?target → property → ?hop_N` (~1653–1703), and the class URI stays the anchor for the next SQ.

**Config:** `MultiHopConfig.top_k_properties = 5`, `max_hops = 5`.

### 3.5 Candidate properties

| File | Method |
|------|--------|
| `multi_hop/pipeline.py` | `_retrieve_candidate_properties_with_stats()` |
| `multi_hop/class_property_cache.py` | Cached outgoing/incoming for **class** nodes |
| `schema_retrieval/triple_retriever.py` | `_filter()` + `kgqa_whitelist.is_allowed_property` |

### 3.6 Property ranking (bi-encoder)

| File | Class |
|------|-------|
| `multi_hop/bi_encoder_ranker.py` | `BiEncoderRanker.rank_properties()` |

**Inputs:** sub-question text, candidate property URIs, optional `target_property_hints` (from linking + bundle predicates, weight 0.20), truncated bundle description (800 chars).

**Output:** Top `top_k_properties` (default 5) with `bi_encoder_score`, `hint_bonus`, `final_property_score`.

### 3.7 Path generation and verbalization

| File | Function |
|------|----------|
| `multi_hop/path_generator.py` | `generate_paths(graph, anchor, ranked_properties)` |
| `multi_hop/path_verbalizer.py` | `verbalize_chain(retained_chain, hop_tuple, graph)` |

`supplement_terminal_event_hop()` may add paths on the last retrieval SQ before ranking (~1707–1712). Cross-encoder input uses **verbalized** path strings (~1763–1777); the multihop SPARQL prompt and trace use **URI-only** path text via `_path_uri_text()` (~1770–1772). Per-hop verbalizations in `_trace_retained_chain` are disabled (`None`, ~2048–2050).

### 3.8 Path ranking (cross-encoder)

| File | Class |
|------|-------|
| `multi_hop/cross_encoder_ranker.py` | `CrossEncoderRanker.rank_paths()` |
| `multi_hop/chain_hop_selector.py` | `select_terminal_hop_path_index()`, `is_terminal_retrieval_hop()` |

**Query:** `f"{full_question} | {subquestion}"`  
**Inputs:** verbalized path strings + bi-encoder scores (tie-break). On the **terminal retrieval SQ**, `select_terminal_hop_path_index()` may override direction (incoming → outgoing) (~1778–1787).  
**Output:** `best_idx`, CE scores; **top-3** paths stored per hop in `hop_top3_candidates` for the LLM prompt (~1810–1811).

### 3.9 Next-anchor / answer chaining

| File | Function |
|------|----------|
| `multi_hop/next_anchor_resolver.py` | `derive_next_anchor(best_path_tail, subquestion_index, total_subquestions)` |

| Tail type | Behavior |
|-----------|----------|
| **URI instance** | Tail becomes next hop anchor only if `subject_change` is true on the current SQ (~1815–1926); filter hops keep `current_anchor_node` |
| **Literal, not last SQ** | `requires_reextract_next_sq=True` → re-link anchors from **next** sub-question text |
| **Literal, last SQ** | `final_answer` = literal value (`final_literal_answer`) |

On the terminal retrieval hop, `try_extend_chain_last_hop()` may append one more property hop past an event node (~1819–1830).

### 3.10 Retained chain

Built as list of tuples appended each hop:

```python
(head, property_uri, tail, direction)
```

Traced via `_trace_retained_chain()` with verbalizations and `top3_candidates` per hop.

### 3.11 SPARQL generation

| File | Function |
|------|----------|
| `multi_hop/prompt_builder_multihop.py` | `build_prompt_multihop()`, `run_sparql_pipeline_multihop()` |
| `multi_hop/pipeline.py` | `run_sparql_pipeline_multihop()` wrapper decodes rdflib results |

**Flow:** `generate_sparql` → `execute_sparql` → on failure `correct_sparql_multihop()` → on failure `fallback_from_chain()` (NL answer from verbalizations only).

```695:739:c:\Users\DELL\Desktop\Systeme_QAbased_on_KG\System\multi_hop\prompt_builder_multihop.py
def run_sparql_pipeline_multihop(
    question: str,
    prompt_package: dict[str, str],
    retained_chain: list[dict[str, Any]],
    prefixes: dict[str, str],
    graph: rdflib.Graph,
) -> dict[str, Any]:
    """Run multi-hop SPARQL generation, execution, correction, and fallback."""
    ...
    fallback_text = fallback_from_chain(question=question, retained_chain=retained_chain)
    return {
        "status": "fallback",
        ...
    }
```

Few-shot selection: `select_few_shots()` over `data/few_shot_multihop_dataset.json` (bi-encoder similarity).

---

## 4. Anchor propagation logic between hops

```mermaid
sequenceDiagram
  participant SQ1 as Sub-question 1
  participant Path1 as Best path 1
  participant NA as derive_next_anchor
  participant SQ2 as Sub-question 2
  SQ1->>Path1: anchor = selected/propagated
  Path1->>NA: tail node
  alt URI tail
    NA->>SQ2: current_anchor = tail URI
  else Literal mid-chain
    NA->>SQ2: re-extract anchors from SQ2 text
  end
  SQ2->>SQ2: _select_anchor_for_subquestion(propagated_anchor)
```

For **SQ > 1** with **no** declared entities and an existing chain, the pipeline often uses **`forced_propagated_anchor`** (~1393–1414) instead of re-linking. When the SQ lists explicit instance entities, `explicit_subquestion_anchor` wins over propagation unless inferred-class propagation applies.

---

## 5. Retained chain construction

- One **best** path per sub-question (rank-1 cross-encoder).
- Hops stored with: `head_uri`, `property_uri`, `tail_uri`, `direction`, optional `top3_candidates`.
- Final intermediate answer may be set from literal tail on last hop before SPARQL.
- **Inferred-class auto-type hops** — synthetic `rdf:type` rows in `retained_chain` when anchor is an inferred OWL class (~820–894, ~1239–1277).
- **Class-anchor synthetic hops** — during retrieval on a class node, `?target → top property → ?hop_N` without `generate_paths` (~1653–1703).
- **No-anchor fallback** — if SQ1 anchor selection fails (`no_anchor_fallback`), the retrieval loop is skipped (~1232); SPARQL may still run with a city literal synthetic chain when literals exist (~2056–2068):

```2056:2068:c:\Users\DELL\Desktop\Systeme_QAbased_on_KG\System\multi_hop\pipeline.py
                if no_anchor_fallback and not traced_retained_chain:
                    city_literals = self._extracted_literals_for_prompt(linker_payload)
                    city_uri = str(city_literals[0].get("uri", "")).strip() if city_literals else ""
                    traced_retained_chain = [
                        {
                            "hop": 1,
                            "head": city_uri,
                            "property_uri": "http://ontology.eil.utoronto.ca/icontact.owl#hasCity",
                            "tail": city_uri,
                            "direction": "incoming",
                            "verbalization": "City literal filter (no path retrieval).",
                        }
                    ]
```

---

## 6. Error handling and fallback strategy

| Failure | Behavior |
|---------|----------|
| Empty decomposition | `status: error`, no retrieval (~975–991) |
| Class-anchor fast path SPARQL fail | `class_anchor_sparql_failed`; `status: error` (~1205–1215) |
| No anchor SQ1 | `no_anchor_fallback` — skip SQ loop; city synthetic chain if literals (~1082, 2053–2068) |
| No anchor mid-chain, no prior chain | Stop retrieval loop; may still attempt SPARQL if partial chain / type constraints |
| No properties after whitelist | `error` set, break loop |
| No paths from ranked properties | `error`, break |
| Property as propagated tail | `error`: properties cannot be anchors |
| SPARQL fail (path retrieval branch) | Correct → else `fallback_from_chain` NL answer |
| `run()` | Raises `ValueError` if `run_diagnostic` status not success |

Warnings (non-fatal): fewer than `top_k` properties; fewer paths than ranked properties.

---

## 7. Worked example (3-hop)

**Question (T01):** *"On what date did Hana Idrissi receive her COVID-19 vaccination?"*  
**Expected answer:** `2021-03-19`

### Decomposition (typical)

| SQ | Text | Entities |
|----|------|----------|
| 1 | COVID vaccination of Hana Idrissi | `Hana Idrissi` |
| 2 | When did this vaccination begin? | `[]` |
| 3 | XSD date of this calendar day | `[]` |

### Retrieval chain (reference)

| Hop | Property | Tail |
|-----|----------|------|
| 1 | `covid:hasBeenVaccinated` | vaccination resource |
| 2 | `activity:beginOf` | time instance |
| 3 | `time:inXSDDate` | date literal |

### SPARQL (dataset reference)

```sparql
PREFIX covid: <http://ontology.eil.utoronto.ca/icity/COVID#>
PREFIX activity: <http://ontology.eil.utoronto.ca/icity/Activity/>
PREFIX time: <http://www.w3.org/2006/time#>
SELECT ?answer WHERE {
  <...person_hana_idrissi_2> covid:hasBeenVaccinated ?hop1_tail .
  ?hop1_tail activity:beginOf ?hop2_tail .
  ?hop2_tail time:inXSDDate ?answer .
}
```

### Pipeline answer decoding

`pipeline.run_sparql_pipeline_multihop()` wraps raw `rdflib` bindings into a plain string via `_decode_sparql_result()`.

**Eval note:** `test_pipeline_multihop.py` on 10 questions — historically **9/10** match; common failure mode is postal-code over-binding (T06), not decode.

---

## 8. Known limitations

- Decomposition quality fully depends on GPT-4o; validator does not check ontology validity of hops.
- Path retrieval is **greedy** (one best path per SQ); no beam search over full question.
- **PATH A (class fast path)** has no path retriever behind it — empty or wrong `expected_*` from the decomposer yields weak SPARQL (see `README_DECOMPOSERS.md`).
- **Any linked instance** disables the class fast path even when type constraints exist; those questions must use path retrieval.
- Class-anchored **retrieval** uses synthetic `?hop_N` tails, not real instance URIs from the KG.
- SPARQL still LLM-generated; retained chain constrains properties but not all failure modes.
- `build_prompt_multihop` raises `NotImplementedError` for `multi_hop_count` — use COUNT pipeline.
- Literal mid-chain depends on re-linking next SQ text.
- `subject_change=false` filter hops do not advance the propagated anchor (~1926).
- Superlative questions: optional class aggregation path in prompt builder when class name appears in question.

---

## Key files quick reference

| Component | Path |
|-----------|------|
| Orchestrator | `multi_hop/pipeline.py` |
| Class-anchor fast path | `multi_hop/pipeline_class_anchor.py` |
| Terminal hop / chain extension | `multi_hop/chain_hop_selector.py` |
| Decomposer | `query_decomposer.py` |
| Decomposition validation | `multi_hop/decomposition_validator.py` |
| Bundle router | `multi_hop/routing/bundle_router.py` |
| Prompts + SPARQL | `multi_hop/prompt_builder_multihop.py` |
| Config | `multi_hop/config.py` |
| Test harness | `test_pipeline_multihop.py` |
| Dataset | `data/test_multihop_pipeline.json` |
| Decomposer reference | `multi_hop/README_DECOMPOSERS.md` |
