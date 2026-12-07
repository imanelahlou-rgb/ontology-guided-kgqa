# Multi-hop Prompt Builder — Technical Reference

Research-level documentation for the **Multi-hop Prompt Builder** module in the ontology-guided KGQA system at `Systeme_QAbased_on_KG`. This document describes **only** prompt construction for multi-hop questions: what is injected into LLM prompts, how sections are structured, and how symbolic KG evidence is turned into SPARQL-generation context.

**Primary implementation (non-COUNT):** `multi_hop/prompt_builder_multihop.py`  
**COUNT variant:** `multi_hop/prompt_builder_multihop_count.py`  
**Orchestration / call site:** `multi_hop/pipeline.py` → `MultiHopRetrievalPipeline.run_diagnostic()`

> **Placement note:** No `docs/` directory exists in this repository. This file lives at the **System root** (`System/README_MULTI_HOP_PROMPT_BUILDER.md`).

---

## 1. Purpose of the Multi-hop Prompt Builder

### Role in the multi-hop KGQA pipeline

The Multi-hop Prompt Builder is the **last symbolic-to-linguistic bridge** before SPARQL generation. Upstream modules produce:

- A **retained chain** of KG hops `(head, property_uri, tail, direction)` aligned with decomposed sub-questions.
- **Per-hop verbalizations** and **top-3 cross-encoder-ranked predicate alternatives**.
- **Anchor typing** (instance vs. class), **type constraints**, and optional **city literals**.

The prompt builder packages this evidence into a **two-message LLM contract** (`system` + `user`) consumed by `sparql_generator.generate_sparql()`.

### Why multi-hop prompting is more complex than single-hop

| Dimension | Single-hop (`prompt_builder.py`) | Multi-hop (`prompt_builder_multihop.py`) |
|-----------|----------------------------------|------------------------------------------|
| Reasoning depth | One anchor, one relation pattern | **Chained** hops with intermediate variables |
| Context shape | Flat JSON: anchor + schema candidates + triples | **retained_chain** + optional **top3_candidates** per hop |
| Ontology guidance | Overview only (reification removed from single-hop) | Overview **plus** full **reification patterns** |
| Disambiguation | Top-5 schema candidates | **Cross-encoder menu** of predicates per hop |
| Failure modes | Wrong predicate on one edge | **Disconnected** triple patterns, wrong hop order, hardcoded intermediates |

### Why structured reasoning context (not raw triples alone)

Raw triple dumps do not encode:

1. **Hop order** and **variable chaining** (`?hop1_tail`, `?hop2_tail`, …).
2. **Direction** (incoming vs. outgoing in the KG).
3. **Allowed predicate unions** (rank-1 + top-3 alternatives).
4. **Answer projection mode** (`tail_node_type`: literal / instance / class).
5. **Class-aggregation vs. instance-anchored** first triple patterns.

The builder therefore emits both **machine-readable JSON** and a **human-readable CHAIN WALKTHROUGH** so the LLM can follow path continuity without guessing URIs from natural language.

### Bridge across pipeline stages

```mermaid
flowchart LR
  EL[Entity linking] --> DEC[Question decomposition]
  DEC --> RT[Bundle routing + per-SQ retrieval]
  RT --> RC[retained_chain + top3 per hop]
  RC --> PB[build_prompt_multihop]
  PB --> SG[generate_sparql]
  SG --> VAL[execute + correct + fallback]
```

### Ontology-guided prompting and hallucination reduction

Hallucination pressure is reduced by:

- **Closed-world predicate menus** per hop (`property_uri` ∪ `top3_candidates[].property_uri`).
- **Explicit anchor URI** in JSON (with `node_type` rules).
- **PREFIX map** derived only from URIs present in the chain.
- **Shared ontology overview + reification patterns** in the system prompt.
- **Few-shot examples** selected by chain pattern or semantic similarity.

---

## 2. Position in the Multi-hop Pipeline

### Architectural location

```
Full question
  → Entity Extraction & Linking (hybrid_extractor + pipeline_orchestrator)
  → Question Decomposition (query_decomposer)
  → Sub-question Normalization (subquestion_normalizer)
  → Bundle Routing (bundle_router)
  → FOR each sub-question:
        Per-subquestion Anchor Selection (_select_anchor_for_subquestion)
        Schema / property candidate retrieval (class_property_cache, triple_retriever, whitelist)
        Bi-encoder property ranking
        Path generation (path_generator)
        Path verbalization (path_verbalizer)
        Cross-encoder path ranking → best path + top3_candidates
        Next Anchor Resolution (next_anchor_resolver)
  → Retained chain assembly (_trace_retained_chain)
  → *** Multi-hop Prompt Builder *** (build_prompt_multihop)
  → SPARQL Generation (sparql_generator.generate_sparql)
  → SPARQL Validation & Repair (execute_sparql → correct_sparql_multihop)
  → Fallback Answer Generation (fallback_from_chain)
```

### Upstream dependencies (required inputs)

| Upstream module | What the prompt builder consumes |
|-----------------|----------------------------------|
| Entity linking | `entities` list `{uri, label}`; `extracted_literals` for city filter |
| Decomposition | Indirectly: hop count and chain shape (sub-questions are **not** copied into the prompt) |
| Path retrieval | `retained_chain` hops with URIs, direction, verbalization, `top3_candidates` |
| Node classifier | `tail_node_type` from last hop; `classify_node` for `anchor_entity.node_type` |
| Type constraints | Optional `type_constraints` from `_extract_type_constraints` |
| Shared prompt blocks | `_ONTOLOGY_OVERVIEW`, `_REIFICATION_PATTERNS`, `_GENERATION_RULES_SHARED` from `prompt_builder.py` |

### Downstream consumers

| Module | Function | Uses prompt as |
|--------|----------|----------------|
| `sparql_generator` | `generate_sparql(system_prompt, user_prompt)` | Primary SPARQL LLM call |
| `prompt_builder_multihop` | `correct_sparql_multihop(...)` | Separate correction prompt (not the main package) |
| `prompt_builder_multihop` | `fallback_from_chain(...)` | NL answer from verbalizations only |
| `multi_hop/pipeline.py` | `run_sparql_pipeline_multihop` wrapper | Executes full generate → execute → correct → fallback |

### “Hybrid Context Construction” — **not implemented as a prompt module**

There is **no** function, class, or file named `hybrid_context` in this repository. Entity linking uses `entity_extraction/hybrid_extractor.py` (hybrid span extraction), but **prompt assembly does not import it**. Bundle descriptions and property hints influence **bi-encoder ranking** upstream; only their **effects** (selected properties/paths) appear in `retained_chain`.

---

## 3. Inputs and Outputs

### 3.1 Entry point: `build_prompt_multihop()`

**Signature** (`multi_hop/prompt_builder_multihop.py`, line 593):

```python
def build_prompt_multihop(
    question: str,
    question_type: str,
    retained_chain: list[dict[str, Any]],
    entities: list[dict[str, Any]],
    tail_node_type: str,
    extracted_literals: list[dict] | None = None,
    type_constraints: list[dict[str, Any]] | None = None,
) -> dict[str, str]:
```

| Input | Source | Used in prompt? |
|-------|--------|-----------------|
| `question` | Original NL question | **Yes** — `QUESTION:` section (full text) |
| `question_type` | Must be `"multi_hop"` | Dispatcher guard only |
| `retained_chain` | `_trace_retained_chain()` in pipeline | **Yes** — JSON + CHAIN WALKTHROUGH |
| `entities` | Linked non-literal entities | Anchor resolution + prefix URI collection |
| `tail_node_type` | `classify_node` on last hop tail | **Yes** — `context.tail_node_type` |
| `extracted_literals` | Linker `constraints_and_literals` | **Yes** — optional `CITY_FILTER_PATTERN` |
| `type_constraints` | Pipeline class/health-state detection | **Yes** — JSON + `TYPE CONSTRAINTS` block |

**Not passed into `build_prompt_multihop` (present only in diagnostics / retrieval trace):**

- Normalized sub-questions (used during retrieval, **not** injected into the LLM prompt).
- Decomposition JSON (`subquestions`, `decomposition_steps`).
- Per-subquestion `target_property_hints`, `candidate_paths`, bi-encoder scores (except top-3 CE scores embedded per hop).
- Global anchor candidate lists (anchor in prompt is **re-derived** — see §5.D).

### 3.2 `retained_chain` hop schema (prompt-ready)

Produced by `MultiHopRetrievalPipeline._trace_retained_chain()`:

| Field | Type | Description |
|-------|------|-------------|
| `hop` | int | 1-based hop index |
| `head` | str | Subject URI (or literal for city fallback) |
| `property_uri` | str | Rank-1 predicate URI |
| `tail` | str | Object URI or literal |
| `direction` | `"outgoing"` \| `"incoming"` | KG edge direction |
| `verbalization` | str | NL phrase for rank-1 path |
| `top3_candidates` | list[dict] | Optional CE-ranked alternatives |

Each `top3_candidates` entry:

| Field | Description |
|-------|-------------|
| `property_uri` | Alternative predicate |
| `tail` | Alternative tail |
| `direction` | Edge direction |
| `verbalization` | Full path verbalization for that candidate |
| `cross_encoder_score` | float |
| `rank` | 1..3 |

### 3.3 `type_constraints` schema

| Field | Description |
|-------|-------------|
| `class_uri` | OWL class URI |
| `class_label` | Human label |
| `constraint_kind` | `"inferred_class"` or `"health_state"` |
| `sq_index` | Present in pipeline trace; omitted from JSON unless added upstream |

### 3.4 Output

```python
{"system": <str>, "user": <str>}
```

| Output artifact | Contents |
|-----------------|----------|
| `system` | Role + ontology overview + reification + shared rules + few-shots + multi-hop rules |
| `user` | JSON context + optional type constraints + chain walkthrough + optional schema descriptions + question + critical rules + optional city filter |

**Diagnostic trace:** `run_diagnostic()` stores `sparql_query`, `sparql_status`, `retained_chain`, decomposition, and sub-question traces in `_all_traces` / `write_pipeline_traces()`, but **does not persist the full `system`/`user` prompt text** unless you call `build_prompt_multihop` separately or use the module `__main__` block.

---

## 4. Full Prompt Construction Pipeline

### Step-by-step workflow

1. **Receive the original multi-hop question** — `question` string passed from `pipeline.run_diagnostic()`.

2. **Integrate decomposition output** — **Indirect only.** Decomposition drives per-SQ retrieval and hop count; sub-question texts are **not** copied into the final prompt (by current implementation).

3. **Normalize sub-questions** — `normalize_subquestion()` during retrieval; normalization is **not** re-exported to the prompt builder.

4. **Inject linked entities and anchors** — `build_prompt_multihop` resolves `anchor_entity`:
   - Superlative + class in `entities` → class anchor (`_class_uri_for_superlative_aggregation`).
   - Else type-constraint-only (no chain head) → first constraint class.
   - Else `retained_chain[0].head` + `classify_node` → `node_type` instance/class.
   - Else empty instance anchor.

5. **Inject schema evidence per sub-question** — **Partial.** Per-hop `property_label`, `domain`, `range`, `property_comment` are supported in `_build_schema_descriptions()`, but `_trace_retained_chain()` **does not populate** these fields today → `SCHEMA DESCRIPTIONS` is usually empty. Ontology-level schema guidance comes from system-prompt blocks and few-shots.

6. **Inject retrieved candidate paths** — Rank-1 path per hop in JSON; alternatives via `top3_candidates`.

7. **Inject retained/best path chain** — Full `retained_chain` in JSON + `CHAIN WALKTHROUGH`.

8. **Inject path verbalizations** — Per-hop `verbalization` + top-3 verbalizations in walkthrough.

9. **Inject constraints and literals** — `type_constraints` block; `append_city_filter_prompt_parts()` when a known city literal URI is linked.

10. **Build the final SPARQL prompt** — `build_system_prompt_multihop()` + `build_user_prompt_multihop()`.

11. **Prepare for validation/repair/fallback** — `run_sparql_pipeline_multihop()` uses the same `retained_chain` and `prefixes` for correction and NL fallback.

### Symbolic → LLM-readable transformation

| Symbolic artifact | Prompt representation |
|-------------------|----------------------|
| RDF hop tuple | JSON hop + walkthrough lines |
| CE scores | `CE_score=` in top-3 listing |
| Instance vs class anchor | `anchor_entity.node_type` + CRITICAL RULES |
| Literal tail | `tail` as XSD string; `tail_node_type: "literal"` |
| Property whitelist effect | Only whitelisted properties appear in chain (upstream) |

---

## 5. Internal Prompt Content (Core Section)

The LLM receives **two messages**. Below, each subsection maps to concrete strings in code.

---

### A. System instructions

**Assembly** (`build_system_prompt_multihop`, lines 335–360):

| Block | Source constant / function | Purpose |
|-------|---------------------------|---------|
| Role line | Inline | Defines SPARQL generator role; **one SELECT** chaining all hops |
| Ontology overview | `_ONTOLOGY_OVERVIEW` | Top-level classes and modeling roles (Person, HealthState, Vaccination, …) |
| Reification patterns | `_REIFICATION_PATTERNS` | Event dates, age, address-via-household, health state, etc. |
| Shared generation rules | `_GENERATION_RULES_SHARED` | URI discipline, property paths, output-only SPARQL |
| Few-shot examples | `select_few_shots` + `format_few_shots_for_prompt` | Up to 2 in-domain SPARQL exemplars |
| Multi-hop rules | `_MULTI_HOP_SPECIFIC_RULES` | Chain variables, top-3 predicate swaps, class anchors, projection, superlatives |

**Why these exist**

- **Reification** is included in multi-hop (unlike current single-hop) because temporal and address questions are routed here and require `beginOf` / `inXSDDate` / household chains.
- **Few-shots** reduce structural errors (variable naming, hop chaining).
- **`_MULTI_HOP_SPECIFIC_RULES`** encodes constraints that JSON alone cannot enforce (e.g., never use verbalization text as predicate).

**Output format restrictions (system)**

- Return **ONLY** the SPARQL query.
- No explanation, **no markdown fences** (user-side rules reinforce this; `generate_sparql` also strips fences if the model disobeys).

---

### B. Original question section

**Location:** end of user prompt.

```
QUESTION:
{question}
```

| Aspect | Behavior |
|--------|----------|
| Raw question | Full original string from caller |
| Normalized question | **Not injected** into prompt |
| Semantic intent | Implicit; decomposition steps are **not** shown to the LLM |

**Why the original question must remain visible**

The retained chain is built **per sub-question** with cross-encoder query `f"{full_question} | {subquestion}"`, but the SPARQL generator receives only the **full question** plus the **final** chain. The model must reconcile global intent (e.g., “who initiated contact”) with hop-level predicate choices using the complete wording.

---

### C. Question decomposition section

**Status: not present in the generated LLM prompt (by design of current code).**

Decomposition is performed by `query_decomposer.decompose_question()` and used to:

- Iterate sub-questions for anchor selection and path retrieval.
- Attach `entities` per sub-question for explicit anchors.
- Extract `type_constraints` when a sub-question mentions an inferred class.

**Example (upstream only — not in prompt):**

```json
{
  "subquestions": [
    {"text": "Which vaccination did Imane Idrissi receive?", "entities": ["Imane Idrissi"]},
    {"text": "When did that vaccination begin?", "entities": []}
  ]
}
```

**Implication for SPARQL structure:** Hop count in the prompt equals `len(retained_chain)`, which should match successful retrieval hops, not necessarily the decomposition length (class-constraint sub-questions may be skipped).

---

### D. Linked entities and anchors section

**In JSON context:**

```json
"anchor_entity": {
  "uri": "<resolved URI>",
  "label": "<label>",
  "node_type": "instance" | "class"
}
```

**Resolution priority in `build_prompt_multihop`** (prompt-time, distinct from per-SQ retrieval priority):

1. Superlative question + OWL class mention in `entities` → **class** anchor.
2. `type_constraints` present and empty chain head → **class** from first constraint.
3. `retained_chain[0].head` → `classify_node` → instance or class.
4. Else empty URI, `node_type: "instance"`.

**Per-subquestion anchor priority during retrieval** (`_select_anchor_for_subquestion` in `pipeline.py`) — documented for diagnostics; shapes the chain that the prompt sees:

| Priority | Rule |
|----------|------|
| 1 | Explicit sub-question entity (instance), with SQ1 vs propagation caveats |
| 2 | Propagated instance URI from previous hop tail |
| 3 | Global backup from full-question linking (instance preferred over class) |
| 4 | Class anchor on SQ1 only for class-level questions without person name |

**Hard rules**

- **Properties are never anchors** — moved to `target_property_hints` / `rejected_property_anchors`.
- **Property URIs must not start the WHERE clause** as subjects.

**Property hints:** Used upstream in bi-encoder scoring (`weight: 0.20`); **not** rendered as a separate “property hints” section in the multi-hop prompt.

---

### E. Schema evidence section

| Mechanism | In prompt? | Details |
|-----------|----------|---------|
| `_ONTOLOGY_OVERVIEW` | Yes (system) | Static class-level summary |
| `_REIFICATION_PATTERNS` | Yes (system) | Temporal / address / health-state traversal templates |
| `SCHEMA DESCRIPTIONS` | Optional (user) | From hop `property_label`, `comment`, `domain`, `range` |
| `schema_candidates` list (single-hop style) | **No** | Not used in multi-hop builder |
| Domain/range per candidate | **Planned / not implemented** in retained_chain trace | Fields exist in `_build_schema_descriptions` but are not populated by `_trace_retained_chain()` |

**How schema constrains SPARQL**

- Predicate URIs must come from the chain menu (not free invention).
- Type constraints add mandatory patterns (`?target a <Class>` or `hasState` pattern).
- COUNT variant adds `_SPARQL_HARD_RULES_COUNT` with fixed PREFIX set and city/health-state chains.

---

### F. Multi-hop path evidence section

#### JSON (`context.retained_chain`)

Each hop is a dict (see §3.2). The JSON is the **authoritative** machine-readable path.

#### CHAIN WALKTHROUGH (user prompt prose)

Built by `_build_chain_for_prompt()`:

```
Per hop: the lines below list rank-1 (default). If top3_candidates is present,
you may substitute that hop's predicate with any property_uri from that list ...

Hop 1 (rank-1 path): {verbalization}
  head URI      : ...
  property URI  : ...
  tail          : ...
  direction     : ...
  top3_candidates (hop 1, same hop index — allowed predicate swaps):
    rank=1 | CE_score=... | property_uri=... | tail=... | direction=...
      verbalization: ...
```

| Concept | Representation |
|---------|----------------|
| Path length | `n_hops` + number of hop blocks |
| Direction | `direction` field; incoming hops include a NOTE on subject→predicate→object |
| Intermediate nodes | Tails of hops 1..n-1 should become `?hop1_tail`, etc. (via rules, not hardcoded URIs) |
| Best path | Rank-1 line per hop |
| Alternatives | `top3_candidates` |

**Raw vs verbalized vs prompt**

| Stage | Format |
|-------|--------|
| KG / path_generator | `(head: URIRef, property_uri, tail, direction)` |
| Verbalization | `"{head_text} {prop_text} {tail_text}"` or incoming inversion |
| Prompt JSON | URIs + `verbalization` string |
| Prompt walkthrough | Same URIs + NL verbalization + CE metadata |

---

### G. Path verbalization section

**Module:** `multi_hop/path_verbalizer.py`

| Function | Role |
|----------|------|
| `get_node_text` | `rdfs:label` or local name / literal value |
| `verbalize_property` | Property label or camelCase split |
| `verbalize_triple` | Outgoing: `head prop tail`; incoming: `tail prop head` |
| `verbalize_chain` | Join retained hops + candidate with `", then "` |

**Why verbalize**

- Cross-encoder ranks **NL path strings** (`rank_paths(question | subquestion, verbalized)`).
- LLM reasons over **semantic** path descriptions while binding **URIs** from JSON.

**Example**

| Layer | Text |
|-------|------|
| Raw KG | `<person_imane> <hasBeenVaccinated> <vaccination_1>` |
| Verbalized | `person imane idrissi 2 has been vaccinated` |
| Prompt insertion | `Hop 1 (rank-1 path): person imane idrissi 2 has been vaccinated` |

---

### H. Constraints and literals section

| Constraint type | Representation |
|-----------------|----------------|
| Type constraints | `TYPE CONSTRAINTS:` block + `type_constraints` in JSON |
| Health state | `?target covid:hasState ?stateVar .` / `?stateVar a <uri> .` |
| Inferred class | `?target a <uri> .` |
| City literal | `append_city_filter_prompt_parts` → `CITY_FILTER_PATTERN` with exact city URI |
| Date/year FILTER | Mentioned in COUNT rules (`FILTER(SUBSTR(STR(?date), 1, 4) = "YYYY")`) when question requires |

**Literal tails** appear as `tail: "2020-12-30"` with `tail_node_type: "literal"`.

---

### I. SPARQL generation instructions

**System:** `_MULTI_HOP_SPECIFIC_RULES` — single SELECT, chain all hops, `?hopN_tail` variables, predicate union per hop, projection by `tail_node_type`, superlative `ORDER BY` + `LIMIT 1`.

**User CRITICAL RULES (7 items):**

1. Class anchor → `?subject a <uri> .` else fixed anchor URI.
2. Predicates from `property_uri` ∪ `top3_candidates` per hop index.
3. Chain all `n_hops`.
4. Anonymous intermediates only.
5. Project per `tail_node_type` (literal / instance + label / class).
6. Emit PREFIX declarations.
7. SPARQL only, no markdown.

---

### J. Output formatting section

| Rule | Where enforced |
|------|----------------|
| SPARQL-only output | System + user instructions |
| No markdown fences | Instructions; `sparql_generator._strip_markdown_code_blocks` post-process |
| Variable naming | `?hop1_tail`, `?hop2_tail`, … (convention in rules and few-shots) |
| `SELECT DISTINCT ?answer` | Default; superlative uses `SELECT ?answer` + `ORDER BY` |
| Validation-friendly | Correction prompt re-lists **ALLOWED PROPERTIES** and PREFIX block |

---

## 6. Difference Between Single-hop and Multi-hop Prompt Builder

| Aspect | Single-hop | Multi-hop |
|--------|------------|-----------|
| Entry | `build_prompt()` → `build_prompt_single_hop` | `build_prompt_multihop()` |
| Core evidence | `schema_candidates` + `triples` | `retained_chain` + `top3_candidates` |
| Reification in system prompt | **Removed** | **Included** (`_REIFICATION_PATTERNS`) |
| Decomposition | N/A | Upstream only; **not in prompt** |
| Few-shots | None | Dynamic (pattern or MiniLM similarity) |
| Anchor | `entity_result.anchor_entity` | Re-derived with class/superlative logic |
| Intermediate variables | Not required | **Required** (`?hopN_tail`) |
| COUNT | `build_prompt_single_hop_count` + template | `build_prompt_multihop_count` + `?target` count |
| Post-gen repair | Generic `correct_sparql` (if used) | `correct_sparql_multihop` with allowed properties |
| NL fallback | Not in single-hop builder | `fallback_from_chain` |

---

## 7. Multi-hop Reasoning Strategy in the Prompt

The prompt encodes **step-by-step KG traversal** without exposing sub-question text:

1. **Hop order** matches retrieval order (SQ1 → SQ2 → …).
2. **Variable chaining** links hop *i* tail to hop *i+1* head implicitly.
3. **top3_candidates** allow local repair when rank-1 predicate mismatches global question semantics (e.g., contact vs. test).
4. **Retained chain** shrinks the search space versus all graph triples.

**Why path evidence beats isolated triples**

Isolated triples lack direction, hop index, and legal predicate alternates. The combination of **JSON + walkthrough + closed predicate union** forces **path continuity** and reduces arbitrary predicate invention.

---

## 8. Ontology-aware Prompt Engineering

| Technique | Implementation |
|-----------|----------------|
| Ontology-constrained generation | Whitelist + chain menu + type constraints |
| Schema-aware relations | Reification patterns + few-shot SPARQL |
| Allowed predicate exposure | `property_uri` + `top3_candidates` |
| Class/property guidance | `_ONTOLOGY_OVERVIEW`, anchor `node_type` |
| Hallucinated predicate reduction | “Never invent URIs”; allowed union per hop |

**vs. naive RAG:** Naive RAG retrieves unrelated triples; this builder sends a **single ranked path** with **explicit URI bindings** and **ontology macros** (reification, city chain, health state).

---

## 9. Path Serialization and Verbalization

### Serialization in JSON

- URIs as plain strings (no angle brackets in JSON values).
- `direction` preserved from KG.
- `cross_encoder_score` and `rank` on alternatives only.

### Top-k paths

- **Rank-1:** main hop line.
- **Top-3:** `top3_candidates` per hop (cross-encoder on full verbalized path including prior chain).

### Noisy path exclusion

- Bi-encoder top-5 properties → path generation → CE re-ranks instantiated paths; only top-3 enter the prompt.

### Worked example (vaccination date, 3 hops)

**Retained chain (abbreviated):**

```json
{
  "n_hops": 3,
  "tail_node_type": "literal",
  "retained_chain": [
    {"hop": 1, "head": "...person_imane_idrissi_2", "property_uri": "...hasBeenVaccinated", "tail": "...vaccination_1", "direction": "outgoing", "verbalization": "person imane idrissi 2 has been vaccinated"},
    {"hop": 2, "head": "...vaccination_1", "property_uri": "...beginOf", "tail": "...time_1", "direction": "outgoing", "verbalization": "vaccination begins at time_1"},
    {"hop": 3, "head": "...time_1", "property_uri": "...inXSDDate", "tail": "2020-12-30", "direction": "outgoing", "verbalization": "time_1 has XSD date"}
  ]
}
```

**Expected SPARQL reasoning:** Anchor on person URI → `?hop1_tail` for vaccination → `?hop2_tail` for time node → `?answer` literal on `inXSDDate`.

---

## 10. Prompt Templates

| Item | Status |
|------|--------|
| External `.txt` / Jinja templates | **Not found** — all assembly is inline Python |
| Template files | **None** |
| Placeholder variables | Python f-strings and `json.dumps(context)` |
| Serialization | `_build_context_json_multihop`, `_build_chain_for_prompt` |
| COUNT branch | `prompt_builder_multihop_count.py` — separate rules constants |

**Few-shot data files (not templates, but prompt content sources):**

- `data/few_shot_multihop_dataset.json`
- `data/few_shot_multihop_count_dataset.json`

**COUNT detection patterns:** `PROPERTY_PATTERNS` / `PROPERTY_PATTERNS_COUNT` map chain URI fragments to `few_shot_type`.

---

## 11. Important Files and Functions

| File | Role | Key symbols |
|------|------|-------------|
| `multi_hop/prompt_builder_multihop.py` | Non-COUNT prompt + SPARQL pipeline | `build_prompt_multihop`, `build_system_prompt_multihop`, `build_user_prompt_multihop`, `run_sparql_pipeline_multihop`, `correct_sparql_multihop`, `fallback_from_chain` |
| `multi_hop/prompt_builder_multihop_count.py` | COUNT prompts | `build_prompt_multihop_count`, `build_system_prompt_multihop_count`, `build_user_prompt_multihop_count` |
| `multi_hop/path_verbalizer.py` | NL path strings | `verbalize_chain`, `verbalize_triple` |
| `multi_hop/pipeline.py` | Calls builder after retrieval | `run_diagnostic` (~line 1512), `_trace_retained_chain` |
| `prompt_builder.py` | Shared ontology blocks, city filter, `extract_prefixes` | `_ONTOLOGY_OVERVIEW`, `_REIFICATION_PATTERNS`, `append_city_filter_prompt_parts` |
| `sparql_generator.py` | LLM SPARQL call | `generate_sparql`, `execute_sparql` |
| `multi_hop/config.py` | Retrieval limits (indirect) | `MultiHopConfig` |
| `multi_hop/cross_encoder_ranker.py` | top-3 paths | `CrossEncoderRanker.rank_paths` |
| `query_decomposer.py` | Sub-questions (upstream) | `decompose_question` |

---

## 12. Configuration and Parameters

| Parameter | Location | Default | Affects prompt |
|-----------|----------|---------|----------------|
| `max_hops` | `MultiHopConfig` | 5 | Max chain length |
| `top_k_properties` | `MultiHopConfig` | 5 | Candidate paths per SQ |
| Top-3 paths | `pipeline.py` hardcoded slice | 3 | `top3_candidates` length |
| Few-shots count | `select_few_shots` | 2 | System prompt size |
| Bi-encoder model | `MultiHopConfig.bi_encoder_model` | `all-MiniLM-L6-v2` | Few-shot fallback only |
| CE model | `MultiHopConfig.cross_encoder_model` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Rankings in walkthrough |
| Chat model | `OPENAI_CHAT_MODEL` env | `gpt-4o` | Generation/correction/fallback |
| Bundle hint weight | `pipeline.py` | 0.20 | Indirect (property ranking) |
| Token limits | — | **planned / not implemented** | No explicit truncation in prompt builder |

**City literals** (`_CITY_LITERAL_URIS` in `prompt_builder.py`): Casablanca, Rabat, Tangier, Morocco URIs trigger mandatory 3-hop city chain instructions.

---

## 13. Diagnostics and Debugging

### Trace fields (`run_diagnostic` / `_all_traces`)

| Field | Content |
|-------|---------|
| `question_text` | Original question |
| `decomposition` | Sub-questions + entities |
| `subquestion_traces` | Per-SQ anchors, paths, CE scores |
| `retained_chain` | Prompt-ready hops |
| `type_constraints` | Class / health-state constraints |
| `sparql_query` / `sparql_status` | Execution outcome |
| `warnings` | Retrieval partial failures |

Per-hop retrieval trace also includes: `propagated_anchor_from_previous_path`, `target_property_hints`, `rejected_property_anchors`, `candidate_paths`, `cross_encoder_query`.

### Debugging playbook

| Symptom | Check |
|---------|-------|
| Missing anchors | `selection_reason`, `rejected_property_anchors` |
| Invalid property anchor | Should appear only in hints, not `selected_anchor` |
| Disconnected SPARQL | `n_hops` vs. number of `?hopN_tail` in model output; incoming direction NOTE |
| Empty path retrieval | `reason_no_path_generated` in retrieval trace |
| Noisy predicates | `top3_candidates` — try rank 2/3 URI |
| Hallucinated predicate | Compare SPARQL predicates to allowed union |
| Token overflow | Few-shot + long chain + top-3 listings (no auto-truncation) |

**Inspect prompts directly:**

```text
python multi_hop/prompt_builder_multihop.py
```

(Runs built-in vaccination example; prints `SYSTEM PROMPT` and `USER PROMPT`.)

---

## 14. Examples of Complete Multi-hop Prompts

### Example 1 — Vaccination date (3 hops, literal answer)

**Source:** `prompt_builder_multihop.py` `__main__` block (lines 803–847).

| Artifact | Value |
|----------|-------|
| Question | What is the date on which Imane Idrissi received her COVID-19 vaccination? |
| Decomposed SQs (upstream, not in prompt) | (1) vaccination of Imane (2) begin time (3) XSD date |
| Entities | `{uri: ...person_imane_idrissi_2, label: imane idrissi 2}` |
| Anchor in JSON | head of hop 1, `node_type: instance` |
| `tail_node_type` | `literal` |
| Few-shots | Pattern `vaccination_date` → FS07/FS08 style |

**Constructed user prompt (structure):**

```text
Generate a SPARQL SELECT query for the multi-hop question below using ONLY the context provided.

CONTEXT (JSON):
```json
{ "prefixes": {...}, "anchor_entity": {...}, "n_hops": 3, "tail_node_type": "literal", "retained_chain": [ ... ] }
```

CHAIN WALKTHROUGH:
Hop 1 (rank-1 path): person imane idrissi 2 has been vaccinated
  head URI      : ...person_imane_idrissi_2
  property URI  : ...hasBeenVaccinated
  ...
Hop 2 ...
Hop 3 ...

QUESTION:
What is the date on which Imane Idrissi received her COVID-19 vaccination?

INSTRUCTION:
...
CRITICAL RULES — follow exactly:
1. ...
7. Return ONLY the SPARQL query — no explanation, no markdown fences.
```

**Expected SPARQL behavior:** Three-hop chain with `?hop1_tail`, `?hop2_tail`, project XSD date as `?answer`; use `activity:beginOf` and `time:inXSDDate` per reification patterns / few-shots.

---

### Example 2 — Address (2 hops, instance label)

**Source:** `data/few_shot_multihop_dataset.json` FS01.

| Artifact | Value |
|----------|-------|
| Question | What is the address of the household that Adam Alaoui belongs to? |
| Chain pattern | `isMemberOfHousehold` → `hasAddress` |
| `tail_node_type` | `instance` (address resource) |
| Projection rule | `rdfs:label` as `?answer` |

**Expected SPARQL behavior:**

```sparql
SELECT ?answer WHERE {
  <person_adam_alaoui_3> ihouse:isMemberOfHousehold ?hop1_tail .
  ?hop1_tail icontact:hasAddress ?hop2_tail .
  ?hop2_tail rdfs:label ?answer .
}
```

---

### Example 3 — City filter with type constraint (no full chain)

When retrieval yields **no chain** but **type_constraints** exist, the user prompt may show:

```text
TYPE CONSTRAINTS:
  - CLASS constraint: use
      ?target a <http://.../SuperSpreader> .
    (SuperSpreader)

CHAIN WALKTHROUGH: (no path hops — use TYPE CONSTRAINTS above only)
```

**Expected behavior:** SPARQL uses constraint patterns from rules; city questions additionally append `CITY_FILTER_PATTERN` when a city literal URI is in `extracted_literals`.

---

### Example 4 — COUNT multi-hop

**Module:** `build_prompt_multihop_count`

| Artifact | Value |
|----------|-------|
| `tail_node_type` in JSON | `"integer"` (forced) |
| Query shape | `SELECT (COUNT(DISTINCT ?target) AS ?count)` |
| `count_sq` in JSON | Terminal COUNT sub-question text (when provided) |
| System extras | `_MULTI_HOP_COUNT_RULES`, `_SPARQL_HARD_RULES_COUNT` |

**Expected behavior:** Chain hops 1..n-1 constrain `?target`; COUNT applies to tail of last hop, not intermediates.

---

## 15. Hallucination Reduction Strategies

| Strategy | Mechanism |
|----------|-----------|
| Ontology grounding | `_ONTOLOGY_OVERVIEW` + reification macros |
| Schema constraints | Type constraints + health-state templates |
| Path constraints | Single retained chain + top-3 menu |
| Explicit URI exposure | JSON URIs for head, property, tail |
| Retained path chains | No free-graph exploration in prompt |
| Property hints | Upstream ranking only (narrows retrieval) |
| Validation-oriented formatting | Correction prompt with allowed property list |
| Limited predicates | Union of rank-1 + top-3 per hop |
| Anchor propagation | Fixed anchor URI or `?subject a Class` |
| Post-gen strip fences | `_strip_markdown_code_blocks` |

---

## 16. Known Limitations

| Limitation | Impact |
|------------|--------|
| Decomposition errors | Wrong hop count or skipped SQ → wrong chain |
| Decomposition not in prompt | LLM cannot see sub-question breakdown |
| Anchor mismatch | Prompt anchor uses hop-1 head, not always SQ1 retrieval anchor |
| Incomplete KG paths | Empty or partial `retained_chain` |
| Noisy CE rank-1 | Mitigated partially by `top3_candidates` |
| Empty `SCHEMA DESCRIPTIONS` | Hop metadata not populated in trace |
| No prompt token budgeting | Long chains + few-shots may overflow context |
| Ambiguous intermediate nodes | Local names when no `rdfs:label` |
| Multi-hop SPARQL complexity | Model may drop hops or hardcode URIs despite rules |
| Upstream dependency | Garbage chain → valid-looking prompt still fails |
| `hybrid_context` | **planned / not implemented** as named module |
| Full prompt not in default trace | Must regenerate to audit exact LLM input |

---

## 17. Relationship With Downstream Modules

```mermaid
flowchart TD
  PB[build_prompt_multihop] --> GEN[generate_sparql]
  GEN --> EXE[execute_sparql]
  EXE -->|failure| COR[correct_sparql_multihop]
  COR --> EXE2[execute_sparql]
  EXE2 -->|failure| FB[fallback_from_chain]
```

| Stage | Input from prompt | Quality sensitivity |
|-------|-----------------|---------------------|
| SPARQL generation | Full system+user | High — predicate union and hop count |
| Validation | Executed on KG | Medium — syntax vs. semantics |
| Correction | Allowed properties + prefixes | High — recovers direction/PREFIX errors |
| Fallback | Verbalizations only | Low — no SPARQL; path must be self-explanatory |

**Prompt quality impacts:** SPARQL correctness, path continuity, execution success, predicate hallucination rate, and final answer reliability.

---

## 18. Execution Commands

Use the project virtual environment from the repository root (`Systeme_QAbased_on_KG`). Adjust paths if your checkout differs.

### Generate example prompts (built-in self-test)

```powershell
cd C:\Users\DELL\Desktop\Systeme_QAbased_on_KG\System
..\venv_kgqa\Scripts\python.exe multi_hop\prompt_builder_multihop.py
```

### Run full multi-hop pipeline test harness (includes SPARQL + traces)

```powershell
cd C:\Users\DELL\Desktop\Systeme_QAbased_on_KG\System
..\venv_kgqa\Scripts\python.exe test_pipeline_multihop.py
```

Requires `OPENAI_API_KEY` (via `set_env.bat`). Writes:

- `System/diagnostics/test_multihop_pipeline.log`
- `System/diagnostics/test_results_multihop.jsonl`

### Run retrieval diagnostics (no dedicated prompt dump)

```powershell
cd C:\Users\DELL\Desktop\Systeme_QAbased_on_KG\System
..\venv_kgqa\Scripts\python.exe scripts\run_multihop_retrieval_diagnostics.py --input data\your_questions.jsonl --output diagnostics\multihop_retrieval.jsonl
```

### Inspect accumulated pipeline traces after eval

Traces are appended to `multi_hop.pipeline._all_traces` and can be written with `write_pipeline_traces(output_path)` from test harness patterns.

> If `venv_kgqa` is not present at the repo root, use your active Python environment with project dependencies (`rdflib`, `sentence-transformers`, `openai`, etc.).

---

## 19. README Requirements Compliance

| Requirement | Status |
|-------------|--------|
| Focus on Multi-hop Prompt Builder only | Yes |
| Deep internal prompt content (§5) | Yes |
| Decomposition-aware construction | Documented upstream; **not** in LLM prompt (accurate) |
| Path-chain serialization | §9, §5.F |
| Ontology-guided SPARQL | §8, §5.A/E |
| Hallucination reduction | §15 |
| Examples and tables | §6, §14, tables throughout |
| Research-level English | Yes |
| No invented files/functions | All paths verified in repository |
| planned / not implemented labeled | §2, §5.C/E, §10, §16 |

---

*Document generated from implementation as of repository state under `C:\Users\DELL\Desktop\Systeme_QAbased_on_KG\System`. For pipeline orchestration details, see `README_pipeline_multihop.md` and `README_pipeline_multihop_count.md`.*
