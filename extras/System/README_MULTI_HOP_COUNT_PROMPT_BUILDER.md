# Multi-hop COUNT Prompt Builder — Technical Reference

Research-level documentation for the **Multi-hop COUNT Prompt Builder** in the ontology-guided KGQA system (`Systeme_QAbased_on_KG`). This document covers **only** prompt construction for **multi-hop counting** questions: internal prompt content, COUNT-specific SPARQL shape, and how retrieval evidence differs from the terminal COUNT sub-question.

**Implementation:** `multi_hop/prompt_builder_multihop_count.py`  
**Orchestration:** `multi_hop/pipeline_count.py` → `MultiHopCountPipeline.run_diagnostic()`  
**Companion (non-COUNT prompts):** `README_MULTI_HOP_PROMPT_BUILDER.md`  
**Companion (full COUNT pipeline):** `README_pipeline_multihop_count.md`

> **Placement:** No `docs/` folder exists; this file is at `System/README_MULTI_HOP_COUNT_PROMPT_BUILDER.md`.

---

## 1. Purpose of the Multi-hop COUNT Prompt Builder

### Role

COUNT multi-hop questions ask **how many** entities satisfy a constraint after one or more KG traversal hops (e.g., persons in a city, infected persons in Casablanca, vaccinated persons in a year). The prompt builder:

1. Receives a **retained chain** built from sub-questions **SQ1 … SQ_{n−1}** only (the terminal COUNT step is **not** a retrieval hop).
2. Optionally receives **type constraints** (inferred classes, health states) when class sub-questions were skipped during retrieval.
3. Emits a **system + user** prompt that forces  
   `SELECT (COUNT(DISTINCT ?target) AS ?count) WHERE { ... }`  
   with chained hops and ontology-safe patterns.

### Why COUNT prompting differs from non-COUNT multi-hop

| Aspect | Non-COUNT (`prompt_builder_multihop.py`) | COUNT (`prompt_builder_multihop_count.py`) |
|--------|------------------------------------------|--------------------------------------------|
| Query shape | `SELECT ?answer` (value projection) | `SELECT (COUNT(DISTINCT ?target) AS ?count)` |
| Terminal SQ | Retrieved as final hop | **Excluded** from retrieval; passed as `count_sq` hint |
| `tail_node_type` in JSON | `literal` / `instance` / `class` | Always **`"integer"`** (semantic: count result) |
| Counted variable | `?answer` | Always **`?target`** |
| System rules | `_MULTI_HOP_SPECIFIC_RULES` | `_MULTI_HOP_COUNT_RULES` + `_SPARQL_HARD_RULES_COUNT` |
| Few-shots | `few_shot_multihop_dataset.json` | `few_shot_multihop_count_dataset.json` |
| Pattern detection | `PROPERTY_PATTERNS` | `PROPERTY_PATTERNS_COUNT` |
| Post-generation | `run_sparql_pipeline_multihop` (correct + NL fallback) | **`generate_sparql` + `execute_sparql` only** in `pipeline_count.py` |

### Why structured context still matters

The LLM must not invent COUNT semantics from the NL question alone. The prompt supplies:

- **Exact hop URIs** and **top-3 predicate menus** per hop.
- **Hard-coded ontology macros** (city 3-hop chain, health-state via `hasState`).
- **Type constraint SPARQL snippets** when class SQs were not retrieved as paths.
- **Few-shot COUNT queries** with correct `?target` usage.

---

## 2. Position in the Multi-hop COUNT Pipeline

```mermaid
flowchart TB
  Q[COUNT question] --> EL[Entity linking]
  EL --> DC[decompose_question_count]
  DC --> RT[Bundle router]
  RT --> LOOP["Path retrieval SQ1..SQ_n-1 only"]
  LOOP --> TC[type_constraints]
  TC --> PB[build_prompt_multihop_count]
  PB --> GEN[generate_sparql]
  GEN --> EXE[execute_sparql]
  EXE --> INT[Integer count_value]
```

### Interactions

| Stage | Module | Feeds prompt builder |
|-------|--------|----------------------|
| Entity linking | `entity_linking/pipeline_orchestrator.py` | `entities`, `extracted_literals` |
| Decomposition | `query_decomposer_count.decompose_question_count` | Chain length, `count_sq`, type constraints (indirect) |
| Normalization | `subquestion_normalizer` | Normalized SQ texts (retrieval only) |
| Anchors | `pipeline_count._select_anchor_for_subquestion` | Shapes `retained_chain[0].head` |
| Schema / properties | `class_property_cache`, `triple_retriever`, bundles | Properties in chain |
| Paths | `path_generator`, `path_verbalizer`, `cross_encoder_ranker` | `retained_chain`, `top3_candidates`, verbalizations |
| **Prompt build** | **`build_prompt_multihop_count`** | `{"system", "user"}` |
| SPARQL | `sparql_generator.generate_sparql` | Executes LLM output |
| Validation | `execute_sparql` | No automatic repair in COUNT pipeline |

### Upstream / downstream

- **Upstream:** Must provide `retained_chain` **or** `type_constraints` (or both); empty both → `ValueError`.
- **Downstream:** `pipeline_count.py` parses the first integer binding as `final_answer`. On failure: `sparql_status: "failed"`, no correction pass (**by pipeline design**).

---

## 3. Inputs and Outputs

### 3.1 Entry point: `build_prompt_multihop_count()`

```python
def build_prompt_multihop_count(
    question: str,
    retained_chain: list[dict[str, Any]],
    entities: list[dict[str, Any]],
    type_constraints: list[dict[str, Any]] | None = None,
    count_sq: str | None = None,
    extracted_literals: list[dict] | None = None,
) -> dict[str, str]:
```

| Input | Description | In prompt? |
|-------|-------------|------------|
| `question` | Full original COUNT question | **Yes** — `QUESTION:` |
| `retained_chain` | Hops from SQ1…SQ_{n−1} | **Yes** — JSON + walkthrough |
| `entities` | Linked instance/class entities | Anchor resolution |
| `type_constraints` | Class / health-state constraints | **Yes** — JSON + `TYPE CONSTRAINTS` |
| `count_sq` | Text of terminal COUNT sub-question | **Yes** — JSON field `count_sq` only |
| `extracted_literals` | City literals from linker | **Yes** — `CITY_FILTER_PATTERN` when applicable |

**Not injected into the LLM prompt**

- Full decomposition list (except `count_sq` string in JSON).
- Intermediate sub-question texts (except as reflected in chain).
- Bundle objects / `expected_property_or_relation` from decomposer (**see §5.E**).
- Bi-encoder scores (only CE scores on `top3_candidates`).

### 3.2 Output

```python
{"system": str, "user": str}
```

### 3.3 JSON context (`_build_context_json_multihop`)

```json
{
  "prefixes": { "covid": "http://...", ... },
  "anchor_entity": {
    "uri": "...",
    "label": "...",
    "node_type": "instance|class"
  },
  "n_hops": 2,
  "tail_node_type": "integer",
  "retained_chain": [ { "hop": 1, "head": "...", "property_uri": "...", ... } ],
  "type_constraints": [ ... ],
  "count_sq": "COUNT how many distinct persons ..."
}
```

**Note:** `tail_node_type` is **always** set to `"integer"` in COUNT user prompt construction (`build_user_prompt_multihop_count`), not the RDF type of the last hop tail.

---

## 4. Full Prompt Construction Pipeline

1. **Receive** full COUNT question and retrieval artifacts from `MultiHopCountPipeline.run_diagnostic()`.

2. **Terminal COUNT SQ** — `count_sq = subquestions[-1]`; **not** used for path retrieval.

3. **Retained chain** — hops from SQ1…SQ_{n−1}; verbalizations and `top3_candidates` attached in `_trace_retained_chain()`.

4. **Type constraints** — from skipped class/health-state sub-questions (`_extract_type_constraints` on retrieval SQs only).

5. **Prefix extraction** — `extract_prefixes()` over chain URIs, top-3 URIs, entity URIs, constraint class URIs.

6. **Anchor resolution** (same priority family as non-COUNT):
   - Superlative + class in entities → class anchor.
   - Type constraints without chain head → first constraint class.
   - Else `retained_chain[0].head` + `classify_node`.
   - Else empty instance anchor.

7. **System prompt** — `build_system_prompt_multihop_count(retained_chain, question)`.

8. **User prompt** — `build_user_prompt_multihop_count(...)` with COUNT-specific CRITICAL RULES.

9. **City filter** — `append_city_filter_prompt_parts()` from shared `prompt_builder.py`.

10. **SPARQL call** — `generate_sparql` then `execute_sparql` (no `run_sparql_pipeline_multihop` in COUNT pipeline).

### No-anchor fallback (pipeline → prompt)

When SQ1 has no anchor but city literals exist, `pipeline_count.py` may inject:

- Default type constraint on `Person`.
- Placeholder single-hop chain with verbalization `"No path retrieval — use city literal filter."`
- Then still calls `build_prompt_multihop_count`.

---

## 5. Internal Prompt Content

---

### A. System instructions

**Assembly order** (`build_system_prompt_multihop_count`):

| # | Block | Source |
|---|-------|--------|
| 1 | Role line | COUNT-specific: one SPARQL COUNT query at end of traversal |
| 2 | `_ONTOLOGY_OVERVIEW` | `prompt_builder.py` |
| 3 | `_REIFICATION_PATTERNS` | `prompt_builder.py` |
| 4 | `_GENERATION_RULES_SHARED` | `prompt_builder.py` |
| 5 | Few-shot block | `select_few_shots_count` → `format_few_shots_for_prompt` |
| 6 | `_MULTI_HOP_COUNT_RULES` | COUNT module |
| 7 | `_SPARQL_HARD_RULES_COUNT` | Fixed PREFIX + city + health-state + `?target` |

**Role line (paraphrased):** SPARQL generator for COVID ontology; produce **one** valid **COUNT** query counting distinct entities at the **end** of the traversal.

**Why reification is included:** COUNT questions often filter by vaccination/test dates or addresses; patterns match non-COUNT temporal multi-hop structure.

**Output restrictions (system):**

- `SELECT (COUNT(DISTINCT ?target) AS ?count)` only.
- No `SELECT DISTINCT ?answer`, no `ORDER BY`, no `LIMIT` (unless year `FILTER` per rules).
- SPARQL only; no markdown fences.

---

### B. Original question section

```
QUESTION:
{question}
```

The **full** counting question is always shown. The terminal COUNT sub-question appears **additionally** only inside JSON as `count_sq` (not as a separate `QUESTION` block).

---

### C. Question decomposition section

**Not rendered as a dedicated prompt section.**

| Artifact | Where it lives |
|----------|----------------|
| SQ1…SQ_{n−1} | Drive retrieval → `retained_chain` |
| Terminal COUNT SQ | `count_sq` in JSON |
| Decomposer metadata (`expected_property_or_relation`, …) | Pipeline trace only |

**COUNT decomposition rules** (upstream, `DecomposerCount`):

- At least **2** sub-questions (intermediate + terminal COUNT).
- Last SQ must start with **`COUNT`**; no earlier SQ may start with COUNT.
- Last step: `expected_property_or_relation` = **`COUNT DISTINCT`**, `expected_tail_type` = **`xsd:integer`**.

**Example decomposition (dataset FS_C01 — not copied verbatim into prompt):**

| SQ | Text |
|----|------|
| 1 | Which households are located in Casablanca? |
| 2 | COUNT how many distinct persons are members of these households. |

**Retrieval:** Only SQ1 produces hops; SQ2 informs `count_sq` in JSON.

---

### D. Linked entities and anchors section

**JSON `anchor_entity`:** same resolution as non-COUNT (`build_prompt_multihop_count`, lines 1055–1083).

**Per-subquestion anchor priority during retrieval** (identical logic to `pipeline.py` — see `README_MULTI_HOP_PROMPT_BUILDER.md` §5.D):

1. Explicit sub-question instance (with propagation overrides on later SQs).
2. Propagated instance from previous hop tail.
3. Global backup from full-question linking.
4. Class on SQ1 only under `class_level_question_anchor` rules.

**Properties:** never anchors; appear as `target_property_hints` upstream only.

**COUNT-specific anchor use**

- For **class-level counting** (e.g., all `SeniorPerson` in a city), prompt may use `?subject a <ClassURI> .` then chain from `?subject`, or apply **TYPE CONSTRAINTS** on `?target` per user rules.
- Counted entity is **`?target`**, not necessarily the anchor URI in JSON.

---

### E. Schema evidence section

| Source | In COUNT prompt? |
|--------|------------------|
| `_ONTOLOGY_OVERVIEW` | Yes (system) |
| `_REIFICATION_PATTERNS` | Yes (system) |
| `_SPARQL_HARD_RULES_COUNT` | Yes (system) — city 3-hop, health-state |
| `SCHEMA DESCRIPTIONS` (per-hop label/domain/range) | Only if hop dict contains metadata (**usually empty** — `_trace_retained_chain` does not fill these) |
| Bundle predicates in JSON | **planned / not implemented** — `_MULTI_HOP_COUNT_RULES` mentions “bundle provided in the context”, but **`_build_context_json_multihop` has no `bundles` field**; fidelity is enforced via few-shots + hard rules, not live bundle injection |

**Type constraints (user block)** — primary schema-like injection for inferred classes:

```
TYPE CONSTRAINTS:
  - CLASS constraint: use
      ?target a <class_uri> .
    (class_label)
```

or for health states:

```
  - HEALTH STATE constraint: use
      ?target covid:hasState ?stateVar .
      ?stateVar a <class_uri> .
```

(`HEALTH_STATE_URIS` set in `build_user_prompt_multihop_count` determines which template applies.)

---

### F. Multi-hop path evidence section

Same structure as non-COUNT:

- **`CONTEXT (JSON)`** → `retained_chain`, `n_hops`, `top3_candidates`.
- **`CHAIN WALKTHROUGH`** → rank-1 + optional top-3 lines.

**Semantic difference:** chain describes **filter traversal** ending at the entity type to count; the COUNT itself is **not** an extra hop in `retained_chain`.

**?target binding rule (system):** `?target` MUST be the **tail of the LAST hop** in `retained_chain` when chaining; with TYPE CONSTRAINTS + COMBINATION RULE, `?target` also carries the class constraint first.

---

### G. Path verbalization section

Uses shared `multi_hop/path_verbalizer.py` (see `README_MULTI_HOP_PROMPT_BUILDER.md` §5.G).

**COUNT example (2-hop persons-by-city):**

| Layer | Content |
|-------|---------|
| Raw | `?target` — `isMemberOfHousehold` → `?h1` — `hasAddress` → `?h2` — `hasCity` → Casablanca |
| Verbalized (per hop) | NL strings in walkthrough |
| Few-shot SPARQL | `?target ihouse:isMemberOfHousehold ?h1 .` … `?h2 icontact:hasCity covid:Casablanca .` |

---

### H. Constraints and literals section

| Constraint | Mechanism |
|------------|-----------|
| Class / health state | `TYPE CONSTRAINTS` + JSON `type_constraints` |
| City | `append_city_filter_prompt_parts` + `_SPARQL_HARD_RULES_COUNT` city chain on `?target` |
| Year filter | User rule 9: `FILTER(SUBSTR(STR(?date), 1, 4) = "YYYY")` only if question requires |
| `count_sq` | JSON only — reminds model of terminal counting intent |

---

### I. SPARQL generation instructions

**System — `_MULTI_HOP_COUNT_RULES` (summary):**

- Predicate fidelity wording (intended for bundle-aligned decompositions; see §5.E).
- Chain hops from `retained_chain`; property URIs only.
- `SELECT (COUNT(DISTINCT ?target) AS ?count)`.
- `?target` = tail of last hop; intermediates = `?hop1_tail`, …
- Class anchor → `?subject a <uri> .` then first hop from `?subject`.
- No `ORDER BY` / `LIMIT`; optional year `FILTER` only.

**System — `_SPARQL_HARD_RULES_COUNT`:**

1. Fixed PREFIX list (covid, ihouse, icontact, activity, time, person).
2. City: `?target` → household → address → city (never direct `hasCity` on `?target`).
3. Health state: `?target covid:hasState ?h1 .` / `?h1 a covid:State` — never `?target a InfectedState`.
4. Class constraint variable is `?target` (contact-chain exception documented).

**User — 11 CRITICAL RULES** (`build_user_prompt_multihop_count`):

1. Must use `SELECT (COUNT(DISTINCT ?target) AS ?count) WHERE { ... }`.
2. Counted variable **always** `?target` (never `?person`, `?subject` for COUNT).
3. TYPE CONSTRAINTS patterns (class vs health state).
4. Class vs instance anchor for first triple.
5. Predicates from `property_uri` ∪ `top3_candidates` per hop.
6. Chain all `n_hops`.
7. Anonymous intermediate variables only.
8. No `ORDER BY` or `LIMIT`.
9. Year `FILTER` only when required.
10. Emit PREFIX declarations.
11. SPARQL only, no markdown.

**COMBINATION RULE** (when both TYPE CONSTRAINTS and CHAIN present):

1. Apply type constraint triples on `?target` first.
2. Apply **every** hop from walkthrough starting from `?target`.
3. Never skip hops; one triple per hop.
4. Chain and constraint share the same `?target`.

---

### J. Output formatting section

| Requirement | Enforcement |
|-------------|-------------|
| Query form | `SELECT (COUNT(DISTINCT ?target) AS ?count)` |
| Variable | `?target` exclusively for counted entities |
| Alias | `?count` |
| Post-processing | `sparql_generator._strip_markdown_code_blocks` |
| Pipeline parsing | First integer binding → `final_answer` |

---

## 6. Difference Tables

### vs. non-COUNT multi-hop prompt builder

See §1 table. Additional nuance: `prompt_builder_multihop_count.py` **also contains** duplicated non-COUNT helpers (`build_prompt_multihop`, `build_system_prompt_multihop`, `run_sparql_pipeline_multihop`, …) for parity/testing; **`MultiHopCountPipeline` only calls `build_prompt_multihop_count`**.

### vs. single-hop COUNT (`build_prompt_single_hop_count`)

| Aspect | Single-hop COUNT | Multi-hop COUNT |
|--------|------------------|-----------------|
| Evidence | Anchor + schema candidates + count template | `retained_chain` + type constraints |
| Hops | 0–1 pattern in template | 1..`max_hops` chained |
| Few-shots | None in builder | `FEW_SHOT_DB_COUNT` |
| Hard rules | Template placeholder | City / health-state macros |

---

## 7. Multi-hop COUNT Reasoning Strategy in the Prompt

1. **Filter first** — chain (+ optional class constraint) defines the set of `?target` candidates.
2. **Count once** — `COUNT(DISTINCT ?target)` over that set; no answer projection.
3. **Terminal SQ** — `count_sq` clarifies counting intent without adding a KG hop.
4. **top3_candidates** — allow predicate swap when rank-1 mismatches full question (e.g., contact vs. test).
5. **Combination rule** — prevents dropping class constraint or skipping hops when both are present.

**Why path evidence beats isolated triples:** COUNT queries need a **connected filter path**; orphan triples would double-count or miss join keys between hops.

---

## 8. Ontology-aware Prompt Engineering

Same philosophy as non-COUNT (closed predicate menu, reification macros, explicit URIs), plus COUNT-specific **ontology macros** in `_SPARQL_HARD_RULES_COUNT` that override naive “direct property” SPARQL.

**vs. naive RAG:** The model does not search the KG; it **materializes** one COUNT query from a **single ranked chain** and **typed constraints**.

---

## 9. Path Serialization and Verbalization

Identical mechanics to non-COUNT (`path_verbalizer.verbalize_chain`). See `README_MULTI_HOP_PROMPT_BUILDER.md` §9.

**COUNT-specific serialization notes:**

- Last hop tail URI/literal is the **count domain endpoint** (before DISTINCT).
- `n_hops` in JSON equals `len(retained_chain)`, **not** decomposition length.

---

## 10. Prompt Templates

| Item | Status |
|------|--------|
| External template files | **None** |
| Assembly | Inline Python in `prompt_builder_multihop_count.py` |
| Few-shot data | `data/few_shot_multihop_count_dataset.json` |
| Pattern map | `PROPERTY_PATTERNS_COUNT` (8 types) |

**`PROPERTY_PATTERNS_COUNT` types:**

| `few_shot_type` | URI fragments matched |
|-----------------|-------------------------|
| `count_persons_by_city` | isMemberOfHousehold, hasAddress, hasCity |
| `count_class_by_city` | same + class constraint in few-shot SPARQL |
| `count_state_by_city` | hasState, isMemberOfHousehold, hasCity |
| `count_vaccinated_by_year_city` | hasBeenVaccinated, beginOf, inXSDDate |
| `count_tested_by_year_city` | hasCovidTest, beginOf, inXSDDate |
| `count_contacted_by_class` | hasContact, hasContactWith |
| `count_infections_by_year` | hasState, hasBeginningInfection, inXSDDate |
| `count_persons_by_address` | isMemberOfHousehold, hasAddress |

**Few-shot selection:** `select_few_shots_count()` — pattern match on chain, else MiniLM similarity on `FEW_SHOT_DB_COUNT` (top 2).

---

## 11. Important Files and Functions

| File | Role |
|------|------|
| `multi_hop/prompt_builder_multihop_count.py` | **COUNT prompt builder** (primary) |
| `multi_hop/pipeline_count.py` | Calls `build_prompt_multihop_count`, runs SPARQL |
| `query_decomposer_count.py` | `decompose_question_count` |
| `kgqa_decomposer/decomposer_count.py` | COUNT decomposition validation |
| `multi_hop/path_verbalizer.py` | Verbalizations in chain |
| `prompt_builder.py` | Shared blocks + city filter |
| `sparql_generator.py` | `generate_sparql`, `execute_sparql` |
| `data/few_shot_multihop_count_dataset.json` | Few-shot exemplars |

**Key functions**

| Function | Lines (approx.) | I/O |
|----------|-----------------|-----|
| `build_prompt_multihop_count` | 1024 | In: chain, entities, constraints, count_sq → `{system, user}` |
| `build_system_prompt_multihop_count` | 606 | System string |
| `build_user_prompt_multihop_count` | 792 | User string |
| `select_few_shots_count` | 489 | ≤2 few-shot dicts |
| `_build_context_json_multihop` | 662 | JSON string |
| `_build_chain_for_prompt` | 692 | Walkthrough text |

**Present but unused by COUNT pipeline**

| Function | Note |
|----------|------|
| `correct_sparql_multihop` | Defined in count module; **not called** from `pipeline_count.py` |
| `fallback_from_chain` | Same |
| `run_sparql_pipeline_multihop` | Same |

---

## 12. Configuration and Parameters

Shared with non-COUNT via `MultiHopConfig`:

| Parameter | Default | Effect on COUNT prompt |
|-----------|---------|------------------------|
| `max_hops` | 5 | Max retrieval hops (terminal COUNT excluded) |
| `top_k_properties` | 5 | Paths per SQ |
| Top-3 in prompt | hardcoded | `top3_candidates` length |
| `bi_encoder_model` | `all-MiniLM-L6-v2` | Few-shot fallback |
| `OPENAI_CHAT_MODEL` | `gpt-4o` | Generation |
| Few-shots | 2 | System prompt size |

**Token limits:** **planned / not implemented** — no truncation in prompt builder.

---

## 13. Diagnostics and Debugging

### Trace fields (`run_diagnostic`)

| Field | Use |
|-------|-----|
| `decomposition` | All sub-questions |
| `type_constraints` | Injected constraints |
| `retained_chain` | Prompt hops |
| `count_sq` (implicit) | Last element of `subquestions` in trace |
| `sparql_query` / `sparql_status` | `success` or `failed` |
| `final_answer` | Integer or `None` |

### Debugging

| Issue | Check |
|-------|-------|
| Wrong count | `?target` vs last hop tail; duplicate paths |
| Missing class filter | `type_constraints` + COMBINATION RULE |
| City wrong | 3-hop chain on `?target`; `CITY_FILTER_PATTERN` |
| Health state wrong | `hasState` pattern vs direct `rdf:type` |
| Too few hops | Decomposition vs `len(retained_chain)` |
| SPARQL fails, no recovery | Expected — COUNT pipeline does not call correction |

---

## 14. Examples of Complete Multi-hop COUNT Prompts

### Example 1 — Persons by city (FS_C01)

**Question:** How many persons live in households located in Casablanca?

**Retrieval chain (2 hops, conceptual):**

| Hop | property | tail |
|-----|----------|------|
| 1 | isMemberOfHousehold | household |
| 2 | hasAddress → hasCity | Casablanca |

**`count_sq` (JSON):** `COUNT how many distinct persons are members of these households.`

**Expected SPARQL behavior:**

```sparql
SELECT (COUNT(DISTINCT ?target) AS ?count)
WHERE {
  ?target ihouse:isMemberOfHousehold ?hop1_tail .
  ?hop1_tail icontact:hasAddress ?hop2_tail .
  ?hop2_tail icontact:hasCity covid:Casablanca .
}
```

(Few-shot FS_C01 matches this structure.)

---

### Example 2 — Inferred class + city (FS_C03)

**Question:** How many senior persons live in Tangier?

**Type constraint:** `?target a covid:SeniorPerson .`  
**Chain:** household → address → city Tangier on `?target`.

**COMBINATION RULE:** constraint triples first, then both hops from `?target`.

**Expected answer shape:** integer binding (dataset: `36`).

---

### Example 3 — Health state + city (FS_C05 pattern)

**Question:** How many persons in InfectedState live in Casablanca?

**TYPE CONSTRAINTS block uses HEALTH STATE template:**

```sparql
?target covid:hasState ?stateVar .
?stateVar a covid:InfectedState .
```

Plus city chain from `?target`.

---

### Example 4 — Type constraint only / no-anchor fallback

When retrieval yields **no chain** but city literal is linked, pipeline may send:

- `type_constraints`: `[{class_uri: Person/Person, ...}]`
- Placeholder hop + `CITY_FILTER_PATTERN` in user prompt

**Expected behavior:** COUNT all persons matching city filter via ontology macro, not via retrieved paths.

---

### Example 5 — Constructed user prompt skeleton

```text
Generate a SPARQL COUNT query for the multi-hop question below using ONLY the context provided.

CONTEXT (JSON):
```json
{
  "prefixes": { ... },
  "anchor_entity": { "uri": "...", "label": "...", "node_type": "class" },
  "n_hops": 2,
  "tail_node_type": "integer",
  "retained_chain": [ ... ],
  "type_constraints": [ ... ],
  "count_sq": "COUNT how many distinct persons ..."
}
```

TYPE CONSTRAINTS:
  - CLASS constraint: use
      ?target a <...SeniorPerson> .
    (SeniorPerson)

CHAIN WALKTHROUGH:
Hop 1 (rank-1 path): ...
  ...

QUESTION:
How many senior persons live in Tangier?

INSTRUCTION:
Generate a SPARQL COUNT DISTINCT query to count the entities at the end of the chain.
CRITICAL RULES — follow exactly:
1. The query MUST have this form:
   SELECT (COUNT(DISTINCT ?target) AS ?count)
   WHERE { ... }
...
11. Return ONLY the SPARQL query — no explanation, no markdown fences.
COMBINATION RULE — when both TYPE CONSTRAINTS and CHAIN WALKTHROUGH are present:
  ...
```

---

## 15. Hallucination Reduction Strategies

| Strategy | COUNT-specific |
|----------|----------------|
| Fixed COUNT shape | Rules 1–2 in user prompt |
| `?target` naming | Explicit ban on `?person` / `?subject` for COUNT |
| Predicate menu | Per-hop URI union |
| Hard PREFIX list | `_SPARQL_HARD_RULES_COUNT` |
| City / health macros | Prevent direct illegal predicates |
| Few-shot COUNT queries | `FEW_SHOT_DB_COUNT` |
| No NL fallback | Failed SPARQL does not guess a number |
| Type constraints | Replace hallucinated class hops |

---

## 16. Known Limitations

| Limitation | Detail |
|------------|--------|
| No SPARQL correction in pipeline | `correct_sparql_multihop` exists but is **not wired** |
| No NL fallback | Unlike non-COUNT |
| Bundle text not in JSON | Predicate fidelity rule may over-promise |
| `count_sq` not in walkthrough | Only JSON — model may under-use it |
| Decomposition not in prompt | Model cannot see SQ breakdown |
| Schema descriptions usually empty | Hop metadata not traced |
| `build_prompt_multihop` in same file | Non-COUNT duplicate; use `prompt_builder_multihop.py` for production non-COUNT |
| `__main__` block | Runs **non-COUNT** `build_prompt_multihop` demo, not COUNT |
| Integer parse failures | Non-integer bindings → `final_answer` may stay `None` |
| Token growth | Long chains + 11 rules + few-shots |

---

## 17. Relationship With Downstream Modules

```mermaid
flowchart LR
  PB[build_prompt_multihop_count] --> GEN[generate_sparql]
  GEN --> EXE[execute_sparql]
  EXE -->|success| INT[Parse integer ?count]
  EXE -->|failure| FAIL[sparql_status failed]
```

| Stage | COUNT pipeline behavior |
|-------|-------------------------|
| Generation | Single LLM call, `temperature=0` |
| Execution | `rdflib` on `covid_inferred.ttl` |
| Correction | **Not invoked** |
| Fallback | **Not invoked** |
| Answer | Integer count, not string label |

**Prompt quality impact:** Wrong `?target` or missing constraint → wrong cardinality; city/health macros reduce ontology inconsistency but cannot fix bad retrieval chains.

---

## 18. Execution Commands

From repository root `Systeme_QAbased_on_KG`, using `venv_kgqa`:

### COUNT pipeline eval (builds prompts internally)

```powershell
cd C:\Users\DELL\Desktop\Systeme_QAbased_on_KG\System
..\venv_kgqa\Scripts\python.exe multi_hop\eval_count_pipeline.py
```

Dataset: `data/multihop_count_test_dataset.json`. Requires `OPENAI_API_KEY` (e.g. via `set_env.bat`).

### Programmatic diagnostic (inspect trace, not raw prompt)

```powershell
cd C:\Users\DELL\Desktop\Systeme_QAbased_on_KG\System
..\venv_kgqa\Scripts\python.exe -c "from multi_hop.config import MultiHopConfig; from multi_hop.pipeline_count import MultiHopCountPipeline; p=MultiHopCountPipeline(MultiHopConfig()); print(p.run_diagnostic('How many persons live in households located in Casablanca?', 'q1'))"
```

### Print COUNT prompts only (recommended snippet)

No dedicated `__main__` for COUNT in the module. Use:

```powershell
cd C:\Users\DELL\Desktop\Systeme_QAbased_on_KG\System
..\venv_kgqa\Scripts\python.exe -c "
from multi_hop.prompt_builder_multihop_count import build_prompt_multihop_count
chain = [
  {'hop': 1, 'head': 'http://ontology.eil.utoronto.ca/icity/Person/person_x', 'property_uri': 'http://ontology.eil.utoronto.ca/icity/Household/isMemberOfHousehold', 'tail': 'http://example.org/h1', 'direction': 'outgoing', 'verbalization': 'person x is member of household'},
  {'hop': 2, 'head': 'http://example.org/h1', 'property_uri': 'http://ontology.eil.utoronto.ca/icontact.owl#hasAddress', 'tail': 'http://example.org/a1', 'direction': 'outgoing', 'verbalization': 'household has address'},
]
pkg = build_prompt_multihop_count(
  question='How many persons live in households located in Casablanca?',
  retained_chain=chain,
  entities=[{'uri': chain[0]['head'], 'label': 'person x'}],
  count_sq='COUNT how many distinct persons are members of these households.',
)
print('=== SYSTEM ==='); print(pkg['system'][:2000], '...')
print('=== USER ==='); print(pkg['user'])
"
```

### Note on `python multi_hop/prompt_builder_multihop_count.py`

The module `__main__` runs a **non-COUNT** vaccination demo via `build_prompt_multihop`, not `build_prompt_multihop_count`.

---

## 19. README Requirements Compliance

| Requirement | Status |
|-------------|--------|
| COUNT-only focus | Yes |
| Internal prompt content depth | §5 |
| Terminal COUNT / `count_sq` | §3, §5.C |
| `?target` / COUNT DISTINCT | §5.I |
| vs. non-COUNT | §1, §6 + cross-link |
| Honest “not implemented” labels | §5.E, §12, §16 |
| Examples | §14 |
| No invented files | All paths verified |

---

*For shared path verbalization and non-COUNT prompt sections, see `README_MULTI_HOP_PROMPT_BUILDER.md`. For retrieval loop and decomposition validation, see `README_pipeline_multihop_count.md`.*
