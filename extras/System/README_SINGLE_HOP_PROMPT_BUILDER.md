# Single-Hop Prompt Builder — Technical Reference (WITH COUNT / WITHOUT COUNT)

**Module identifier:** `prompt_builder` (single-hop path only)  
**Primary implementation:** `System/prompt_builder.py`  
**Downstream consumer:** `System/sparql_generator.py`  
**Scope:** `question_type ∈ {single_hop, single_hop_count}` — does **not** include `multi_hop/prompt_builder_multihop*.py`  
**Document version:** aligned with the codebase as of May 2026  

This document explains how symbolic retrieval outputs are transformed into **LLM prompts** for SPARQL synthesis. The central focus is the **internal content** of those prompts: what is injected, how it is structured, and why each section exists.

---

## Table of Contents

1. [Purpose of the Prompt Builder](#1-purpose-of-the-prompt-builder)
2. [Full Prompt Construction Pipeline](#2-full-prompt-construction-pipeline)
3. [Internal Prompt Content (Core Section)](#3-internal-prompt-content-core-section)
4. [Prompt Serialization Strategy](#4-prompt-serialization-strategy)
5. [Ontology-aware Prompt Engineering](#5-ontology-aware-prompt-engineering)
6. [WITHOUT COUNT vs WITH COUNT](#6-without-count-vs-with-count)
7. [Hallucination Reduction Through Prompt Design](#7-hallucination-reduction-through-prompt-design)
8. [Prompt Templates](#8-prompt-templates)
9. [Important Files and Functions](#9-important-files-and-functions)
10. [Examples of Complete Prompts](#10-examples-of-complete-prompts)
11. [Diagnostics and Debugging](#11-diagnostics-and-debugging)
12. [Known Limitations](#12-known-limitations)
13. [Relationship With Downstream Modules](#13-relationship-with-downstream-modules)

---

## 1. Purpose of the Prompt Builder

### 1.1 Why prompt construction is a critical reasoning stage

SPARQL generation over a richly reified COVID-19 ontology is not reducible to “retrieve triples → ask an LLM.” The knowledge graph encodes:

- **Reified events** (tests, vaccinations, contacts) with date stamps on intermediate nodes.
- **Identity vs. manifestation** (`Person` vs. `PersonPD` vs. health-state manifestations).
- **Household-mediated addresses** (no direct `person → city` edge).
- **A strict whitelist** of classes and properties permitted in generated queries.

A general-purpose language model, without structured context, will invent predicates, invert edge direction, or collapse multi-hop paths into implausible single triples. The Prompt Builder is therefore a **reasoning-oriented context construction layer**: it compiles upstream symbolic evidence into a **constrained generative task** whose solution space is intentionally narrow.

### 1.2 Why the LLM cannot receive raw triples only

Raw RDF triples are sufficient for machines but underspecified for neural generation:

| Issue with “triples only” | How the Prompt Builder addresses it |
|---------------------------|-------------------------------------|
| No query-shape prior | System prompt specifies `SELECT DISTINCT` or `COUNT(DISTINCT ?x)` |
| No ontology navigation rules | `REIFICATION PATTERNS` block documents mandatory path shapes |
| No URI vocabulary closure | JSON context lists **allowed** entity/schema URIs; user rules forbid others |
| No prefix bindings | `prefixes` map derived from context URIs |
| No task framing | Explicit INSTRUCTION + CRITICAL RULES in user message |

Triples in this pipeline are provided as **URI arrays** inside JSON (`[subject, predicate, object]`), not as natural-language paraphrases. The LLM must interpret graph evidence **together with** ontology instructions.

### 1.3 Why ontology grounding is necessary

Ontology grounding supplies **types, relations, and traversal idioms** that triples alone may not spell out:

- Which URI is a **class** vs **property** (`schema_candidates[].type`).
- Which properties are even **legal** in this project (upstream whitelist in retrieval; prompt reinforces “only context URIs”).
- How to traverse **domain/range** and reification (system-level patterns + optional `domain`/`range` on properties in JSON).

### 1.4 Prompt engineering and hallucination reduction

Hallucination in KGQA SPARQL typically manifests as:

- Invented property URIs or namespace prefixes.
- Wrong anchor instance (string match on question text instead of linked URI).
- Ignoring intermediate nodes (e.g. direct `?person icontact:hasCity ?city`).

The Prompt Builder mitigates these by **closed-world URI policies** in the user prompt, **explicit anchor URI**, and **ontology-specific traversal recipes** in the system prompt — not by post-hoc filtering alone.

### 1.5 Position in the architecture

```
Entity Linking → Schema Retrieval → Schema Enrichment → Triple Retrieval
                              ↓
                      build_prompt()  ← this module
                              ↓
              { "system": ..., "user": ... }
                              ↓
                   sparql_generator.generate_sparql()
```

---

## 2. Full Prompt Construction Pipeline

### 2.1 Upstream stages (inputs to `build_prompt`)

| Stage | Module | Output used by Prompt Builder |
|-------|--------|--------------------------------|
| Question typing | `test_pipeline_single_hop.detect_question_type()` or orchestrator heuristics | `question_type`: `single_hop` or `single_hop_count` |
| Entity linking | `EntityLinkingPipelineOrchestrator.run()` → wrapped as `EntityLinkingResult` | `status`, `anchor_entity`, `other_entities` |
| Schema retrieval + enrichment | `SchemaRetriever` + `SchemaEnricher` → `SchemaCandidate` list | Up to **10** retrieved; prompt uses **5** |
| Triple retrieval | `TripleRetriever.retrieve()` → formatted strings | List of `"<s> <p> <o>"` lines (**WITH COUNT: discarded**) |

**Not passed into `build_prompt()` today (important):**

| Upstream artifact | Status |
|-------------------|--------|
| `question_normalized` / `question_cleaned` from EL | **Not injected** — `build_prompt` receives the original `question` string from the pipeline caller |
| `constraints_and_literals` from EL | **Not injected** into JSON context |
| `extracted_literals` for city filter | Parameter exists on `build_prompt_single_hop*` but **`build_prompt()` does not accept or forward it** — city filter **planned / not wired** in main pipeline |

### 2.2 Inside `build_prompt()` — step by step

```python
def build_prompt(question, question_type, entity_result, schema_candidates, triples):
```

| Step | Function | Transformation |
|------|----------|----------------|
| 1 | Guard | If `entity_result.status == "failure"` → `PipelineStopException` (no prompt) |
| 2 | `_collect_all_uris()` | Gather URIs from anchor, other entities, schema (+ enrichment domain/range/subclass), triples |
| 3 | `extract_prefixes(all_uris)` | Namespace → short alias map (`PREFIX covid: <...>`) |
| 4 | Dispatch | `single_hop` → `build_prompt_single_hop`; `single_hop_count` → `select_count_template` + `build_prompt_single_hop_count` |
| 5 | `_build_context_json()` | Serialize dynamic evidence as indented JSON |
| 6 | Assemble `system_prompt` | Role + ontology blocks + type-specific ADDITIONAL RULES |
| 7 | Assemble `user_prompt` | Task line + fenced JSON + QUESTION + INSTRUCTION + CRITICAL RULES (+ optional city block) |
| 8 | Return | `{"system": system_prompt, "user": user_prompt}` |

There is **no** separate “evidence filtering” stage inside the Prompt Builder: triple filtering occurs in `TripleRetriever._filter()`. Schema truncation (`[:5]`) occurs in `_build_context_json`.

### 2.3 Final LLM message structure

`sparql_generator.generate_sparql()` sends:

```python
messages=[
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": user_prompt},
]
```

Temperature is **0.0**. The model defaults to `OPENAI_CHAT_MODEL` or `gpt-4o`.

---

## 3. Internal Prompt Content (Core Section)

Every generated prompt is a **two-message package**. Content is split deliberately:

| Message | Stability | Role |
|---------|-----------|------|
| **System** | Mostly static per question type | Ontology priors, traversal idioms, global SPARQL constraints |
| **User** | Fully dynamic per question | JSON evidence + question text + hard rules |

### 3.A System instructions

#### 3.A.1 Opening role statement

**WITHOUT COUNT (`build_prompt_single_hop`):**

```text
You are a SPARQL query generator for a COVID-19 ontology.
Generate exactly one valid SPARQL SELECT query that retrieves a value
(date, label, address field, postal code, building number, sex, etc.) for a single-hop question.
```

**WITH COUNT (`build_prompt_single_hop_count`):**

```text
You are a SPARQL query generator for a COVID-19 ontology.
Generate a SPARQL COUNT query for a single-hop counting question.
```

**Why:** Fixes the **query algebra family** (value projection vs aggregation) before any evidence is read.

#### 3.A.2 `ONTOLOGY OVERVIEW` (`_ONTOLOGY_OVERVIEW`)

A long, static narrative block describing the COVID KG domain:

- Domain purpose (health status, tests, vaccination, contacts, households, demographics).
- **TOP-LEVEL CLASSES (role only)** with prefix-style names (`person:Person`, `covid:HealthStateCovid`, …).

**Why:** Gives the model **semantic roles** of major classes so it can interpret schema candidates and triples even when labels are terse.

**Note:** This block uses pedagogical prefix notation (`person:Person`); actual URIs in JSON context use full HTTP URIs. The model is told to use `context.prefixes` for real SPARQL.

#### 3.A.3 `REIFICATION PATTERNS (CRUCIAL)` (`_REIFICATION_PATTERNS`)

Seven numbered patterns, including:

| Pattern | Content (abbreviated) |
|---------|------------------------|
| Event dates | `?event activity:beginOf/time:inXSDDate ?date` |
| Age | property path through duration → numerical value |
| Birth date | `schema1:birthDate/time:inXSDDate` |
| Address | **must** go via household → address → street/postal/building/city |
| Identity vs manifestation | `change:manifestationOf` |
| Health state | `hasState` + `a` state class; mentions `rdfs:subClassOf*` |
| State at date | `change:existsAt/time:inXSDDate` |

**Why:** Natural-language questions often appear “single-hop” but the KG requires **2–3 hop paths**. This block is the primary mechanism for ontology-guided multi-hop SPARQL **without** retrieving a full path index.

#### 3.A.4 `GENERATION RULES` (`_GENERATION_RULES_SHARED`)

```text
- A natural-language question that looks single-hop may require a SPARQL property path of length 2 or 3 ...
- Prefer SPARQL property paths (p1/p2) over chained triple patterns ...
- Use ONLY the URIs and prefixes provided in the JSON context — never invent or reconstruct URIs.
- Output the SPARQL query ONLY: no explanation, no markdown fences, no comments.
```

**Why:** Combines traversal policy with **closed-vocabulary** and **output hygiene**.

#### 3.A.5 Type-specific `ADDITIONAL RULES`

**WITHOUT COUNT — `ADDITIONAL RULES (SELECT)`:**

| Rule | Intent |
|------|--------|
| `SELECT DISTINCT ?var WHERE { ... }` | Bind `?var` to the **requested value** |
| `LIMIT 1` when a single value expected | Reduce duplicate bindings |
| Use `prefixes` from JSON | Tie to dynamic prefix map |

**WITH COUNT — `ADDITIONAL RULES (COUNT)`:**

| Rule | Intent |
|------|--------|
| Follow `count_template` in JSON | Fix aggregation skeleton |
| `SELECT (COUNT(DISTINCT ?x) AS ?count)` exactly | Prevent `COUNT(?x)` / missing `DISTINCT` |
| Replace `<ANCHOR_URI>`, `<PROPERTY_URI>`, `<CLASS_URI>` | **See §12** — template may not contain these placeholders |
| Instance anchor → scope COUNT to instance; class anchor → `?x rdf:type <CLASS>` | Disambiguate count target vs anchor |
| Use `prefixes` from JSON | Prefix closure |

#### 3.A.6 What the system prompt does *not* contain

| Missing content | Notes |
|-----------------|-------|
| Retrieved triples | Only in user JSON |
| Linked entities | Only in user JSON |
| Question text | Only in user message |
| `SEMANTIC_NOTES.md` (negation / `isFreeSymptom`) | **Not injected** — documented elsewhere for “SPARQL-building stage” |
| Explicit whitelist local names | Enforced upstream; prompt uses URI closure |

---

### 3.B User question section

The user message ends with:

```text
QUESTION:
<question string exactly as passed to build_prompt>
```

**Normalization:** The Prompt Builder does **not** call `question_normalized` or `question_cleaned`. The pipeline passes the **original eval question** (see `test_pipeline_single_hop.py`).

| Form | Used in prompt? |
|------|-----------------|
| Raw question | **Yes** |
| `question_normalized` (lowercased, etc.) | **No** (available in EL trace only) |
| `question_cleaned` (exclusion ranges removed) | **No** |

**Why normalization might matter (design rationale, not implemented here):** Reduced surface variation can help matching; however the current design keeps the user-facing wording intact so the LLM aligns with the user’s phrasing (“postal code”, “how many”, etc.).

---

### 3.C Linked entities section (inside JSON context)

Serialized in `_build_context_json()` as:

```json
"anchor_entity": {
  "uri": "<full URI>",
  "label": "<rdfs:label or EL label>"
},
"other_entities": [
  { "uri": "...", "label": "..." },
  ...
]
```

#### 3.C.1 Source mapping

| JSON field | Origin |
|------------|--------|
| `anchor_entity` | `EntityLinkingResult.anchor_entity` — typically `uri`, `label`, `mention` in EL; **only uri+label serialized** |
| `other_entities` | `EntityLinkingResult.other_entities` — non-anchor resolved entities |

`EntityLinkingResult` is produced in `test_pipeline_single_hop.run_entity_extractor_linker()` from orchestrator `final_entities`, excluding anchor URI duplicates.

#### 3.C.2 What is *not* serialized for entities

| EL field | In prompt JSON? |
|----------|-----------------|
| `mention` | **No** (anchor only uri+label) |
| `operational_type` / `functional_type` | **No** in JSON (COUNT system text discusses instance vs class conceptually, but JSON does not include type) |
| `final_score`, ambiguity flags | **No** |
| `constraints_and_literals` | **No** |

**Why inject entities:** Rule 1 in CRITICAL RULES forces use of **exact** `context.anchor_entity.uri`, preventing text-based guesswork (“adam amrani 3” → wrong person).

#### 3.C.3 Example fragment (from production run)

```json
"anchor_entity": {
  "uri": "http://ontology.eil.utoronto.ca/icity/Person/person_adam_amrani_2",
  "label": "Adam Amrani"
},
"other_entities": [
  {
    "uri": "http://ontology.eil.utoronto.ca/icity/Person/person_adam_amrani_3",
    "label": "person adam amrani 3"
  },
  {
    "uri": "http://ontology.eil.utoronto.ca/icontact.owl#hasPostalCode",
    "label": "postal code"
  }
]
```

---

### 3.D Ontology schema section (inside JSON context)

Field: `schema_candidates` — **at most 5** entries.

#### 3.D.1 Per-candidate schema

```json
{
  "uri": "<class or property URI>",
  "label": "<human label>",
  "type": "class" | "property",
  "comment": "<optional rdfs:comment>",
  "domain": "<optional, properties only, first domain URI>",
  "range": "<optional, properties only, first range URI>"
}
```

#### 3.D.2 Serialization rules (`_build_context_json`)

| Rule | Implementation |
|------|----------------|
| Cap | `schema_candidates[:5]` |
| `comment` | Included if non-empty on `SchemaCandidate.comment` |
| `domain` / `range` | Only for `item_type == "property"`; only **first** list element from enrichment |
| `subclass_of` / `superclass_of` | Used for prefix extraction via `_collect_all_uris`, **not** repeated in JSON schema objects |

#### 3.D.3 Legacy markdown formatter (unused in production path)

`_format_schema_candidates()` renders markdown:

```text
## Schema candidates
URI: ... | Type: property | Label: ...
  comment: ...
  domain: ...
  range: ...
```

**Status:** **Defined but not called** by `build_prompt_single_hop*` or `build_prompt()`. Production uses JSON only.

#### 3.D.4 Why schema is injected

Communicates the **legal relational vocabulary** for the question: classes for `rdf:type`, properties for edges. Combined with CRITICAL RULES, this implements **schema-aware closed generation**.

---

### 3.E Retrieved triples section (WITHOUT COUNT only)

Field: `triples` — list of **3-element URI arrays**.

#### 3.E.1 Upstream formatting

`test_pipeline_single_hop.run_triples_retriever()`:

```python
return [f"<{s}> <{p}> <{o}>" for s, p, o in triples]
```

#### 3.E.2 Prompt serialization

```python
uris = re.findall(r"<([^>]+)>", triple)
triples_payload.append([uris[0], uris[1], uris[2]])
```

| Representation | Example |
|----------------|---------|
| Raw pipeline string | `<http://.../person_x> <http://.../hasState> <http://.../InfectedState>` |
| JSON in prompt | `["http://.../person_x", "http://.../hasState", "http://.../InfectedState"]` |

**There is no NL verbalization** (no “person_x hasState InfectedState” sentence). The LLM must read URI tokens.

#### 3.E.3 Ordering and ranking

| Aspect | Behavior |
|--------|----------|
| Order in prompt | Order returned by `TripleRetriever` after filtering (anchor 1-hop BFS, deterministic filter) — **no** re-ranking by relevance in Prompt Builder |
| Cap | **No explicit cap** in Prompt Builder — all filtered triples from retriever are included |
| Noisy triples | May include `rdfs:label`, `rdf:type`, vaccination, unrelated states |

#### 3.E.4 WITH COUNT

`build_prompt_single_hop_count` calls:

```python
_build_context_json(..., triples=[], ...)
```

So `"triples": []` always. COUNT reasoning relies on schema + anchor + ontology patterns, not instance evidence.

#### 3.E.5 Example triple rows (abbreviated)

```json
"triples": [
  ["http://ontology.eil.utoronto.ca/icity/Person/person_adam_amrani_2",
   "http://ontology.eil.utoronto.ca/icity/Household/isMemberOfHousehold",
   "http://ontology.eil.utoronto.ca/GCI/Shelters/GCI-Shelters.owl#household_family_0001"],
  ["http://ontology.eil.utoronto.ca/icity/Person/person_adam_amrani_2",
   "http://ontology.eil.utoronto.ca/icity/COVID#hasState",
   "http://ontology.eil.utoronto.ca/icity/COVID#State_person_adam_amrani_2_NonInfectedState_20210405"]
]
```

---

### 3.F Constraints and literals section

#### 3.F.1 Implemented: city filter (partial)

Constants:

- `_CITY_LITERAL_URIS` — Casablanca, Rabat, Tangier, Morocco URIs
- `CITY_FILTER_PATTERN` — mandatory 3-hop chain for city filtering

`append_city_filter_prompt_parts()` appends to **user** prompt when `extracted_literals` contains a known city URI.

**Pipeline status:** `build_prompt()` **does not** pass `extracted_literals`. Main eval path: **planned / not implemented**.

#### 3.F.2 Not implemented in prompts

| Constraint source | In prompt? |
|-------------------|------------|
| EL `constraints_and_literals.items` | **No** |
| Numeric literals from spans | **No** |
| Date literals | **No** |
| FILTER hints | **No** (except city pattern when wired) |
| Boolean / negation (`isFreeSymptom`) | **No** — see `dictionnaire/SEMANTIC_NOTES.md` (external doc, not injected) |

---

### 3.G SPARQL generation instructions (user message)

Shared skeleton:

```text
Generate a SPARQL <SELECT|COUNT> query for the question below using ONLY the context provided.

CONTEXT (JSON):
```json
{ ... }
```

QUESTION:
...

INSTRUCTION:
Generate a SPARQL ...

CRITICAL RULES — you MUST follow these exactly:
1. Use the EXACT anchor entity URI provided in `context.anchor_entity.uri` ...
2. Use ONLY URIs that appear explicitly in `context.anchor_entity`, ...
3. Never hallucinate URIs, properties, or class names.
...
```

#### 3.G.1 WITHOUT COUNT — rules 1–5

| # | Constraint |
|---|------------|
| 1 | Exact anchor URI from JSON |
| 2 | URI closure: anchor, other_entities, schema_candidates, **triples** |
| 3 | No hallucination |
| 4 | Use `context.prefixes` |
| 5 | SPARQL only, no markdown |

Implicit shape from system prompt: `SELECT DISTINCT`, optional `LIMIT 1`, property paths for reification.

#### 3.G.2 WITH COUNT — rules 1–7

| # | Constraint |
|---|------------|
| 1–3 | Same URI policies (no `triples` in rule 2) |
| 4 | Exact `COUNT(DISTINCT ?x)` form |
| 5 | Prefixes mandatory |
| 6 | **Minimum** triple patterns — avoid over-constraining |
| 7 | SPARQL only |

---

### 3.H Output formatting section

Enforced in **system** (`GENERATION RULES`) and **user** (rule 5/7):

| Requirement | Detail |
|-------------|--------|
| Output type | SPARQL query string only |
| No markdown | User rules; `sparql_generator._strip_markdown_code_blocks` still strips fences if model disobeys |
| No comments | System GENERATION RULES |
| COUNT shape | `SELECT (COUNT(DISTINCT ?x) AS ?count)` |

**Post-generation:** `execute_sparql` on `rdflib.Graph`; failure triggers correction prompt (separate from Prompt Builder — see §13).

---

## 4. Prompt Serialization Strategy

### 4.1 Why JSON for dynamic context

`_build_context_json()` replaced earlier markdown sections (`## Prefixes`, `## Anchor entity`, …) with one fenced JSON block.

| Advantage | Explanation |
|-----------|-------------|
| Structured parsing | Model can refer to stable keys (`context.anchor_entity.uri`) |
| Machine-readable | Matches CRITICAL RULES referencing JSON paths |
| Unified COUNT/SELECT | Same serializer; COUNT adds `count_template` key |

### 4.2 Ordering inside JSON

Fixed key order in Python dict (3.7+):

1. `prefixes`
2. `anchor_entity`
3. `other_entities`
4. `schema_candidates`
5. `triples`
6. `count_template` (COUNT only)

### 4.3 Truncation and caps

| Element | Cap |
|---------|-----|
| Schema candidates | **5** |
| Other entities | **No cap** (all in `EntityLinkingResult.other_entities`) |
| Triples | **No cap** in Prompt Builder |
| Prefixes | One per distinct namespace in collected URIs |

### 4.4 Prefix extraction (`extract_prefixes`)

Algorithm:

1. Collect namespaces from all context URIs (`#` or `/` split).
2. Derive alias from last path segment (`_alias_from_namespace`).
3. Collisions → `p0`, `p1`, …

**Known quirk:** Literal strings in object position (e.g. `"true"`, `"Adam Amrani"`) can produce spurious “namespaces” and junk prefixes like `"true": "true"` in real runs — see §12.

`uris_to_prefix_block()` exists but is **not** inserted into prompts; prefixes appear only inside JSON.

### 4.5 Token optimization

| Strategy | Present? |
|----------|----------|
| Schema top-5 | Yes |
| Triple cap | No |
| Summarization of triples | No |
| System/user split (static in system) | Yes |

**Planned / not implemented:** explicit token budget or truncation policy.

### 4.6 Readability

- JSON `indent=2`, `ensure_ascii=False`
- User message uses markdown fence ` ```json ` around context only

---

## 5. Ontology-aware Prompt Engineering

### 5.1 Mechanism layers

| Layer | Type | Content |
|-------|------|---------|
| L1 Domain model | Static system text | `ONTOLOGY OVERVIEW` |
| L2 Traversal grammar | Static system text | `REIFICATION PATTERNS` |
| L3 Retrieved schema | Dynamic JSON | Classes/properties + comments + domain/range |
| L4 Retrieved triples | Dynamic JSON | Instance evidence (SELECT only) |
| L5 Closed URI world | User rules | Enumerated allow-list by reference |
| L6 Query shape | System + JSON template | SELECT DISTINCT vs COUNT |

### 5.2 Comparison to naive RAG

| Naive RAG | This Prompt Builder |
|-----------|---------------------|
| Unstructured text chunks | Typed JSON fields + ontology recipes |
| Open predicate vocabulary | Schema candidates + triple URI closure |
| Single-hop assumption | Explicit reification patterns |
| Free-form SPARQL | Shape constraints (DISTINCT, COUNT, LIMIT) |

### 5.3 Symbolic → LLM transformation model

```mermaid
flowchart LR
    RDF[RDF Graph]
    EL[Entity URIs]
    SCH[Schema URIs + enrichment]
    TR[1-hop triples]

    RDF --> TR
    EL --> CTX[JSON context]
    SCH --> CTX
    TR --> CTX

    STATIC[Ontology blocks] --> SYS[System prompt]
    CTX --> USR[User prompt]
    Q[Question text] --> USR

    SYS --> LLM[OpenAI chat]
    USR --> LLM
    LLM --> SPARQL[SPARQL string]
```

The LLM performs **symbolic pattern completion** constrained by (a) explicit paths, (b) allowed URIs, and (c) query-type grammar.

---

## 6. WITHOUT COUNT vs WITH COUNT

Dispatcher: `build_prompt(..., question_type, ...)`.

| Aspect | `single_hop` (WITHOUT COUNT) | `single_hop_count` (WITH COUNT) |
|--------|------------------------------|----------------------------------|
| System opening | “SELECT query … retrieves a value” | “SPARQL COUNT query” |
| Additional rules | SELECT DISTINCT, LIMIT 1 | COUNT DISTINCT, template, anchor typing guidance |
| `triples` in JSON | Populated | **Always `[]`** |
| `count_template` in JSON | Absent | Present |
| User instruction | “SELECT query” | “COUNT query following template” |
| URI closure includes triples | Yes | No |
| Triple retriever in pipeline | Runs | Runs but triples **discarded** at prompt stage |
| `sparql_generator` fallback on failure | `fallback_llm_response` allowed | **No** fallback |

### 6.1 WITHOUT COUNT — reasoning profile

**Sub-categories** (orchestrator): boolean vs lookup both use **`single_hop`** — no separate prompt template for ASK/boolean.

| Task | Prompt support |
|------|----------------|
| Lookup value (postal code, date, label) | SELECT DISTINCT + reification patterns |
| Boolean | Same SELECT shape (not `ASK { }`) — **planned / not specialized** |

**Variable selection:** Model chooses `?var` for the requested answer; system says bind “the requested value.”

**Evidence:** Triples + schema + anchor.

### 6.2 WITH COUNT — reasoning profile

**Detection:** phrases like “how many”, “number of” → `single_hop_count`.

**Count target vs anchor** (system text):

| Anchor kind | Intended SPARQL start |
|-------------|------------------------|
| INSTANCE | Anchor as subject of first pattern — local COUNT |
| CLASS | `?x rdf:type <CLASS_URI> .` — global class COUNT |

**JSON gap:** `operational_type` is **not** in `anchor_entity` JSON, so the model must infer instance vs class from URI position and question.

**`select_count_template()` implementation:**

```python
return (
    "SELECT (COUNT(DISTINCT ?x) AS ?count)\n"
    "WHERE {\n"
    "    -- write minimum triple patterns here --\n"
    "}"
)
```

**Dead code (defined, unused):** `_COUNT_TEMPLATE_A`, `_COUNT_TEMPLATE_B` with `<ANCHOR_URI>`, `<PROPERTY_URI>`, `<CLASS_URI>` placeholders.

**Inconsistency:** System `ADDITIONAL RULES (COUNT)` instructs replacing placeholders that **do not appear** in the live `count_template`. The model must invent WHERE body patterns from schema + question.

**DISTINCT:** Required in system, user rule 4, and template string.

### 6.3 Side-by-side: CRITICAL RULES

| Rule theme | WITHOUT COUNT | WITH COUNT |
|------------|---------------|------------|
| Anchor URI exactness | Rule 1 | Rule 1 |
| URI allow-list | + triples | schema + entities only |
| COUNT form | — | Rule 4 (mandatory) |
| Minimality | — | Rule 6 |

---

## 7. Hallucination Reduction Through Prompt Design

### 7.1 Why hallucinations occur

| Cause | Example |
|-------|---------|
| Open-world prior | Model invents `covid:hasCity` on person |
| Text–URI alignment error | Question says “adam amrani 3”, anchor is another URI |
| Path compression | Single triple for household address |
| Predicate synonym drift | `hasContactWith` vs `hasContact` |

### 7.2 Mitigations implemented in prompts

| Strategy | Mechanism |
|----------|-----------|
| Ontology grounding | Overview + reification patterns |
| Schema restriction | `schema_candidates` + rule 2 |
| Evidence grounding | `triples` arrays (SELECT) |
| Predicate filtering | Upstream whitelist in retrieval; prompt URI closure |
| Explicit SPARQL constraints | SELECT DISTINCT / COUNT DISTINCT |
| URI guidance | `anchor_entity.uri` mandatory |
| Prefix closure | `context.prefixes` |

### 7.3 What prompts cannot prevent

| Risk | Reason |
|------|--------|
| Wrong anchor chosen upstream | Prompt faithfully uses wrong URI |
| Missing triple in context | 1-hop cap / filter |
| UNION / disjunction errors | No explicit UNION template |
| Junk prefixes | `extract_prefixes` on literals |

---

## 8. Prompt Templates

### 8.1 External template files

**None.** There are no `.j2`, `.txt`, or YAML template files for single-hop prompts.

### 8.2 Inline template constants (`prompt_builder.py`)

| Symbol | Role | Used in production? |
|--------|------|---------------------|
| `_ONTOLOGY_OVERVIEW` | System domain block | **Yes** |
| `_REIFICATION_PATTERNS` | System traversal block | **Yes** |
| `_GENERATION_RULES_SHARED` | System rules | **Yes** |
| `_COUNT_TEMPLATE_A` | Instance-anchored COUNT skeleton | **No** (dead code) |
| `_COUNT_TEMPLATE_B` | Class-anchored COUNT skeleton | **No** (dead code) |
| `CITY_FILTER_PATTERN` | User append for city | Only if `extracted_literals` passed |
| `select_count_template()` return value | `count_template` in JSON | **Yes** (minimal skeleton) |

### 8.3 Placeholders

| Placeholder | In live `count_template`? |
|-------------|-------------------------|
| `<ANCHOR_URI>` | **No** |
| `<PROPERTY_URI>` | **No** |
| `<CLASS_URI>` | **No** |
| `-- write minimum triple patterns here --` | **Yes** (comment inside WHERE) |

### 8.4 Helper formatters (legacy / auxiliary)

| Function | Output style | Called by `build_prompt`? |
|----------|--------------|---------------------------|
| `_format_schema_candidates` | Markdown | **No** |
| `_format_other_entities` | Markdown | **No** |
| `uris_to_prefix_block` | SPARQL PREFIX lines | **No** (prefixes only in JSON) |

### 8.5 `__main__` demo block

`prompt_builder.py` bottom section constructs synthetic `EntityLinkingResult`, schema, triples and prints both prompt types — useful for inspection:

```powershell
.\venv_kgqa\Scripts\python.exe prompt_builder.py
```

---

## 9. Important Files and Functions

### 9.1 `System/prompt_builder.py` (sole single-hop prompt module)

| Symbol | Role |
|--------|------|
| `PipelineStopException` | Stop pipeline if EL failed |
| `build_prompt` | **Entry point** — dispatch + prefix extraction |
| `build_prompt_single_hop` | WITHOUT COUNT prompts |
| `build_prompt_single_hop_count` | WITH COUNT prompts |
| `_build_context_json` | JSON evidence serialization |
| `extract_prefixes` / `uris_to_prefix_block` | Namespace → alias |
| `select_count_template` | COUNT skeleton string |
| `append_city_filter_prompt_parts` | City 3-hop instruction |
| `_collect_all_uris` | URI gathering for prefixes |
| `_extract_uris_from_triple` | Parse `<uri>` tokens |

**Inputs:** `question`, `question_type`, `EntityLinkingResult`, `list[SchemaCandidate]`, `list[str]` triples  
**Outputs:** `dict` with keys `"system"`, `"user"`

### 9.2 Upstream integrators

| File | Interaction |
|------|-------------|
| `test_pipeline_single_hop.py` | Calls `build_prompt` after EL, schema, triples |
| `scripts/run_kgqa_full_eval.py` | Batch eval (reuses pipeline helpers) |

### 9.3 Upstream data producers (not prompt code)

| File | Provides |
|------|----------|
| `entity_linking/pipeline_orchestrator.py` | EL traces, `anchor_entity`, `final_entities` |
| `schema_retrieval/schema_retriever.py` | Schema candidates |
| `schema_retrieval/schema_enricher.py` | `enrichment` on candidates |
| `schema_retrieval/triple_retriever.py` | Filtered 1-hop triples |

### 9.4 Downstream

| File | Interaction |
|------|-------------|
| `sparql_generator.py` | `generate_sparql(system, user)` |

### 9.5 Related documentation (not loaded into prompts)

| File | Content |
|------|---------|
| `dictionnaire/SEMANTIC_NOTES.md` | `isFreeSymptom` + negation semantics |
| `README_SINGLE_HOP_PIPELINE.md` | Pipeline §7 overview |

### 9.6 Explicitly out of scope

| File | Reason |
|------|--------|
| `multi_hop/prompt_builder_multihop.py` | Multi-hop path |
| `multi_hop/prompt_builder_multihop_count.py` | Multi-hop COUNT |

---

## 10. Examples of Complete Prompts

Examples below are taken from **`test_sparql_results.jsonl`** (pipeline run artifacts). Line breaks shown for readability; stored form uses `\n` escapes.

---

### 10.1 WITHOUT COUNT — postal code lookup

#### Metadata

| Field | Value |
|-------|-------|
| Original question | What postal code is associated with the household of person adam amrani 3, obtained through their household and address? |
| `question_type` | `single_hop` |
| Anchor URI | `http://ontology.eil.utoronto.ca/icity/Person/person_adam_amrani_2` |
| Note | Question mentions “adam amrani **3**” but anchor URI is `person_adam_amrani_**2**` — illustrates EL/prompt tension |

#### System prompt (structure)

1. Role: SPARQL SELECT for single-hop value  
2. Full `_ONTOLOGY_OVERVIEW`  
3. Full `_REIFICATION_PATTERNS` (includes household → address → postal code path)  
4. `_GENERATION_RULES_SHARED`  
5. `ADDITIONAL RULES (SELECT)` — DISTINCT, LIMIT 1, prefixes  

#### User prompt — CONTEXT JSON (abridged)

```json
{
  "prefixes": {
    "person": "http://ontology.eil.utoronto.ca/icity/Person/",
    "icontactow": "http://ontology.eil.utoronto.ca/icontact.owl#",
    "household": "http://ontology.eil.utoronto.ca/icity/Household/",
    "covid": "http://ontology.eil.utoronto.ca/icity/COVID#",
    "gcishelter": "http://ontology.eil.utoronto.ca/GCI/Shelters/GCI-Shelters.owl#"
  },
  "anchor_entity": {
    "uri": "http://ontology.eil.utoronto.ca/icity/Person/person_adam_amrani_2",
    "label": "Adam Amrani"
  },
  "other_entities": [
    {
      "uri": "http://ontology.eil.utoronto.ca/icity/Person/person_adam_amrani_3",
      "label": "person adam amrani 3"
    },
    {
      "uri": "http://ontology.eil.utoronto.ca/icontact.owl#hasPostalCode",
      "label": "postal code"
    }
  ],
  "schema_candidates": [
    {
      "uri": "http://ontology.eil.utoronto.ca/icity/Person/Person",
      "label": "Person",
      "type": "class",
      "comment": "Represents person in the COVID knowledge graph."
    },
    {
      "uri": "http://ontology.eil.utoronto.ca/icontact.owl#hasPostalCode",
      "label": "has postal code",
      "type": "property",
      "comment": "Relates an address to its postal code."
    },
    {
      "uri": "http://ontology.eil.utoronto.ca/icity/Household/isMemberOfHousehold",
      "label": "is member of household",
      "type": "property"
    }
  ],
  "triples": [
    ["http://ontology.eil.utoronto.ca/icity/Person/person_adam_amrani_2",
     "http://ontology.eil.utoronto.ca/icity/Household/isMemberOfHousehold",
     "http://ontology.eil.utoronto.ca/GCI/Shelters/GCI-Shelters.owl#household_family_0001"]
  ]
}
```

*(Full run includes ~16 triple rows.)*

#### User prompt — tail

```text
QUESTION:
What postal code is associated with the household of person adam amrani 3, obtained through their household and address?

INSTRUCTION:
Generate a SPARQL SELECT query to answer the question above.
CRITICAL RULES — you MUST follow these exactly:
1. Use the EXACT anchor entity URI provided in `context.anchor_entity.uri` ...
...
5. Return ONLY the SPARQL query, no explanation, no markdown.
```

#### Expected reasoning behavior

- Model should use **reification pattern 4** (household → address → `hasPostalCode`), not a direct person–city edge.
- Successful run produced:

```sparql
SELECT DISTINCT ?postalCode WHERE {
  <http://.../person_adam_amrani_3> household:isMemberOfHousehold ?household .
  ?household icontactow:hasAddress ?address .
  ?address icontactow:hasPostalCode ?postalCode .
}
LIMIT 1
```

(Model used `person_adam_amrani_3` from `other_entities` despite anchor `_2` — shows rule 1 vs question text tension.)

---

### 10.2 WITH COUNT — SeniorPerson ∪ PersonAtRisk

#### Metadata

| Field | Value |
|-------|-------|
| Question | How many individuals belong to at least one of the categories SeniorPerson or PersonAtRisk? |
| `question_type` | `single_hop_count` |
| Anchor | `http://ontology.eil.utoronto.ca/icity/COVID#PersonAtRisk` |

#### User prompt — distinguishing JSON fields

```json
{
  "schema_candidates": [
    { "uri": "http://ontology.eil.utoronto.ca/icity/COVID#SeniorPerson", "type": "class", ... },
    { "uri": "http://ontology.eil.utoronto.ca/icity/Person/Person", "type": "class", ... }
  ],
  "triples": [],
  "count_template": "SELECT (COUNT(DISTINCT ?x) AS ?count)\nWHERE {\n    -- write minimum triple patterns here --\n}"
}
```

#### User CRITICAL RULES (COUNT-specific)

Includes rules 4 (`COUNT(DISTINCT ?x)`), 6 (minimum patterns), and omits triples from allow-list.

#### Expected reasoning behavior

- Disjunction over two classes → `UNION` of two `rdf:type` patterns.
- Produced SPARQL (actual):

```sparql
SELECT (COUNT(DISTINCT ?x) AS ?count)
WHERE {
    { ?x rdf:type covid:PersonAtRisk . }
    UNION
    { ?x rdf:type covid:SeniorPerson . }
}
```

---

### 10.3 Synthetic demo (`prompt_builder.py` `__main__`)

**Question (SELECT):** `What is the health state of person amina chraibi 2?`  
**Question (COUNT):** `How many individuals are linked to person amina chraibi 2 through hasContact?`

Uses hard-coded schema + 3 triples; prints full system/user to stdout when script is run locally.

---

## 11. Diagnostics and Debugging

### 11.1 Prompt inspection

| Method | Command / location |
|--------|-------------------|
| Pipeline artifact | `test_sparql_results.jsonl` fields `system_prompt`, `user_prompt` |
| Single-shot print | `test_pipeline_single_hop.py` prints `--- SYSTEM PROMPT ---` / `--- USER PROMPT ---` |
| Module demo | `python prompt_builder.py` |

### 11.2 Serialized context traces

The fenced JSON block in `user_prompt` **is** the serialized context trace. Parse it by extracting content between ` ```json ` and ` ``` `.

### 11.3 Logging

| Component | Logger | Tags |
|-----------|--------|------|
| Prompt Builder | — | **No dedicated logger** in `prompt_builder.py` |
| Downstream | `sparql_generator` | `[sparql_generation]`, `[sparql_fallback]` |
| Upstream | `triple_retriever`, `schema_retriever` | `[triples_retrieval]`, `[schema_retrieval]` |

### 11.4 Common failure modes

| Symptom | Likely cause |
|---------|----------------|
| Hallucinated predicate | URI not in schema/triples; rule 2 violated |
| Wrong person URI | Anchor vs other_entities vs question mismatch |
| Missing postal code path | Model ignored `REIFICATION PATTERNS` |
| COUNT without DISTINCT | Rule violation; correction pass may fix |
| Huge user prompt | Unbounded triple list |
| City filter missing | `extracted_literals` not passed to builder |

### 11.5 `PipelineStopException`

Raised when `entity_result.status == "failure"` — **no prompt built**.

---

## 12. Known Limitations

| Limitation | Detail |
|------------|--------|
| **Token growth** | All filtered triples included; no summarization |
| **No NL triple verbalization** | URI arrays only — burden on LLM URI literacy |
| **Schema cap at 5** | May drop gold property/class from rank 6–10 |
| **Domain/range truncation** | Only first domain/range URI serialized |
| **COUNT template vs instructions** | System mentions placeholders; template has none; `_COUNT_TEMPLATE_A/B` unused |
| **Anchor type not in JSON** | Instance vs class COUNT guidance is textual only |
| **Triples dropped for COUNT** | No instance evidence even when retrieved |
| **Boolean questions** | Same as lookup SELECT; no `ASK` template |
| **Negation / isFreeSymptom** | Documented in `SEMANTIC_NOTES.md`, **not** in prompt |
| **City filter** | Implemented in helper, **not wired** via `build_prompt()` |
| **constraints_and_literals** | EL produces; **not** in prompt |
| **Prefix noise** | `extract_prefixes` on literal objects (e.g. `"true": "true"`) |
| **Markdown formatters dead** | `_format_*` functions unused |
| **Retrieval dependency** | Prompt quality ceiling = EL + schema + triple quality |
| **No prompt-level validation** | No JSON schema check before LLM call |
| **Correction pass lacks context** | `correct_sparql` does not receive original JSON context (only failed query + error) |

---

## 13. Relationship With Downstream Modules

### 13.1 SPARQL generation (`sparql_generator.py`)

```python
sparql = generate_sparql(
    system_prompt=prompt_package["system"],
    user_prompt=prompt_package["user"],
)
```

Prompt quality directly affects:

- Valid PREFIX usage
- Correct anchor binding
- Path length and predicate choice

### 13.2 SPARQL validation and repair

| Stage | Uses prompt context? |
|-------|---------------------|
| `execute_sparql` | No — rdflib only |
| `correct_sparql` | **No** — question + failed SPARQL + error message only |

Implication: correction may re-introduce hallucinations unless the error message steers fixes.

### 13.3 Semantic fallback

| `question_type` | On persistent failure |
|-----------------|----------------------|
| `single_hop` | `fallback_llm_response(question)` — **general knowledge, no KG context** |
| `single_hop_count` | Status `failed` — **no** fallback answer |

### 13.4 Impact summary

| Dimension | High-quality prompt effect |
|-----------|----------------------------|
| SPARQL correctness | Closed URIs + patterns → valid syntax and local structure |
| Execution success | Reification rules → fewer empty/wrong joins |
| Hallucination rate | Reduced but not eliminated (see §12) |
| Robustness | Sensitive to anchor errors and triple noise |

---

## Appendix A — JSON context field reference

| Field | Type | SELECT | COUNT |
|-------|------|--------|-------|
| `prefixes` | `dict[str,str]` | ✓ | ✓ |
| `anchor_entity` | `{uri, label}` | ✓ | ✓ |
| `other_entities` | `[{uri, label}]` | ✓ | ✓ |
| `schema_candidates` | `list[object]` (≤5) | ✓ | ✓ |
| `triples` | `list[list[str]]` (3 URIs) | ✓ | always `[]` |
| `count_template` | `str` | — | ✓ |

---

## Appendix B — Question type routing

| Detected pattern | `question_type` | Builder function |
|------------------|-----------------|------------------|
| “how many”, “number of”, … | `single_hop_count` | `build_prompt_single_hop_count` |
| Otherwise | `single_hop` | `build_prompt_single_hop` |

Orchestrator may also label `A_boolean`, `A_lookup`, `B_count` in traces; prompt dispatch uses the **`single_hop*` strings** above.

---

*End of document.*
