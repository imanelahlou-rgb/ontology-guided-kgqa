# Single-Hop KGQA Pipeline (Without COUNT)

Technical reference for the **single-hop, non-aggregation** path: boolean and lookup questions answered with a **SELECT** SPARQL query over one reasoning hop (entity linking → schema/triples → LLM SPARQL).

**Project root:** `C:\Users\DELL\Desktop\Systeme_QAbased_on_KG\System`

> **Note:** The repository folder is `Systeme_QAbased_on_KG` (no underscore between `QA` and `based`). There is no separate `single_hop/` package; orchestration lives in shared modules listed below.

---

## 1. Overview

### What it does

The pipeline takes a natural-language question, links entities to the COVID KG, retrieves relevant schema and 1-hop triples around the anchor, builds an LLM prompt, generates and executes SPARQL, and returns a value answer (date, label, city name, postal code, etc.).

### When it is triggered

| Signal | Location | Rule |
|--------|----------|------|
| Primary (integration tests) | `test_pipeline_single_hop.py` → `detect_question_type()` | Returns `single_hop` unless the question contains `how many` or `number of` → then `single_hop_count` |
| Optional module | `question_type_detector` (if installed) | First callable among `detect_question_type`, `question_type_detector`, `run`, `predict` |
| Orchestrator logging | `entity_linking/pipeline_orchestrator.py` → `_detect_question_category()` | `A_boolean` if question starts with auxiliaries (`is`, `are`, `does`, …); else `A_lookup` when no COUNT pattern |
| COUNT exclusion | Same orchestrator | Regex `\b(how many|total number|count(?: of)?|number of)\b` → `B_count` (COUNT pipeline, not this doc) |

Multi-hop questions are **not** handled here; they use `multi_hop/pipeline.py` after decomposition.

### End-to-end flow

```mermaid
flowchart LR
  Q[Question] --> EL[Entity linking]
  EL --> SR[Schema retrieval]
  SR --> TR[Triple retrieval]
  TR --> PB[prompt_builder.build_prompt]
  PB --> SG[sparql_generator.run_sparql_pipeline]
  SG --> A[Answer]
```

---

## 2. Input / Output

| Stage | Input | Output |
|-------|--------|--------|
| **Question** | UTF-8 string, e.g. *"What is the birth date of Adam Alaoui?"* | — |
| **Entity linking** | Full question | `EntityLinkingResult`: `status`, `anchor_entity` `{mention, uri, label}`, `other_entities[]` |
| **Schema retrieval** | Question + anchor + resolved entities | `list[SchemaCandidate]` (top enriched candidates) |
| **Triple retrieval** | Anchor URI + schema property/class URIs | `list[str]` triple lines: `"<s> <p> <o>"` |
| **SPARQL pipeline** | `question_type="single_hop"`, prompt package, `rdflib.Graph` | `dict`: `status` ∈ `{success, corrected, fallback}`, `sparql`, `answer` (rdflib result or fallback text) |
| **Final answer** | Decoded from SPARQL bindings | Plain string (one value per line if multiple bindings) |

**Failure stop:** `build_prompt()` raises `PipelineStopException` if `entity_result.status == "failure"`.

---

## 3. Module-by-module execution order

### 3.1 Entity extraction — `entity_extraction/hybrid_extractor.py`

| | |
|---|---|
| **Role** | Hybrid mention extraction: rule spans, optional ERNIE NER, dictionary surfaces, literal injection. |
| **Key entry points** | `extract_mentions_hybrid()`, `extract_spans_for_chroma_retrieval()` |
| **Parameters** | `enable_rule_based` / `enable_ernie` default from `entity_extraction/config.py`; orchestrator calls with `enable_ernie=False` |
| **Input** | Raw question string |
| **Output** | `list[CandidateSpan]` for Chroma + payload with `final_mentions`, `extracted_literals` |

Notable behaviors:

- **Does-pattern subjects:** `_extract_does_pattern_mentions()` for *"Does X exhibit/have …"*.
- **CamelCase classes:** `_extract_camelcase_mentions()`.
- **Literals:** `extract_literal_entities()` from `literal_extractor.py` (cities, sex, symptoms, test outcomes).
- **Dictionary fast path:** `scan_dictionary_surfaces()` → spans tagged `rule:kg_dictionary`.

```301:318:c:\Users\DELL\Desktop\Systeme_QAbased_on_KG\System\entity_extraction\hybrid_extractor.py
def extract_mentions_hybrid(
    question: str,
    debug: bool = False,
    enable_rule_based: bool | None = None,
    enable_ernie: bool | None = None,
    *,
    ernie_extractor: ErnieMentionExtractor | None = None,
) -> dict[str, Any]:
    """
    Extract mentions from rule-based spans, optional NER, merge, normalize, filter, and dedupe.
    ...
```

---

### 3.2 Literal extraction — `entity_extraction/literal_extractor.py`

| | |
|---|---|
| **Role** | Surface-map matching for non-anchor literals (not sent through Chroma as instance anchors). |
| **Function** | `extract_literal_entities(question: str) -> list[dict]` |
| **Matching** | Longest surface first; keys in `LITERAL_SURFACE_MAP` (Casablanca, Rabat, male/female, cough, positive/negative, …) |
| **Output fields** | `surface_form`, `uri`, `label`, `node_type="literal"`, `sparql_ref` |

---

### 3.3 Entity linking orchestrator — `entity_linking/pipeline_orchestrator.py`

| | |
|---|---|
| **Class / method** | `EntityLinkingPipelineOrchestrator.run(question, kg_graph=None)` |
| **Key parameters** | `top_k=5` (Chroma candidates per span); `CrossEncoderRerankConfig` from `entity_linking/config.py` |
| **Thresholds (cross-encoder)** | `ce_min_score_instance=-6.0`, `class=-10.0`, `property=-7.0`; `ambiguity_margin_threshold=0.04` (env-overridable); `minimum_top1_confidence` from config |
| **Input** | Question |
| **Output** | Large trace dict: `final_entities`, `anchor_entity`, `constraints_and_literals`, rerank/KG validation traces, `status` |

**Execution steps inside `run()`:**

1. Normalize + constraint spans (`build_preprocess_result`).
2. Hybrid extraction → functional typing (`SpanFunctionalTyper.type_spans`).
3. Chroma retrieval (instance / class / property channels; dictionary direct skip CE).
4. `rerank_span_candidates()` per span.
5. Structural disambiguation if triggered.
6. `collect_final_useful_entities()` + `AnchorSelector.select_anchor()`.

Category detection (logging only for single-hop path):

```168:176:c:\Users\DELL\Desktop\Systeme_QAbased_on_KG\System\entity_linking\pipeline_orchestrator.py
def _detect_question_category(question: str) -> str:
    q = (question or "").strip()
    if not q:
        return "undetected"
    if _COUNT_PATTERN.search(q):
        return "B_count"
    if _BOOLEAN_PATTERN.match(q):
        return "A_boolean"
    return "A_lookup"
```

---

### 3.4 Cross-encoder reranking — `entity_linking/cross_encoder_reranker.py`

| | |
|---|---|
| **Function** | `rerank_span_candidates(question, span_text, candidates, …)` |
| **Model** | Default `cross-encoder/ms-marco-MiniLM-L-6-v2` (`KGQA_CROSS_ENCODER_MODEL_NAME`) |
| **Scoring** | CE score + optional Chroma blend; post-rerank margin/ confidence gates; KG validation via `validate_candidates_against_active_kg()` |
| **Input** | Span text + Chroma candidate dicts |
| **Output** | Per-span payload: `top1_uri`, `candidates_after_kg_validation`, `post_rerank_validation_status` |

Generic instance demotion: `is_polluting_instance()` demotes URI fragments like `Manifestation_*` unless the question mentions them.

---

### 3.5 Schema retrieval — `schema_retrieval/schema_retriever.py`

| | |
|---|---|
| **Class / method** | `SchemaRetriever.retrieve_schema(question, anchor_entity, resolved_entities, top_k_dense=50, top_k_final=10)` |
| **Role** | Dense retrieval of class/property candidates aligned to the question and linked entities. |
| **Output** | Ranked schema candidates (enriched by `SchemaEnricher.enrich()` in the test harness). |

---

### 3.6 Triple retrieval — `schema_retrieval/triple_retriever.py`

| | |
|---|---|
| **Class / method** | `TripleRetriever.retrieve(question, anchor_entities, schema_candidates)` |
| **Role** | 1-hop BFS from anchor URI(s), filtered by whitelist / relevance. |
| **Output** | `filtered_triples` as `(subject, predicate, object)` tuples |

---

### 3.7 Prompt construction — `prompt_builder.py`

| | |
|---|---|
| **Dispatcher** | `build_prompt(question, question_type, entity_result, schema_candidates, triples)` |
| **Single-hop builder** | `build_prompt_single_hop()` |
| **Input** | Anchor URI, other entities, schema candidates, formatted triples, PREFIX map |
| **Output** | `{"system": str, "user": str}` |

Rules enforced in prompts:

- `SELECT DISTINCT ?var` + `LIMIT 1` for single values.
- Use **exact** anchor URI from context (no guessing).
- City filter block via `append_city_filter_prompt_parts()` when a city literal is linked.

```325:345:c:\Users\DELL\Desktop\Systeme_QAbased_on_KG\System\prompt_builder.py
def build_prompt_single_hop(
    question: str,
    entity_result: EntityLinkingResult,
    schema_candidates: list[SchemaCandidate],
    triples: list[str],
    prefixes: dict[str, str],
    extracted_literals: list[dict] | None = None,
) -> dict[str, str]:
    """Build system and user prompts for single-hop SELECT query generation."""
    system_prompt = (
        "You are a SPARQL query generator for a COVID-19 ontology.\n"
        "Generate exactly one valid SPARQL SELECT query that retrieves a value "
        ...
```

---

### 3.8 SPARQL generation — `sparql_generator.py`

| | |
|---|---|
| **Function** | `run_sparql_pipeline(question, question_type, prompt_package, graph)` |
| **LLM** | `generate_sparql()` → OpenAI chat, `temperature=0.0`, model from `OPENAI_CHAT_MODEL` or `gpt-4o` |
| **Execution** | `execute_sparql(sparql, graph)` → `(success, results, error_message)` |

---

## 4. SPARQL generation logic

1. **Generate** SPARQL from system + user prompts (`generate_sparql`).
2. **Execute** on `covid_inferred.ttl` (loaded in test harness from `Application/ontology/covid_inferred.ttl`).
3. On failure → **`correct_sparql()`** (second LLM pass with error message).
4. On second failure → for `question_type == "single_hop"` only → **`fallback_llm_response()`** (natural language, no SPARQL).

COUNT types (`single_hop_count`) do **not** get fallback (see COUNT README).

---

## 5. Error handling and fallback strategy

| Condition | Behavior |
|-----------|----------|
| Empty question | Orchestrator `errors: ["empty_question"]`, `status: failure` |
| No anchor | `no_valid_instance_or_class_anchor_found`; linking may be `partial_success` |
| SPARQL syntax/runtime error | One correction attempt via `correct_sparql()` |
| Corrected query still fails | **`fallback_llm_response`** for `single_hop` only |
| Entity linking `failure` | `PipelineStopException` before prompt build |
| Low CE confidence / ambiguous span | Span rejected or flagged in `persistent_ambiguity` |

---

## 6. Worked example

**Question:** *"What is the birth date of Adam Alaoui?"* (`test_multihop` dataset T05 is multi-hop; single-hop birth-date questions follow the same linking + SELECT pattern.)

| Step | Result |
|------|--------|
| 1. `detect_question_type` | `single_hop` |
| 2. Entity linking | Anchor: `person_adam_alaoui_3` (instance) |
| 3. Schema / triples | Properties around `schema1:birthDate`, time reification |
| 4. Prompt | SELECT shape; anchor URI fixed in JSON context |
| 5. SPARQL (illustrative) | `SELECT ?answer WHERE { <person_adam_alaoui_3> schema1:birthDate ?hop1 . ?hop1 time:inXSDDate ?answer . }` |
| 6. Answer | `2020-04-18` (after binding decode) |

**City example (literal + 3-hop in prompt):** *"In which city does Adam Alaoui reside?"* — literals `Rabat` inject `append_city_filter_prompt_parts`; triples guide `isMemberOfHousehold` → `hasAddress` → `hasCity`.

---

## 7. Known limitations

- **Prompt-dependent semantics:** Negation (`isFreeSymptom`), boolean ASK vs SELECT, and reification are guided by `SEMANTIC_NOTES.md`, not a deterministic compiler.
- **No guaranteed URI resolver:** LLM must obey context URIs; hallucination possible if schema/triple context is thin.
- **Heavy cold start:** Chroma + cross-encoder + optional ERNIE load cost.
- **COUNT / multi-hop:** Mis-routed COUNT questions need `single_hop_count` or multi-hop COUNT pipelines.
- **Address literals:** Quality depends on Chroma address collection and label decomposition.
- **Orchestrator vs test type detection:** `_detect_question_category()` and `detect_question_type()` can disagree slightly on edge phrasing.

---

## Reference entry point

Integration harness: `test_pipeline_single_hop.py` — `main()` loads eval JSONL, runs the five stages, writes `test_sparql_results.jsonl`.

Extended design notes: `README_SINGLE_HOP_PIPELINE.md` (dictionary build, Chroma indexing, sub-category A/B comparison).
