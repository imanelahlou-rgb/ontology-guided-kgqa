# Single-Hop KGQA Pipeline (Current Implementation)

This document is the technical reference for the current single-hop pipeline in this repository, including:

- **Sub-category A**: single-hop **without aggregation** (boolean/lookup)
- **Sub-category B**: single-hop **with aggregation** (COUNT/total)

Primary runtime path (today):

1. `entity_linking/pipeline_orchestrator.py` (entity extraction + linking)
2. `schema_retrieval/schema_retriever.py` (+ `schema_retrieval/schema_enricher.py`)
3. `schema_retrieval/triple_retriever.py`
4. `prompt_builder.py`
5. `sparql_generator.py`

## Category Signal (A vs B) and COUNT Detection

- Orchestrator-level question category logging is now in `EntityLinkingPipelineOrchestrator.run()`:
  - `A_boolean`
  - `A_lookup`
  - `B_count`
- Detection location: `entity_linking/pipeline_orchestrator.py` via `_detect_question_category()`, regex on:
  - `how many`, `total number`, `count`, `count of`, `number of` -> `B_count`
  - boolean auxiliaries (`is/are/does/...`) -> `A_boolean`
  - otherwise -> `A_lookup`
- Additional count detection also exists in:
  - `entity_linking/anchor_selector.py` via `is_count_question()` (used to force class anchor selection for count questions)
  - `test_pipeline_single_hop.py` via `detect_question_type()` fallback (`single_hop_count` vs `single_hop`)

Negation + COUNT interaction:

- Negation pattern handling exists in `entity_linking/span_functional_typer.py` (`NEGATION_PROPERTY_PATTERNS` and `typing_reason="negation_pattern_match"`), primarily serving **A boolean** NO/symptom-free questions.
- For **B count** with negation (example: "How many people have no symptoms?"), the system can detect count intent, but compositional semantics (COUNT + negation + state disambiguation) is not explicitly specialized. It depends on prompt/schema context and can be brittle.

---

## 1) Dictionary Construction (Steps 1-4)

Shared for **A** and **B** (same dictionary and aliases).

### Step 1: KG extraction

- File: `dictionnaire/build_dict_from_kg.py`
- Signature: `def main() -> None`
- Output: `dictionnaire/kg_dict_step1_kg.jsonl`
- Current size: `7737` lines
- Whitelist source used by the script: `../NL and SPARQL template/kgqa_whitelist.py`

### Step 2: Dataset alias enrichment

- File: `dictionnaire/enrich_dict_from_dataset.py`
- Signature: `def main() -> None`
- Inputs:
  - `dictionnaire/kg_dict_step1_kg.jsonl`
  - `../NL and SPARQL template/eval_set_1.jsonl`
  - `../NL and SPARQL template/eval_set_2.jsonl`
- Output: `dictionnaire/kg_dict_step2_dataset.jsonl`
- Current size: `7737` lines

### Step 3: LLM alias enrichment

- File: `dictionnaire/enrich_dict_from_llm.py`
- Signature: `def main() -> None`
- Input: `dictionnaire/kg_dict_step2_dataset.jsonl`
- Output: `dictionnaire/kg_dict_step3_llm.jsonl`
- Current size: `7737` lines

### Step 4: Merge + lemmatization

- File: `dictionnaire/merge_and_lemmatize.py`
- Signature: `def main() -> None`
- Typical output artifact used by retrieval: `dictionnaire/kg_dictionary.jsonl`
- Current size: `7737` lines

### Shared lemmatization module

- `dictionnaire/lemmatization_shared.py`
- Used across dictionary + retrieval/orchestrator normalization paths.

### CLI (from venv)

```bat
cd System
venv_kgqa\Scripts\python.exe dictionnaire\build_dict_from_kg.py
venv_kgqa\Scripts\python.exe dictionnaire\enrich_dict_from_dataset.py
venv_kgqa\Scripts\python.exe dictionnaire\enrich_dict_from_llm.py
venv_kgqa\Scripts\python.exe dictionnaire\merge_and_lemmatize.py
```

### A vs B

- Same code path and artifacts.
- No divergence at this stage.

---

## 2) Embedding + Chroma Indexing (Step 5 + Address Literals)

Shared for **A** and **B**.

- Main Step 5 file: `dictionnaire/build_chroma_index.py`
  - Signature: `def main() -> int`
  - Collection: `kgqa_entities`
  - Schema metadata: `schema_version = "2A+3b"`
- Address literals index file: `dictionnaire/build_chroma_index_address_literals.py`
  - Signature: `def main() -> int`
  - Collection: `kgqa_entities__address_literals`
  - Schema metadata: `schema_version = "2A+3b_address_literals_v2_label_decomposition"`
- Embedding single source of truth: `dictionnaire/embedding_config.py`
  - `EMBEDDING_MODEL_NAME`
  - `EMBEDDING_MODEL_DIM`
  - `load_embedding_model()`
  - `verify_collection_model(collection)`

Current runtime collection counts observed:

- `kgqa_entities`: `8033`
- `kgqa_entities__address_literals`: `491`

### Runtime guard

- `verify_collection_model()` called in `dictionnaire/span_candidate_retrieval.py` (`ChromaRetriever.__init__`).

### CLI (from venv)

```bat
cd System
venv_kgqa\Scripts\python.exe dictionnaire\build_chroma_index.py --confirm-delete-all-chroma-files
venv_kgqa\Scripts\python.exe dictionnaire\build_chroma_index_address_literals.py --confirm-delete-all-chroma-files
```

### A vs B

- Same index and retrieval infrastructure.

---

## 3) Entity Extraction (Span Extraction)

Core files:

- `entity_extraction/hybrid_extractor.py`
  - `def extract_mentions_hybrid(...) -> dict[str, Any]`
  - `def extract_spans_for_chroma_retrieval(...) -> tuple[list[CandidateSpan], dict[str, Any]]`
- `entity_extraction/span_extractor.py`
  - `class SpanExtractor`
  - `def extract_with_trace(self, question: str) -> dict[str, object]`
- `kg_span_extractor.py`
  - `class KGSpanExtractor`
  - `def extract(self, question: str, debug: Optional[bool] = None) -> List[ExtractedSpan]`
- Rules lexicon: `entity_extraction/span_rules.py`
- Functional typing: `entity_linking/span_functional_typer.py`
  - `def type_spans(self, spans: list[CandidateSpan]) -> list[TypedSpanRecord]`

### Active rules

- Rule-based extraction is active by default (`KGSpanExtractor` + hybrid wrapper).
- ERNIE path exists and is callable; hybrid extractor supports enabling/disabling.

### Newly added `Does X verb...` pattern

- Location: `entity_extraction/hybrid_extractor.py`, `_extract_does_pattern_mentions()`
- Purpose: capture subject mention in interrogative forms (`Does ... have/exhibit/show ...`).
- Serves: **both A and B**, because subject extraction helps entity anchoring regardless of query type.

### Negation pattern detection

- Location: `entity_linking/span_functional_typer.py`, `NEGATION_PROPERTY_PATTERNS`
- Serves: mostly **A boolean NO** questions (e.g., "has no symptoms", "without symptoms").

### Functional typing fallback logic

- Priority in `SpanFunctionalTyper.type_spans()`:
  1. ID patterns -> `instance`
  2. address/date literal patterns -> `literal` or `instance` fallback
  3. exact class alias -> `class`
  4. exact property alias -> `property`
  5. negation pattern -> `property`
  6. default -> `instance`

### A vs B difference

- Explicit aggregation cue detection in extraction itself: **partially indirect**.
  - There is no dedicated "count cue classifier" in span extraction.
  - `dictionnaire/span_candidate_retrieval.py` contains `_detect_sparql_operator()` and `SPARQL_INTENT_OPERATORS` (`how many`, `count`, etc.) and filters those spans as intent markers.
  - Final category decision for runtime tracing is now in `pipeline_orchestrator.py` (`_detect_question_category()`).

---

## 4) Entity Linking (Chroma + Rerank + Disambiguation)

Shared path for **A** and **B**.

### Retrieval

- `dictionnaire/span_candidate_retrieval.py`
  - `class ChromaRetriever`
  - `def retrieve(...) -> list[RetrievedCandidate]`
  - `def retrieve_from_address_literals(...) -> list[RetrievedCandidate]`
  - `def retrieve_candidates_for_spans(...) -> RetrievalResult`
- Notes:
  - Query encoding symmetry uses shared normalizer + embedder wrapper.
  - Address routing via `_looks_like_address_component()` to secondary collection.
  - Top-k defaults controlled by orchestrator (`top_k`, default 5).

### Cross-encoder reranking

- `entity_linking/cross_encoder_reranker.py`
  - `def rerank_span_candidates(...) -> dict[str, Any]`
  - model/config from `entity_linking/config.py` (`CrossEncoderRerankConfig`)
  - computes CE + combined final score + confidence/margin decisions.

### KG validation

- In reranker path:
  - `entity_linking/kg_existence_validator.py` via `validate_candidates_against_active_kg(...)`
  - validation traces include `exists_in_kg`, connectivity, statuses.
- Not a strict schema-domain/range reasoner pass in this boundary stage; this is candidate validation against active KG/dictionary traces.

### Structural disambiguation

- `entity_linking/structural_disambiguation.py`
  - `def apply_structural_disambiguation_to_spans(...) -> list[dict[str, Any]]`
  - Louvain-based cache supported (`compute_louvain_centrality_cache(...)`)
  - Triggered only when ambiguity/low-confidence conditions are met.
  - Skipped when trigger says clear or cache unavailable.

### Anchor selection

- `entity_linking/anchor_selector.py`
  - `class AnchorSelector`
  - `def select_anchor(...) -> dict[str, Any]`
- For count questions, if class exists, it forces class anchor (`count_question_force_class`).

### Ambiguity surfacing + final entity derivation

- In orchestrator result:
  - `persistent_ambiguity`
  - `final_entities`
  - `anchor_entity`

---

## 5) Schema Retriever

**Implemented.**

- File: `schema_retrieval/schema_retriever.py`
- Class: `SchemaRetriever`
- Main signature:
  - `def retrieve_schema(question, anchor_entity=None, resolved_entities=None, top_k_dense=50, top_k_final=10) -> dict[str, Any]`
- Inputs:
  - question text
  - linked anchor entity
  - resolved entities list
- Outputs:
  - ranked schema candidates (classes/properties), with enrichment fields and scores.
- Called in end-to-end script path before triple retrieval.

### A vs B

- More critical for **B** in practice because COUNT often needs reliable class/property selection (`?x a Class`, count target scoping).
- Works for **A** too (lookup/boolean property hints), but B depends on it more for query shape.

---

## 6) Triples Retriever

**Implemented.**

- File: `schema_retrieval/triple_retriever.py`
- Class: `TripleRetriever`
- Main signatures:
  - `def retrieve(question, anchor_entities, schema_candidates) -> dict`
  - internal `_one_hop_bfs`, `_filter`
- Inputs:
  - anchor URI(s)
  - schema candidates (properties/classes)
- Output:
  - filtered 1-hop triples + stats.

### A vs B

- **A lookup/boolean**: often needs concrete value-connected triples.
- **B count**: may rely less on value literals and more on class/property constraints.

---

## 7) Prompt Construction + SPARQL Generation

**Implemented.**

- Prompt builder file: `prompt_builder.py`
  - `def build_prompt(question, question_type, entity_result, schema_candidates, triples) -> dict[str, str]`
  - `def build_prompt_single_hop(...) -> dict[str, str]`
  - `def build_prompt_single_hop_count(...) -> dict[str, str]`
- SPARQL generation file: `sparql_generator.py`
  - `def run_sparql_pipeline(question, question_type, prompt_package, graph) -> dict`
  - uses OpenAI generation + execution + correction/fallback.

### A vs B divergence

- **A (single_hop)**:
  - boolean and lookup both currently routed through single-hop prompt flow (not a strict ASK-only template system).
  - NO/negation semantics relies on `isFreeSymptom` handling and state composition guidance in `dictionnaire/SEMANTIC_NOTES.md`.
- **B (single_hop_count)**:
  - count prompt requires `SELECT (COUNT(DISTINCT ?x) AS ?count)` shape.
  - `DISTINCT` is explicitly requested in count prompt rules.
  - count target resolution depends on selected anchor/schema candidates and prompt grounding.

If both paths share a module:

- `build_prompt()` dispatches by `question_type` (`single_hop` vs `single_hop_count`) and selects the prompt template.

---

## 8) SPARQL Correction + Fallback

**Implemented.**

- File: `sparql_generator.py`
- Signatures:
  - `def execute_sparql(...)`
  - `def correct_sparql(...)`
  - `def fallback_llm_response(...)`
  - `def run_sparql_pipeline(...)`

Behavior:

1. Generate SPARQL
2. Execute
3. If failure -> correction pass
4. If still failure:
   - A (`single_hop`) -> fallback LLM answer
   - B (`single_hop_count`) -> returns failed (no fallback answer)

### A vs B failure handling

- **A** has a fallback path.
- **B** is stricter; no non-SPARQL fallback.
- B-specific failure modes (wrong count target, DISTINCT/shape mistakes) are not yet handled by specialized deterministic repair rules; currently delegated to correction LLM pass.

---

## Runtime Boundary Logging (Added)

Structured INFO logs now emitted with enter/exit timing summaries:

- `entity_linking/pipeline_orchestrator.py`
  - `[orchestrator]`
  - `[span_extraction]`
  - `[functional_typing]`
  - `[chroma_retrieval]`
  - `[cross_encoder]`
  - `[kg_validation]`
  - `[structural_disambiguation]`
  - `[final_selection]`
  - `[anchor_selection]`
- `schema_retrieval/schema_retriever.py`
  - `[schema_retrieval]`
- `schema_retrieval/triple_retriever.py`
  - `[triples_retrieval]`
- `sparql_generator.py`
  - `[sparql_generation]`
  - `[sparql_fallback]`

Root logger behavior:

- `EntityLinkingPipelineOrchestrator.run()` now ensures root logger INFO visibility when called from scripts (`_ensure_root_logging()`).

---

## Status Summary

### Implemented for sub-category A (single-hop without count)

- dictionary + embedding/index pipeline
- rule/hybrid span extraction + negation pattern typing
- Chroma retrieval + cross-encoder rerank + KG validation + structural disambiguation
- anchor selection
- schema retrieval + triples retrieval
- prompt construction + SPARQL generation + correction
- fallback LLM response when SPARQL fails
- runtime boundary logging end-to-end

### Implemented for sub-category B (single-hop with count)

- count signal detection at orchestrator and anchor-selector levels
- class-anchor forcing for count questions (`count_question_force_class`)
- count prompt path (`single_hop_count`) with COUNT DISTINCT template guidance
- schema/triples/retrieval/linking shared path
- runtime category logging (`question_category=B_count`)

### Not Yet Implemented (Required Before Multi-hop)

- deterministic aggregation planner beyond prompting (affects **B** most)
- explicit count-target variable resolver with guarantees (affects **B**)
- deterministic negation+count compositional resolver (`How many ... no symptoms`) (affects **B**; partially **A** semantics too)
- specialized SPARQL fallback/repair rules per failure mode (affects **A** and **B**, stronger need for **B**)
- explicit ASK-vs-SELECT template compiler with hard constraints before LLM (affects **A**)

### Known Limitations

- Address literal quality/index behavior depends on label decomposition and KG label quality.
- `isFreeSymptom` composition with state classes remains prompt-dependent (`SEMANTIC_NOTES.md`) rather than deterministic compiler logic.
- COUNT behavior currently relies heavily on LLM prompt compliance.
- Some extraction/linking loads heavy models at runtime; cold start is expensive.
- The local `System/eval_set_1.jsonl` appears to be pipeline output traces, while question text benchmarking uses `../NL and SPARQL template/eval_set_1.jsonl`.

---

## Test Coverage Today

Dataset used for question coverage grouping: `../NL and SPARQL template/eval_set_1.jsonl` (179 questions).

Heuristic grouping (current detector-style regex):

- **Sub-category A boolean (94 questions)**:
  - lines: `1, 4, 5, 7, 8, 9, 11, 15, 16, 17, 21, ... , 179`
- **Sub-category A lookup (34 questions)**:
  - remaining non-count and non-boolean lines under this heuristic
- **Sub-category B count (51 questions)**:
  - lines: `3, 6, 10, 12, 14, 23, 26, 28, 30, ... , 172`

Specific references requested:

- "Is it true that Bilal Berrada has no symptoms?" appears at line `166` of `../NL and SPARQL template/eval_set_1.jsonl`.
- In this workspace, line `129` of that same file is currently `"Is the person linked to health state record 00555 symptom-free?"`.
