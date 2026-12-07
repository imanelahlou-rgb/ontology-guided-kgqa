# KGQA System Walkthrough — One-Page Summary

Condensed comparison of four reference questions through the KGQA pipeline (`System/`). Full step-by-step traces: [README_SYSTEM_WALKTHROUGH.md](README_SYSTEM_WALKTHROUGH.md). **Triple retriever (all before/after lists):** [Triple Retriever — Full Reference](README_SYSTEM_WALKTHROUGH.md#triple-retriever--full-reference).

---

## Comparison Table

| Aspect | Q1 Single-hop | Q2 Single-hop COUNT | Q3 Multi-hop | Q4 Multi-hop COUNT |
|--------|---------------|---------------------|--------------|-------------------|
| **Question** | What is the gender of Imane Idrissi? | How many Super Spreaders are recorded? | On what date did Hana Idrissi receive her COVID-19 vaccination? | How many persons living in Rabat were vaccinated in 2021? |
| **Question type detection** | `single_hop` — `qualifier_or_lookup` (gender lookup; one RDF edge) | `single_hop_count` — `direct_aggregation_or_logical_count` (`how many` + super spreader) | `multi_hop` — `temporal_reification` (`on what date` + vaccination) | `multi_hop_count` — `count_with_vaccination_year_and_location_filter` |
| **Ontological rerouting** | None (true single-hop: `person:hasSex`) | None | Temporal reification detector overrides default | Count + `living in` + year + `vaccinated` → multi-hop COUNT |
| **Anchor entity** | `covid:person_imane_idrissi_2` (instance) | `covid:SuperSpreader` (class) | `covid:person_hana_idrissi_2` (instance) | `?target` a `person:Person` (class constraint; no named person) |
| **Literals detected** | None | None | None | `covid:Rabat` (city); year `2021` as FILTER only |
| **N sub-questions** | 1 (implicit) | 1 (implicit) | 3 | 4 (3 intermediate + 1 COUNT terminal; retrieval on first 2–3) |
| **Bundles selected** | — | — | `vaccination`, `person_identity`, `core` [scores RT] | `vaccination`, `address`, `household_membership`, `core` [scores RT] |
| **Bundle → decomposer** | — | — | No (bundles bias property ranking post-decomposition) | Yes (`DecomposerCount` + `bundles.json`) |
| **Type constraints** | No | No | No | Yes (`person:Person`; class SQs skipped in retrieval) |
| **Few-shots used** | No | No | Yes (`few_shot_multihop_dataset.json`) | Yes (`few_shot_multihop_count_dataset.json`) |
| **Reification patterns** | No (removed from single-hop prompt) | No | Yes (`beginOf` → `inXSDDate`, etc.) | Yes + city 3-hop chain rule |
| **Schema context** | Top-5 schema + 1-hop triples (`person:hasSex` rank-1) | Top-5 schema only | Per-SQ top-5 properties + CE top-3 paths | Per-SQ paths + type constraints |
| **Retained chain hops** | — (1 RDF edge only) | — | 3: `hasBeenVaccinated` → `beginOf` → `inXSDDate` | 4+: vaccination date chain + `isMemberOfHousehold` → `hasAddress` → `hasCity` |
| **SPARQL shape** | SELECT `?sex` — one triple: `person:hasSex` | `SELECT (COUNT(DISTINCT ?x) AS ?count)` + `rdf:type` | `SELECT ?answer` chained | `SELECT (COUNT(DISTINCT ?target) AS ?count)` + FILTER year |
| **Fallback available** | Yes (NL) | No | Yes (NL) — multi-hop SPARQL path has no fallback; single-hop only in `run_sparql_pipeline` | No |
| **Answer** | Female | 7 | 2021-03-19 | 48 |

---

## Pipeline Entry by Question Type

```
detect_question_type(question)
    ├─ single_hop      → test_pipeline_single_hop / run_kgqa_full_eval
    ├─ single_hop_count
    ├─ multi_hop       → MultiHopRetrievalPipeline.run_diagnostic
    └─ multi_hop_count → MultiHopCountPipeline.run_diagnostic
```

---

## Gold SPARQL (Reference)

**Q1**
```sparql
PREFIX covid: <http://ontology.eil.utoronto.ca/icity/COVID#>
PREFIX person: <http://ontology.eil.utoronto.ca/icity/Person/>
SELECT DISTINCT ?sex WHERE {
  covid:person_imane_idrissi_2 person:hasSex ?sex .
}
```

**Q2**
```sparql
SELECT (COUNT(DISTINCT ?e) AS ?count)
WHERE { ?e a <http://ontology.eil.utoronto.ca/icity/COVID#SuperSpreader> . }
```

**Q3**
```sparql
PREFIX covid: <http://ontology.eil.utoronto.ca/icity/COVID#>
PREFIX activity: <http://ontology.eil.utoronto.ca/icity/Activity/>
PREFIX time: <http://www.w3.org/2006/time#>
SELECT ?answer WHERE {
  covid:person_hana_idrissi_2 covid:hasBeenVaccinated ?hop1_tail .
  ?hop1_tail activity:beginOf ?hop2_tail .
  ?hop2_tail time:inXSDDate ?answer .
}
```

**Q4**
```sparql
PREFIX covid: <http://ontology.eil.utoronto.ca/icity/COVID#>
PREFIX ihouse: <http://ontology.eil.utoronto.ca/icity/Household/>
PREFIX icontact: <http://ontology.eil.utoronto.ca/icontact.owl#>
PREFIX activity: <http://ontology.eil.utoronto.ca/icity/Activity/>
PREFIX time: <http://www.w3.org/2006/time#>
SELECT (COUNT(DISTINCT ?target) AS ?count) WHERE {
  ?target covid:hasBeenVaccinated ?h1 .
  ?h1 activity:beginOf ?h2 .
  ?h2 time:inXSDDate ?date .
  ?target ihouse:isMemberOfHousehold ?h3 .
  ?h3 icontact:hasAddress ?h4 .
  ?h4 icontact:hasCity covid:Rabat .
  FILTER(SUBSTR(STR(?date), 1, 4) = "2021")
}
```

---

## Key Configuration (Static)

| Parameter | Value |
|-----------|-------|
| Chroma top-k (entity linking) | 5 |
| CE model | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| CE min score (instance / class / property) | -6.0 / -10.0 / -7.0 |
| Schema dense retrieval | top_k_dense=50 → top_k_final=10 (prompt uses 5) |
| Bundle router threshold | 0.35 (max 3 bundles + core) |
| Decomposition LLM | `gpt-4o` |
| Active KG | `Application/ontology/covid_inferred.ttl` |

---

*Static analysis only — no pipeline execution. See full walkthrough for module-level detail and [RUNTIME VALUE] placeholders.*
