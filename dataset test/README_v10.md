# kgqa_eval_dataset_95_v10 - unseen test set for the v10 fixes (frozen before measurement)

Built by `System/eval/dataset_v7/build_sets_v7.py v10` with seed 20261217. No API call. No router
and no pipeline was imported or run while building it.

## Procedure

Same generator, acceptance filters and stratified sampling as test v6 (`README_v6.md`), with:

1. No ambiguous anchor (`dataset_v7/exclusion_v7.py`): an anchor whose question label is shared by another
   anchor of the same kind is excluded from every specification ({'instance': 286, 'instance:household': 0, 'instance:state': 0, 'instance:contact': 12}); the targeted exclusion of v6 still applies ({'several age values': 580, 'several postal codes': 601, 'several households with postal codes': 41, 'several sex values': 0, 'named exclusion (sex label inconsistent with the name)': 2}).
2. New C specifications (`dataset_v7/new_c_specs_v7.py`) in addition to the new D specifications of v6:
   - `C7_positive_test_days`: ->covid:hasCovidTest ->covid:hasResult ->activity:beginOf
   - `C7_negative_test_days`: ->covid:hasCovidTest ->covid:hasResult ->activity:beginOf
   - `C7_vacc_day_product`: ->covid:hasBeenVaccinated ->activity:beginOf ->codo:isVaccinatedWith
   - `C7_test_day_result`: ->covid:hasCovidTest ->activity:beginOf ->covid:hasResult
   - `C7_contacts_vaccinated`: ->covid:hasContact ->covid:hasContactWith ->covid:hasBeenVaccinated
   New B and D count specifications (`dataset_v7/new_bd_specs_v9.py`): added after test exhaustion; chosen
   from schema, independent of fixes (with the v8 rev2 rules alone, v9 reached B 12/25 and D 9/25):
   - `B9_class_licensed`: <-person:isLicensedDriver
   - `B9_class_with_state`: ->covid:hasState
   - `B9_class_with_contact`: ->covid:hasContact
   - `B9_class_vaccinated`: ->covid:hasBeenVaccinated
   - `B9_class_state_records`: ->covid:hasState
   - `B9_class_test_records`: ->covid:hasCovidTest
   - `B9_class_vacc_records`: ->covid:hasBeenVaccinated
   - `B9_class_contact_records`: ->covid:hasContact
   - `D9_n_member_states`: <-household:isMemberOfHousehold ->covid:hasState
   - `D9_n_member_tests`: <-household:isMemberOfHousehold ->covid:hasCovidTest
   - `D9_n_member_vaccinations`: <-household:isMemberOfHousehold ->covid:hasBeenVaccinated
   - `D9_n_member_licensed`: <-household:isMemberOfHousehold ->person:isLicensedDriver
   - `D9_n_contacts_states`: ->covid:hasContact ->covid:hasContactWith ->covid:hasState
   - `D9_n_comember_states`: ->household:isMemberOfHousehold <-household:isMemberOfHousehold ->covid:hasState
   - `D9_n_comember_tests`: ->household:isMemberOfHousehold <-household:isMemberOfHousehold ->covid:hasCovidTest
   - `D9_class_contacts_states`: ->covid:hasContact ->covid:hasContactWith ->covid:hasState
   - `D9_class_contacts_licensed`: ->covid:hasContact ->covid:hasContactWith ->person:isLicensedDriver
   - `D9_class_housemates_tests`: ->household:isMemberOfHousehold <-household:isMemberOfHousehold ->covid:hasCovidTest
   - `D9_class_housemates_states`: ->household:isMemberOfHousehold <-household:isMemberOfHousehold ->covid:hasState
3. Per-specification cap: starts at 2, raised by 1 only when a category is stuck, at most 6.
4. Own seed (20261217) and own phrasing bank `v10` (`dataset_v7/phrasings_v7.py`): set-specific
   templates and noun phrases; no phrasing of v3-v6 is reused.
5. No reference SPARQL identical to one of kgqa_eval_dataset_100_v3.json, kgqa_eval_dataset_100_v4.json, kgqa_eval_dataset_100_v5.json, kgqa_test_city_v1.json, dev_set_generation_v1.json, dev_set_city_v1.json, dev_set_routing_v2.json, dev_set_routing_v3.json, kgqa_eval_dataset_100_v6.json, kgqa_eval_dataset_100_v7.json, kgqa_eval_dataset_100_v8.json, dev_set_improvements_v1.json, kgqa_eval_dataset_100_v9.json, dev_set_improvements_v2.json;
   rapidfuzz ratio < 80 against all of them (plus v1-v2, dev30, few-shots, eval sets) and within the set.

## Composition

- per category: {'A_single_hop_no_count': 25, 'B_single_hop_count': 23, 'C_multi_hop_no_count': 25, 'D_multi_hop_count': 22}
- anchor types: {'instance': 87, 'class': 8} (instance / class 87/8)
- themes: {'vaccination': 23, 'identity': 9, 'states': 15, 'tests': 40, 'inferred classes': 5, 'contacts': 1, 'household': 2}
- arcs (variant a): {1: 39, 0: 9, 3: 28, 2: 19}
- questions per specification: {'A_class_ask': 5, 'A_product_direct': 5, 'A_sex': 5, 'A_states': 5, 'A_tests': 5, 'B9_class_licensed': 4, 'B9_class_vacc_records': 1, 'B_n_states': 8, 'B_n_tests': 7, 'B_n_vaccinations': 3, 'C7_negative_test_days': 2, 'C7_positive_test_days': 3, 'C7_test_day_result': 3, 'C7_vacc_day_product': 4, 'C_test_day': 3, 'C_test_result': 4, 'C_vacc_day': 3, 'C_vacc_product': 3, 'D6_n_test_days': 6, 'D6_n_test_results': 6, 'D6_n_vacc_days': 2, 'D6_n_vacc_products': 2, 'D9_class_contacts_licensed': 1, 'D9_class_housemates_tests': 2, 'D9_n_member_states': 2, 'D9_n_member_tests': 1}
- deterministic relaxations applied while sampling: ['A: anchor-type balance relaxed after 10 questions', 'A: per-spec cap raised to 3 after 10 questions', 'A: per-spec cap raised to 4 after 15 questions', 'A: per-spec cap raised to 5 after 20 questions', 'B: anchor-type balance relaxed after 9 questions', 'B: per-spec cap raised to 3 after 9 questions', 'B: per-spec cap raised to 4 after 13 questions', 'B: per-spec cap raised to 5 after 16 questions', 'B: per-spec cap raised to 6 after 18 questions', 'B: per-spec cap raised to 7 after 20 questions', 'B: per-spec cap raised to 8 after 22 questions', 'B: only 23/25 questions reachable (count-of-1 cap and earlier sets); kept short', 'C: anchor-type balance relaxed after 15 questions', 'C: per-spec cap raised to 3 after 16 questions', 'C: per-spec cap raised to 4 after 23 questions', 'D: anchor-type balance relaxed after 14 questions', 'D: per-spec cap raised to 3 after 14 questions', 'D: per-spec cap raised to 4 after 16 questions', 'D: per-spec cap raised to 5 after 18 questions', 'D: per-spec cap raised to 6 after 20 questions', 'D: per-spec cap raised to 7 after 22 questions', 'D: per-spec cap raised to 8 after 22 questions', 'D: only 22/25 questions reachable (count-of-1 cap and earlier sets); kept short', 'B: count-of-1 cap 8 instead of 7 (single rule relaxation decided before measurement, due to pool exhaustion)', 'fit-gate rejections: 0']

## v10 additions

- Acceptance gate: question-fit criterion F1-F5 (`eval/outputs/question_fit_criterion_v10.md`, applied by
  `eval/audit_question_fit.py`) on every count question; F2 (anchor named by its KG label) on the others.
- Households are named by their KG label; a household label shared by several households is excluded.
- Count questions with gold 1: at most 8 in B (single rule relaxation decided before measurement, due to
  pool exhaustion) and 7 in D.
- Sampling change (no rule change): once the count-of-1 cap of a category is reached, a count-of-1 candidate
  is set aside for good and the same specification is drawn again (up to 400 times), so that the rarer
  counts other than 1 are reached. Without it, B stopped at 16 and D at 12.
- 95 questions (A 25, B 23, C 25, D 22): every category was searched to the end under the rules above; B and D
  are short because the counts other than 1 are exhausted. No further relaxation (decision 2026-12-04).
- The planned example bank (`data/example_bank_v1.json`) was never written: it holds no question to exclude.
- A first build was set aside before freezing and before any measurement (`*.superseded_review_2026-12-04`):
  the offline quality review (`review_set_v7.py`) flagged two v10 templates (a "Could you ..." list request
  and a count question ending in a question mark without an interrogative start). The two templates were
  replaced and the set rebuilt with the same seed and rules.

