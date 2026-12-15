# Manifest

Provenance of every file of this repository. All files were copied without modification from the original project
folder of the authors (`Systeme_QAbased_on_KG`), on 2026-12-07, except the files listed as new. SHA-256 of the copied
file (files over 50 MB and the vector index files are not hashed; the vector index is not stored in git).

## New files

- `README.md`, `answer_question.py`, `requirements.txt`, `.env.example`, `.gitignore`, `MANIFEST.md`, `extras/README.md`, `LICENSE` (AGPL-3.0 text)

## Files changed after the copy

- 2026-12-15: `System/dictionnaire/build_dict_from_kg.py`, `enrich_dict_from_dataset.py`, `enrich_dict_from_llm.py`,
  `normalize_and_lemmatize.py`: the absolute path of the whitelist on the authors' computer was replaced by a path
  relative to the repository root (`NL and SPARQL template/kgqa_whitelist.py`). No other change. The hashes below
  are those of the original files.
- 2026-12-15: `CITATION.cff` added.

## Copied files

| Path | Original path | Size (bytes) | SHA-256 |
|---|---|---|---|
| `Application/catalog-v001.xml` | `Application/catalog-v001.xml` | 265 | 832f3eb6a26abe67b6ffdfb49a29594d14f66af52908fcbc6ea412c79d9ed443 |
| `Application/engine.py` | `Application/engine.py` | 4445 | 849fb82906bef30a9e01afe7bb0dbbded20ab2d38d2e0354d89907317bf23752 |
| `Application/ontology/catalog-v001.xml` | `Application/ontology/catalog-v001.xml` | 399 | 574aed36d10b7b1abec5226304c60c9ef8f476992d2ba3c5546c8965438acc93 |
| `Application/ontology/covid_inferred.ttl` | `Application/ontology/covid_inferred.ttl` | 2165391 | d7a9e72e42e328ca48e6f04e8df60a390412fd4da45fe155135cd749f91140c5 |
| `Application/ontology/covidapplication.ttl` | `Application/ontology/covidapplication.ttl` | 1668787 | fc5e1ba1109041dfbbc0e1c24f13a443db97dde83ba5fe47a49748e68a0d7bbf |
| `Application/rules_py/14-SuperSpreader.py` | `Application/rules_py/14-SuperSpreader.py` | 2230 | a056975ec758f9c189fd5a122ab97e4b4e96218a7bcc3aaa0fdd8b9c7366803c |
| `Application/rules_py/6-RecoveredStateAsymptomaticWithoutTest.py` | `Application/rules_py/6-RecoveredStateAsymptomaticWithoutTest.py` | 3697 | 466c1069492aaad8a531e96b9c2a263e83e6f1f8ccd1e473936276023abef500 |
| `Application/rules_py/7-RecoveredStateSymptomaticWithoutTest.py` | `Application/rules_py/7-RecoveredStateSymptomaticWithoutTest.py` | 5778 | 1826c1821625e01bda1d7a944a7752a1ff51d4407545aad892d89d55768a21df |
| `Application/rules_py/birthdate_insert.py` | `Application/rules_py/birthdate_insert.py` | 8963 | 83ee3d7a889d8684ce0826e34dd9aa937feae5c296d432ebf30e202735df0c25 |
| `Application/rules_py/derive_breakthrough_resistant.py` | `Application/rules_py/derive_breakthrough_resistant.py` | 11667 | bcb3a7d8d0b3d7b9f0c5ee262730c8f49cae6199d82df9d2e656d21ca1ad5427 |
| `Application/rules_py/insert_persons_at_risk.py` | `Application/rules_py/insert_persons_at_risk.py` | 3595 | 4490e2988f279d58375fcfe6f988c74ab53cebb203e6133af74d124c9a58ee4f |
| `Application/rules_py/insert_senior_persons.py` | `Application/rules_py/insert_senior_persons.py` | 2725 | f9e6cf5be917ba41d49f4bba0e0197607ada5fc3948d041a529d1199988fcc50 |
| `Application/rules_sparql/01-NonInfectedState.sparql` | `Application/rules_sparql/01-NonInfectedState.sparql` | 2703 | a1578c9b47618e23cb1641860ae2beff23278b409879f24c4bca6d31df205fab |
| `Application/rules_sparql/02-InfectedStateAsymptomatic.sparql` | `Application/rules_sparql/02-InfectedStateAsymptomatic.sparql` | 1806 | bc870ccee19525881bcbd1e4d99ba36895f47ea1114bdb5a76476f3f21864746 |
| `Application/rules_sparql/03-InfectedStateSymptomatic.sparql` | `Application/rules_sparql/03-InfectedStateSymptomatic.sparql` | 2634 | b08557d081554f8d544e88f3367c7cdc61c80f43416b9035f1d66a3555bacecb |
| `Application/rules_sparql/04-RecoveredStateSymptomaticWithTest.sparql` | `Application/rules_sparql/04-RecoveredStateSymptomaticWithTest.sparql` | 3689 | 68bc8672d8ac9ef8a5adc6de54f7a7a67f333c5290b44f48d4c32fa33330cbca |
| `Application/rules_sparql/05-RecoveredStateAsymptomaticWithTest.sparql` | `Application/rules_sparql/05-RecoveredStateAsymptomaticWithTest.sparql` | 2519 | c5862bf0c806d368978aed50c0fc3eb461fae5803f73da2a12283fa6480039ad |
| `Application/rules_sparql/07-Insert.sparql` | `Application/rules_sparql/07-Insert.sparql` | 871 | 5897afda9f72c8fd903d2c833233ef1d0088522f29f522a776a85178b205fbca |
| `Application/rules_sparql/08-VaccinatedPerson.sparql` | `Application/rules_sparql/08-VaccinatedPerson.sparql` | 527 | bf1490b271076865ae287c787fd3e2b5f959fff953e08e7a2a3ee26273396bd7 |
| `Application/rules_sparql/09-VaccinatedSuperSpreader.sparql` | `Application/rules_sparql/09-VaccinatedSuperSpreader.sparql` | 354 | 3d8cb7b1b2db8bb04e1311c79238bd65bc493c5ca3ee1d5d47605e14ed4faa1f |
| `NL and SPARQL template/eval_set_1.jsonl` | `NL and SPARQL template/eval_set_1.jsonl` | 93830 | 83a13e48a965c3402b6645cbc3a459a44fa4f7871ec4cddfd35f5849e3016f5f |
| `NL and SPARQL template/eval_set_2.jsonl` | `NL and SPARQL template/eval_set_2.jsonl` | 95479 | 8d5ae67f560c7a54fb88f1ed13f5f001ab5e79744421bbeda23d174e1dd57a2f |
| `NL and SPARQL template/kgqa_whitelist.py` | `NL and SPARQL template/kgqa_whitelist.py` | 8474 | 18aee9aeef6493db0cccb06862bea30e8d5b213198e86a2b653ffb32b3d45ca4 |
| `System/cache/class_properties.json` | `System/cache/class_properties.json` | 3168 | 9bf26ab26896d5ab2dc185cdf479a2bb4bffe62dd61eb78e58e004a859c9376c |
| `System/chroma_kgqa_persistent_fresh/531e98ea-18b0-44c0-a736-64a69c5a65e3/data_level0.bin` | `System/chroma_kgqa_persistent_fresh/531e98ea-18b0-44c0-a736-64a69c5a65e3/data_level0.bin` | 167600 | (vector index, not hashed) |
| `System/chroma_kgqa_persistent_fresh/531e98ea-18b0-44c0-a736-64a69c5a65e3/header.bin` | `System/chroma_kgqa_persistent_fresh/531e98ea-18b0-44c0-a736-64a69c5a65e3/header.bin` | 100 | (vector index, not hashed) |
| `System/chroma_kgqa_persistent_fresh/531e98ea-18b0-44c0-a736-64a69c5a65e3/length.bin` | `System/chroma_kgqa_persistent_fresh/531e98ea-18b0-44c0-a736-64a69c5a65e3/length.bin` | 400 | (vector index, not hashed) |
| `System/chroma_kgqa_persistent_fresh/531e98ea-18b0-44c0-a736-64a69c5a65e3/link_lists.bin` | `System/chroma_kgqa_persistent_fresh/531e98ea-18b0-44c0-a736-64a69c5a65e3/link_lists.bin` | 0 | (vector index, not hashed) |
| `System/chroma_kgqa_persistent_fresh/7b456131-1f94-4c9f-a646-a2bd18bf9abe/data_level0.bin` | `System/chroma_kgqa_persistent_fresh/7b456131-1f94-4c9f-a646-a2bd18bf9abe/data_level0.bin` | 529119904 | (vector index, not hashed) |
| `System/chroma_kgqa_persistent_fresh/7b456131-1f94-4c9f-a646-a2bd18bf9abe/header.bin` | `System/chroma_kgqa_persistent_fresh/7b456131-1f94-4c9f-a646-a2bd18bf9abe/header.bin` | 100 | (vector index, not hashed) |
| `System/chroma_kgqa_persistent_fresh/7b456131-1f94-4c9f-a646-a2bd18bf9abe/index_metadata.pickle` | `System/chroma_kgqa_persistent_fresh/7b456131-1f94-4c9f-a646-a2bd18bf9abe/index_metadata.pickle` | 31571788 | (vector index, not hashed) |
| `System/chroma_kgqa_persistent_fresh/7b456131-1f94-4c9f-a646-a2bd18bf9abe/length.bin` | `System/chroma_kgqa_persistent_fresh/7b456131-1f94-4c9f-a646-a2bd18bf9abe/length.bin` | 1262816 | (vector index, not hashed) |
| `System/chroma_kgqa_persistent_fresh/7b456131-1f94-4c9f-a646-a2bd18bf9abe/link_lists.bin` | `System/chroma_kgqa_persistent_fresh/7b456131-1f94-4c9f-a646-a2bd18bf9abe/link_lists.bin` | 2701424 | (vector index, not hashed) |
| `System/chroma_kgqa_persistent_fresh/chroma.sqlite3` | `System/chroma_kgqa_persistent_fresh/chroma.sqlite3` | 336179200 | (vector index, not hashed) |
| `System/city_fixes.py` | `System/city_fixes.py` | 14067 | 3ddf72246ca80df6954fa8f2694c765ed8993294a1c6bf33c9f7283ab4d37158 |
| `System/config.py` | `System/config.py` | 402 | 8aa6b882bb5eaa11e20fb93d8691c02da8f0ca66d1e3940e9466aaca8a11a0bc |
| `System/data/bundles.json` | `System/data/bundles.json` | 17109 | 945db47fd2301270bfb641e80b9b6930b2347dddaeaa5d80debadfa85c9c0774 |
| `System/dictionnaire/build_chroma_index.py` | `System/dictionnaire/build_chroma_index.py` | 14127 | ffdb85a8dd6aed87111657b84118b24ea12afcbef7814b84670b226ebcf6d509 |
| `System/dictionnaire/build_chroma_index_address_literals.py` | `System/dictionnaire/build_chroma_index_address_literals.py` | 15370 | 83d107349b8c35648ee314a0f9bd83c4dea6805ad4ecbcb30cdf1bbcc113647b |
| `System/dictionnaire/build_dict_from_kg.py` | `System/dictionnaire/build_dict_from_kg.py` | 14002 | 01ddf2879857c4bc8c9673ec4ed1ffbbf85621c3def2125df96e352f208d90d0 |
| `System/dictionnaire/build_louvain_cache.py` | `System/dictionnaire/build_louvain_cache.py` | 1526 | d964692fda23c83b65ff7594be0c46fc33c0bb5588e6f82b69115784188dffb2 |
| `System/dictionnaire/chroma_config.py` | `System/dictionnaire/chroma_config.py` | 43117 | 01845e19b35ae1238f4771ed30b3eedd7017f2a94d44ff945206acf872e19aea |
| `System/dictionnaire/dictionary_id_aliases.py` | `System/dictionnaire/dictionary_id_aliases.py` | 5605 | c66847219e942772dd63c7990c142018d6fc1700547e16e954e89bcd2eb0c69f |
| `System/dictionnaire/embedding_config.py` | `System/dictionnaire/embedding_config.py` | 2735 | b62cadcf3fe38b34eefd84b7c2f01ff11306ab62e7c819ca348a51d00e88228c |
| `System/dictionnaire/enrich_dict_from_dataset.py` | `System/dictionnaire/enrich_dict_from_dataset.py` | 14230 | ddc0f8d91dfd4b8433e99355dcfacc05f1144971b15d50523764e06a65fac438 |
| `System/dictionnaire/enrich_dict_from_llm.py` | `System/dictionnaire/enrich_dict_from_llm.py` | 17177 | 4bd7f74f41e856439e587c499aaee178607b668efeb48bb831bcbe2b56d36105 |
| `System/dictionnaire/kg_dictionary.jsonl` | `System/dictionnaire/kg_dictionary.jsonl` | 3650938 | 43240cb54c2d982f6d5a692974b834a7c70035fc759d1dcc7d05736ec570d311 |
| `System/dictionnaire/kgqa_whitelist.py` | `System/dictionnaire/kgqa_whitelist.py` | 11070 | 7aac7739da45a0ddb2b49a8cb87e2dd30bf33501b779ea2605867fe073180b5c |
| `System/dictionnaire/lemmatization_shared.py` | `System/dictionnaire/lemmatization_shared.py` | 1629 | a4f0108b832569e3db11c839f416b7eed6d8043560a86fec5909e08e7cfb1949 |
| `System/dictionnaire/normalize_and_lemmatize.py` | `System/dictionnaire/normalize_and_lemmatize.py` | 5747 | 06dc442ed84c126ff29edac211060df32afd7af254ffb5fea6e1e7ce682eab88 |
| `System/dictionnaire/question_span_prep.py` | `System/dictionnaire/question_span_prep.py` | 19069 | 5771f2550a31138901ec5bc4b461e48176601d6842d524d4709a65e48f51d7b8 |
| `System/dictionnaire/shared_normalize.py` | `System/dictionnaire/shared_normalize.py` | 619 | 304b3f6b9355d28c77444deaa0db3e12343dcf945669a82e0cceecbedf066b94 |
| `System/dictionnaire/span_candidate_retrieval.py` | `System/dictionnaire/span_candidate_retrieval.py` | 31662 | ee8bbeaddb8e541f2ae9922ac08d9142f203d5d12092ab0a4e1d0cc4fbe62d99 |
| `System/dictionnaire/update_filter_value_dictionary.py` | `System/dictionnaire/update_filter_value_dictionary.py` | 14338 | 3fa7f9116ee6f31afbf59d56f95fd8717ef6b08b5a29ca04fc960b16b3369dc3 |
| `System/dictionnaire/upsert_dict_enrichment_chroma.py` | `System/dictionnaire/upsert_dict_enrichment_chroma.py` | 16266 | 21d61de1df73aade9865ddd412223a08143992f38414b5c8a215652733920298 |
| `System/dictionnaire/upsert_filter_values_chroma.py` | `System/dictionnaire/upsert_filter_values_chroma.py` | 8413 | 8081e3634f25cfdf48f4e4f1dd360889fa50b043d483710195ef321972d68c31 |
| `System/dictionnaire/upsert_property_type_corrections_chroma.py` | `System/dictionnaire/upsert_property_type_corrections_chroma.py` | 12065 | 14e1bb62eab03a82670ee7141ae416165c013f59d31c9311f82a86970d00afeb |
| `System/entity_extraction/__init__.py` | `System/entity_extraction/__init__.py` | 618 | aec0cb192e5d51d4f40b5821cb777cedc0967746d1a668779df4230753a560d6 |
| `System/entity_extraction/config.py` | `System/entity_extraction/config.py` | 1970 | 1f8c59f2901405ecb790b8596de695f4e8fba4298e4bc998ab670a2f5dd4b0ef |
| `System/entity_extraction/ernie_extractor.py` | `System/entity_extraction/ernie_extractor.py` | 10791 | 42bad0a5be3dfb1f2fd8b3f21afc48f0326804943593dd85cd975e0c985087b0 |
| `System/entity_extraction/hybrid_extractor.py` | `System/entity_extraction/hybrid_extractor.py` | 26643 | 88ada6ead2a8368c563af11f78d9bfcac616bc7d32dbfc1ae082055c01890706 |
| `System/entity_extraction/literal_extractor.py` | `System/entity_extraction/literal_extractor.py` | 4217 | c36d09dc214835a83aaba5c163f90e8af178289984cafc515803d833ae712e39 |
| `System/entity_extraction/span_extractor.py` | `System/entity_extraction/span_extractor.py` | 10724 | 25fbcb7b251ee8b4dfa15ef067e173be38875824fc624eebb4b0eff72060de2e |
| `System/entity_linking/__init__.py` | `System/entity_linking/__init__.py` | 1019 | b883234523fe81d0ff6fff80e07bfbe133dfd192a592b249d6a0cc46780df088 |
| `System/entity_linking/anchor_selector.py` | `System/entity_linking/anchor_selector.py` | 12244 | d8d562c66fc49f33846a168b5643098a453007c6535e7d29438cbde9c037c689 |
| `System/entity_linking/config.py` | `System/entity_linking/config.py` | 6152 | f90a8172529ddda4297dda55668a471868076b9d8913dee7e6c6ffe5711c6914 |
| `System/entity_linking/cross_encoder_reranker.py` | `System/entity_linking/cross_encoder_reranker.py` | 34600 | 03d9e2dd3a3f04748db2c9ba886cd8cb3a14dfbaf9e2f09c4e213428a55efaca |
| `System/entity_linking/dictionary_paths.py` | `System/entity_linking/dictionary_paths.py` | 239 | 707689e0fd8d2e3b1d78e3772bc9243274d79beffec86b4417688ac715d435e7 |
| `System/entity_linking/dictionary_span_extractor.py` | `System/entity_linking/dictionary_span_extractor.py` | 12737 | 7530cbe3e9ba95be8a6ebee15fec9edcc416fd4e43c47104649c40e8d9e6286a |
| `System/entity_linking/entity_typer.py` | `System/entity_linking/entity_typer.py` | 6106 | 63fede27de5fac364894f5c55b7649ea8ff177782b6d8bb7f2e4aab4ebfec5cb |
| `System/entity_linking/kg_dictionary_fields.py` | `System/entity_linking/kg_dictionary_fields.py` | 1168 | ee25322998d43cac288747cb9efb38e8b67c297739e416d5336e29d86664002b |
| `System/entity_linking/kg_existence_validator.py` | `System/entity_linking/kg_existence_validator.py` | 9786 | 6c6be77e59a886c68c740aad0301a88979eac22bc3b97d57e99d7aba3cdb6bdb |
| `System/entity_linking/louvain_centrality_cache_2026-12-02.json` | `System/entity_linking/louvain_centrality_cache_2026-12-02.json` | 5004203 | 55eef848e258bb4f7ff40666a15ff818311a8e31ac92bda2af1b914495405e1d |
| `System/entity_linking/person_whitelist.py` | `System/entity_linking/person_whitelist.py` | 6159 | 20f54570412b9b7f1ab792d1c1c096545874cb9a234b645a00c513b3e63412b1 |
| `System/entity_linking/pipeline_orchestrator.py` | `System/entity_linking/pipeline_orchestrator.py` | 56335 | aa12b4817553ef50bfceed517b56d3cf583db6e068a99c8af42b8367293ea95f |
| `System/entity_linking/property_hint_structural_disambiguation.py` | `System/entity_linking/property_hint_structural_disambiguation.py` | 5291 | e1a20714ba372f186d95d9be5c7c75b74edd844f5fb574cd3575e0652ef6ac35 |
| `System/entity_linking/span_functional_typer.py` | `System/entity_linking/span_functional_typer.py` | 18729 | 13b605c01215210e8224b9208c0a670ac805056d3de00571eb97c423c377e09f |
| `System/entity_linking/structural_disambiguation.py` | `System/entity_linking/structural_disambiguation.py` | 16508 | eb3ca7ce934925a8df3c6f0e604e1b1fd127f019978111636f6fa74c5fa69218 |
| `System/eval/baselines/PROMPTS_baselines.md` | `System/eval/baselines/PROMPTS_baselines.md` | 4781 | 90303524fd89d895c552222cf7fba983c19776342f323c8370be779c4676d079 |
| `System/eval/baselines/b1_direct.py` | `System/eval/baselines/b1_direct.py` | 3077 | 97bd662ae045aad53013e90a99aa048db44ae7012e3a5603bc30222e2624e366 |
| `System/eval/baselines/b2_zero_shot_sparql.py` | `System/eval/baselines/b2_zero_shot_sparql.py` | 5837 | 276662c0579abaa7dd47e422d97c9473aa178fa7ae1f3c195178b6aace65a1f8 |
| `System/eval/baselines/common.py` | `System/eval/baselines/common.py` | 6978 | 32349b19163b7df2baeb5ba29e941fd89c913f5eb45bc739d539193800c24901 |
| `System/eval/baselines/write_prompts.py` | `System/eval/baselines/write_prompts.py` | 1935 | d0d48f231dd66dc4fcd814d97925a7eec7f4b9a0cd0fa11f3881b474fce7be03 |
| `System/eval/run_capped.py` | `System/eval/run_capped.py` | 2145 | 4c1606e21775636070ac81c6b4cc0278ff5b6e336c63be1412e140b5f50f6c51 |
| `System/eval/run_eval100.py` | `System/eval/run_eval100.py` | 38376 | 3ccc58121fa3e98f50d6476ec1a46e0943a25c06c7b0c2cc751e16818a64d7e0 |
| `System/kg_config.py` | `System/kg_config.py` | 1133 | 2754c4c00e560c728f4932c06109a81502190fddfb8eb16abee32ba690083a0b |
| `System/kg_span_extractor.py` | `System/kg_span_extractor.py` | 49699 | 181e4067039c93f446a8e92c5d4992ad3d60a1b9a2c41d2f0d1e7da42983c3e0 |
| `System/kgqa_decomposer/decomposer_count.py` | `System/kgqa_decomposer/decomposer_count.py` | 5999 | 7e1493306f25ea4e7e2c5c70a2157c2bb8c963b56b339ec484063690053a58b1 |
| `System/multi_hop/__init__.py` | `System/multi_hop/__init__.py` | 31 | cd626562c2ec1039fba7756a9b949b4156d867829d30bc252d481e2ca5ae6351 |
| `System/multi_hop/anchor_validator.py` | `System/multi_hop/anchor_validator.py` | 1294 | 1fd9d0f9fc44c01ebe9845b3669c2b6ca2e0fdf1b52ad9fd53311ccda7a67e41 |
| `System/multi_hop/bi_encoder_ranker.py` | `System/multi_hop/bi_encoder_ranker.py` | 5674 | 7a439d16733c81d406826b3666fcb4508ca553afccab8892011b058a0ac8c32b |
| `System/multi_hop/chain_hop_selector.py` | `System/multi_hop/chain_hop_selector.py` | 13481 | cc7849b77778c491a91cdb2a061149bf29662a1a4325d0e78ff5f54b4798b571 |
| `System/multi_hop/class_property_cache.py` | `System/multi_hop/class_property_cache.py` | 6748 | 560e7c8c863bb2fb61c23e745a119ba31ae3c90535b55686082592146e450277 |
| `System/multi_hop/config.py` | `System/multi_hop/config.py` | 1199 | 74de93cdd7a3569a5fe100ddd57b780ba166cbaa03a7922ed6f4294c43a94ef2 |
| `System/multi_hop/cross_encoder_ranker.py` | `System/multi_hop/cross_encoder_ranker.py` | 1330 | 8704e63e4f713803d1c6ba2843e0530e568ea8537510af15e63a0fa475eec97a |
| `System/multi_hop/decomposition_validator.py` | `System/multi_hop/decomposition_validator.py` | 2804 | ad1607d909601a09cc454daf28d4681b07f04cdde15b7f76fdd81bc80efa10f6 |
| `System/multi_hop/next_anchor_resolver.py` | `System/multi_hop/next_anchor_resolver.py` | 1955 | 8b1b5e5d516c80fd98034bea8bc358b2be6f59aa30b3cadb5fc6e120bdbb4fdb |
| `System/multi_hop/node_classifier.py` | `System/multi_hop/node_classifier.py` | 1115 | 45eefe040ad3bd2d1028caa92ebd67e485e3dd47f69c483061da1188dc42e97a |
| `System/multi_hop/path_generator.py` | `System/multi_hop/path_generator.py` | 1968 | 4a519bb2e7d9a106d11413acd59b7d23681be792b16d71712401965841f945d3 |
| `System/multi_hop/path_verbalizer.py` | `System/multi_hop/path_verbalizer.py` | 3691 | 353daa26add522e6ea86e874d801dd21635e8ca3a8891774f9a8aa091d0d4ec8 |
| `System/multi_hop/pipeline.py` | `System/multi_hop/pipeline.py` | 106470 | 955552bb7a29684fc92e4babb3877926888df3fe5b4a293f82109bef8e42bd23 |
| `System/multi_hop/pipeline_class_anchor.py` | `System/multi_hop/pipeline_class_anchor.py` | 17392 | 2fac349a2dc2538baf6b69c9a42de92a7bf04ab962a47972caa484400cc41949 |
| `System/multi_hop/pipeline_count.py` | `System/multi_hop/pipeline_count.py` | 111930 | d2798c948d8925ef851e6eec5563fb1d568af16561fd5c09e8290df73f782d4a |
| `System/multi_hop/prompt_builder_multihop.py` | `System/multi_hop/prompt_builder_multihop.py` | 38383 | 07f317e6da3bf65fc90a14bc2c23974c234969bef2cc14f24d09b0ade3f9129a |
| `System/multi_hop/prompt_builder_multihop_count.py` | `System/multi_hop/prompt_builder_multihop_count.py` | 55446 | b016a28346c47d33ff7345ad8bcc01974db36fc2265d3c72dc263932e1210e56 |
| `System/multi_hop/property_indexer.py` | `System/multi_hop/property_indexer.py` | 2061 | af5ad63cc09e93d5f148ce8fd4948ffe361734d655e7cde0a01911aea5e79180 |
| `System/multi_hop/query_decomposer.py` | `System/multi_hop/query_decomposer.py` | 22219 | e3d4e25253c3aad643a9b2deebb66ecce2526be871e7f7d18b68c2a608484e46 |
| `System/multi_hop/query_decomposer_count.py` | `System/multi_hop/query_decomposer_count.py` | 3427 | 27b0cfe4ce350fb568d8c5b02816574f75d2fd413dd8af939f3f5d48334b4070 |
| `System/multi_hop/routing/__init__.py` | `System/multi_hop/routing/__init__.py` | 0 | e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 |
| `System/multi_hop/routing/bundle_router.py` | `System/multi_hop/routing/bundle_router.py` | 4610 | a44fa896122715874768bc4cbdc83777a94e596b94fd6a8c6661ca8ffaea97d0 |
| `System/multi_hop/subquestion_normalizer.py` | `System/multi_hop/subquestion_normalizer.py` | 494 | 22625635916b506b8ea901758aeb2e294b36a187a5bc93b8870ca2fd2d658214 |
| `System/multi_hop/trace_logger.py` | `System/multi_hop/trace_logger.py` | 1225 | 930bb978ddf5e31024d26effd669ee90cb5ed3b4771bf4308fcc262bf8212755 |
| `System/prompt_builder.py` | `System/prompt_builder.py` | 29794 | a1c60867c2bf45deae1aa0356d1a4e3f062bc2c23b47f40aed855ed3a21638cd |
| `System/question_type_detector.py` | `System/question_type_detector.py` | 3966 | 65f1cba1f0444a9ce1d26a8a76a5df27fa7ed6ea2ddc98b83ca0801bce1f1341 |
| `System/question_type_detector_v4.py` | `System/question_type_detector_v4.py` | 4753 | 61002563d9bb7c3a6dee6fd30b7d048380eff45087f7690d6df3f6ea0b7b7a14 |
| `System/reification_patterns.py` | `System/reification_patterns.py` | 7321 | a0012fea8b177770052d3927659d068124a3f7f6cdc28b32a7a3d915cebc1b2a |
| `System/reification_registry.py` | `System/reification_registry.py` | 3459 | e091b011d482dce76814e41f016844ad6fe2b983ea1c30e39907d71e0ef9b62b |
| `System/routing/__init__.py` | `System/routing/__init__.py` | 62 | bde9e0d0b9bf597cccf763e344ff4d27e73bc54679a510eaf38bba3938b0fc3e |
| `System/routing/inferred_class_resolver.py` | `System/routing/inferred_class_resolver.py` | 5656 | d7bd087b3605c10af0f146c1258eb52ba68ad2af7e693490c95abc34438fcd9c |
| `System/routing/reification_pattern_resolver.py` | `System/routing/reification_pattern_resolver.py` | 2983 | 1365f365cf1ab39fa73f2f960a7f7766a4960138889772e193daa559a4ed7fb1 |
| `System/routing/structural_hop_estimator.py` | `System/routing/structural_hop_estimator.py` | 10774 | d93900ccf0ef226076ebc19ee60a5509da5f25560e2d47cdae82c36d15f82b6b |
| `System/routing/structural_hop_estimator_v4.py` | `System/routing/structural_hop_estimator_v4.py` | 15541 | b508044a3243b586832863347790c90517df7021cfb14f875ae3451ff4842b4e |
| `System/schema_retrieval/schema_enricher.py` | `System/schema_retrieval/schema_enricher.py` | 4794 | b3324f13e58bc96b479befbf6e51b090718ea6a19cf5715521605bc75e21e42c |
| `System/schema_retrieval/schema_retriever.py` | `System/schema_retrieval/schema_retriever.py` | 23419 | 52f7b1d89b0ac59004f01c0177e43a691e57abbde0bcdc26989ce1d4cd49b688 |
| `System/schema_retrieval/triple_retriever.py` | `System/schema_retrieval/triple_retriever.py` | 9013 | 9409342737028164d6abb42b0b6884510a78a84551c416f831516754a4ca6349 |
| `System/sparql_generator.py` | `System/sparql_generator.py` | 15203 | 7ab34b873fad8e9e446b8cc9ac3a21f1e115ad58808cb9b234390e9d735d861c |
| `System/sparql_guard.py` | `System/sparql_guard.py` | 20539 | 325ee2ca695019c97d65fd4266e62f9fbf977c9e921067b6bcc8dc35f5ce74f8 |
| `System/sparql_postprocess.py` | `System/sparql_postprocess.py` | 10182 | 917537c4d017167b89d33293320484eb37b484582dc0716f12f1bb99ec63c913 |
| `System/test_pipeline_single_hop.py` | `System/test_pipeline_single_hop.py` | 12899 | 1cc45fe612202143d0079c1cbdd41f7bfa5c45eaee5025fbc5740c51fdf9bb11 |
| `System/tests/data/reification_test_bundles.json` | `System/tests/data/reification_test_bundles.json` | 1418 | a78bad7fc35916ffc070b5d82383ff48a9f88ffc59d1290915e7aca56288752d |
| `System/tests/entity_linking/test_mehdi_orchestrator_linking.py` | `System/tests/entity_linking/test_mehdi_orchestrator_linking.py` | 1354 | 713d08d6d329bbc1cb1cfb43b71f67ac6d09dc3f78b0abc14921d3049cb749a7 |
| `System/tests/entity_linking/test_property_hint_structural_disambiguation.py` | `System/tests/entity_linking/test_property_hint_structural_disambiguation.py` | 4518 | 87a19ebac7091922e9e5f50ab02250b19227481f1c0f3822e9670687df06fd46 |
| `System/tests/multi_hop/fixtures/non_count_reformulated_questions.jsonl` | `System/tests/multi_hop/fixtures/non_count_reformulated_questions.jsonl` | 2275 | b89a0632fdc38812557bdd64f57957ad82e831fd17a4b829eae015689d0a0741 |
| `System/tests/multi_hop/test_anchor_rule_selection.py` | `System/tests/multi_hop/test_anchor_rule_selection.py` | 5073 | 582ce9d9180beb5cbff8d7e0fd5870ff5b8e6ca571d345e0fb12a8037e819ff4 |
| `System/tests/multi_hop/test_anchor_validator.py` | `System/tests/multi_hop/test_anchor_validator.py` | 993 | a31ce754753c4bc04919b2ae51da7e3697150e3528e43da32078c8b62ad9c47b |
| `System/tests/multi_hop/test_bi_encoder_ranker.py` | `System/tests/multi_hop/test_bi_encoder_ranker.py` | 3780 | 905ed4aa94af18f2430bbaa5724a71d1c83f847bf3c678aada9d232fadfae4c2 |
| `System/tests/multi_hop/test_chain_hop_selector.py` | `System/tests/multi_hop/test_chain_hop_selector.py` | 8062 | 7e83cbe76427e9c362524133feceb4c964631751f1820642059a71ff81aa7ee4 |
| `System/tests/multi_hop/test_class_property_cache.py` | `System/tests/multi_hop/test_class_property_cache.py` | 4988 | f2e7902b9208ad17e99751b5fa9619bdf9ae9194787690882d80544fdf86a31f |
| `System/tests/multi_hop/test_cross_encoder_ranker.py` | `System/tests/multi_hop/test_cross_encoder_ranker.py` | 633 | 4b6dbfead720af1e50cb6472f557195c4164eb8956c06de0b21e8d474eee4c1f |
| `System/tests/multi_hop/test_decomposition_validator.py` | `System/tests/multi_hop/test_decomposition_validator.py` | 2692 | 38757717df6d10f0e0e2ca928c2e031171723afbad33c2f07a9a90e68c8fb53e |
| `System/tests/multi_hop/test_next_anchor_resolver.py` | `System/tests/multi_hop/test_next_anchor_resolver.py` | 1164 | b40a98e2bd35486356215af6fefb7eb6bc70b5ac5f559736e9c80a865e1b7a21 |
| `System/tests/multi_hop/test_node_classifier.py` | `System/tests/multi_hop/test_node_classifier.py` | 1087 | 573fa2b3d00fbb75ae57ef32ba43abebe1b55d7843767a9845592468836b0620 |
| `System/tests/multi_hop/test_path_generator.py` | `System/tests/multi_hop/test_path_generator.py` | 1003 | 68f9fcec298415c425fcabc70b3fda1f4acba27120e95f05975b56c4be86b224 |
| `System/tests/multi_hop/test_path_verbalizer.py` | `System/tests/multi_hop/test_path_verbalizer.py` | 2533 | 72e89ae0aabeba89fdf331a3a64b503bd5f3dd903345a0d1224872dffa68d78e |
| `System/tests/multi_hop/test_pipeline_integration.py` | `System/tests/multi_hop/test_pipeline_integration.py` | 6677 | 89a54142c2056e94ccfb151f037f2064047a119becbc52fc9424358e99439192 |
| `System/tests/multi_hop/test_prompt_builder_multihop_count_empty_chain.py` | `System/tests/multi_hop/test_prompt_builder_multihop_count_empty_chain.py` | 1129 | 852feba8888a62b32bd33d3d790bb1f90466dfbbc5493e6bd28889fe031af9a5 |
| `System/tests/multi_hop/test_property_indexer.py` | `System/tests/multi_hop/test_property_indexer.py` | 1530 | dba404d28755c970bfd7cb387e8a1902c15fb1da3789add8ab1893f73be74c31 |
| `System/tests/multi_hop/test_subquestion_normalizer.py` | `System/tests/multi_hop/test_subquestion_normalizer.py` | 226 | 3622001da33772a0db589ec4af15032df146f568746a5145d59fc93d6bb2505a |
| `System/tests/multi_hop/test_trace_logger.py` | `System/tests/multi_hop/test_trace_logger.py` | 477 | 9ebca2cb8acb205f7ae8fcdc09e87406e2d513949b82a71be436e17a5230c2ee |
| `System/tests/test_baselines.py` | `System/tests/test_baselines.py` | 4057 | 346f99ad453b8cdb5e8b2526865b90e17d8e1e3ce762af467dc147b0ee469a9d |
| `System/tests/test_build_reification_patterns.py` | `System/tests/test_build_reification_patterns.py` | 3372 | 5b6fbf232156c25d7674585e1c68afbb5c7427d823450631a0cf781a0bfb2216 |
| `System/tests/test_city_fixes_v1.py` | `System/tests/test_city_fixes_v1.py` | 13599 | 2f8cdbab05095e9c7b568e9457c25caec3e566cc18cb90155334db9c0e858b0b |
| `System/tests/test_generation_fixes_v1.py` | `System/tests/test_generation_fixes_v1.py` | 13544 | d8bc6e438cb59e73020caad6d9c3443252f88a53d5a974c42b6a2ddd1fb815e1 |
| `System/tests/test_query_lemmatization_symmetry.py` | `System/tests/test_query_lemmatization_symmetry.py` | 1387 | d27c1ad9c852874a47d06c7b4111806884c2c7cd1da81344ef42f446ae302679 |
| `System/tests/test_reification_dynamic_injection.py` | `System/tests/test_reification_dynamic_injection.py` | 5248 | 5bf1119e15e8b2a7149f9ef961e3e8e5fa10030fb47b25cc7566dd3fb369800b |
| `System/tests/test_reification_integration.py` | `System/tests/test_reification_integration.py` | 4393 | 84311e7170b14d89394111b0dbcfa386f87e3d0b12004238f5ae930f419404f2 |
| `System/tests/test_sparql_count_fallback.py` | `System/tests/test_sparql_count_fallback.py` | 2393 | f155e395df758caf0374de5e74fbce9854c6c6f33fbf4264ca1e9c733e9317ea |
| `System/tests/test_sparql_postprocess.py` | `System/tests/test_sparql_postprocess.py` | 3162 | 2db0435c79706841eeddecc199c8bc48914af816771516e9427d8bd88c636a4d |
| `System/tests/test_v10_fixes.py` | `System/tests/test_v10_fixes.py` | 11881 | 008f5b1ed94014bad85114f096167efe0204ce8d046c070b287108bb2b88c88b |
| `System/tests/test_v8_improvements.py` | `System/tests/test_v8_improvements.py` | 11093 | 3d3e760a4fadac74aec5c7f305a6975f18820899e6bf0f35852aceb12061ceda |
| `System/tests/test_v9_fixes.py` | `System/tests/test_v9_fixes.py` | 5931 | 2af2bf18cba661d320d37d6c34f9c5c96382d9f2260ca80493be4788d95de458 |
| `System/v10_fixes.py` | `System/v10_fixes.py` | 32135 | 9c4594746c83422729528744512691fd04e4688738d642ae7ed4861308f7b36c |
| `System/v8_improvements.py` | `System/v8_improvements.py` | 19336 | ad5c97a8811b0696428450df67c01b2383a5454f0db8b337b377498337591b45 |
| `System/v9_fixes.py` | `System/v9_fixes.py` | 12814 | 8c92903eb175304c541e4417c92e70879e2d931416bc15c0259ffbb4e51afed9 |
| `data/bundle_embeddings.npy` | `data/bundle_embeddings.npy` | 13952 | a29283230bc74d47a74b493a8e78116f85eb9031dcb1bfe22c0f406337402e82 |
| `data/bundles.json` | `data/bundles.json` | 23205 | 079d9ea34b05bfafb73d53297742bbfd97bf15087f063b797651f96ecdcce1ed |
| `data/few_shot_multihop_count_dataset.json` | `data/few_shot_multihop_count_dataset.json` | 16541 | 0a5a681c77c7996fa8843c996c6517ff8025282f255a47abb54aadd21dbd8144 |
| `data/few_shot_multihop_dataset.json` | `data/few_shot_multihop_dataset.json` | 6268 | bd2261aa05eb602ee1bdb9ac009f680a0ef6229ff95a2bc7a91e7a364d2136f3 |
| `dataset test/README_v10.md` | `dataset test/README_v10.md` | 7848 | 516e5d67028fba836711a771f36118a4b33e44474aeee3f76c64bacaa5f39370 |
| `dataset test/kgqa_eval_dataset_95_v10.csv` | `dataset test/kgqa_eval_dataset_95_v10.csv` | 43944 | 855f7ea07709a5c3aa8ac630697eec114432ab94b0152a84bb727011463c6f2b |
| `dataset test/kgqa_eval_dataset_95_v10.json` | `dataset test/kgqa_eval_dataset_95_v10.json` | 107605 | a6af43ca048efd6a6c85bf8a8e54c35ffcdb1d647bbf2b0ee7f777b4de59564b |
| `kgqa_decomposer/__init__.py` | `kgqa_decomposer/__init__.py` | 62 | 40e734cc070bda4d78061cfafaddf2aaf35c711549160a0ae2c045c6b926ca99 |
| `kgqa_decomposer/config.py` | `kgqa_decomposer/config.py` | 1241 | 862a28940b05ffbef47f64e4cc40b6d37952a88d398a55a7542dab98e3d2f37e |
| `kgqa_decomposer/decomposition/__init__.py` | `kgqa_decomposer/decomposition/__init__.py` | 65 | 6b497225a2f8eb8c11e2c22687735b66541f3d9b8c000fc42fdd09b27d66a055 |
| `kgqa_decomposer/decomposition/llm_client.py` | `kgqa_decomposer/decomposition/llm_client.py` | 2029 | dccb261ab329622d381fdc03ee84d25a63925df83f563f29cc13c9a19e4cc2b6 |
| `kgqa_decomposer/decomposition/prompt_builder_count.py` | `kgqa_decomposer/decomposition/prompt_builder_count.py` | 12662 | 07d12830c15af0e2cc6e41b2afaf1d8f4b264f44f203d9ca3779cf0a0be1c0a9 |
| `kgqa_decomposer/models.py` | `kgqa_decomposer/models.py` | 1193 | bf44fd0b2337acdaf510b17b8e3f57fe04c928d2f1106d26b9077478de43b5e0 |
| `kgqa_decomposer/routing/__init__.py` | `kgqa_decomposer/routing/__init__.py` | 111 | cb955a6436e0f6260c95771620c1d23264bb7b866c6b6a65ce1596556a712eef |
| `kgqa_decomposer/routing/embedding_router.py` | `kgqa_decomposer/routing/embedding_router.py` | 1673 | db37b4d1df4c4e94c5431b3eef3f38cecc304340543da082bec6a525897b5b04 |
| `kgqa_decomposer/routing/keyword_router.py` | `kgqa_decomposer/routing/keyword_router.py` | 1453 | e8a09ddad8521b6b3f0eac0c38982d6cd255e605cd346bd07a9a8226e67f8978 |
| `kgqa_decomposer/routing/router.py` | `kgqa_decomposer/routing/router.py` | 8270 | 5e6750a8755d0e29f8ba25e7d621cf55422b7b812d84efb7f28052588b051b5a |
| `kgqa_decomposer/schema_bundles/__init__.py` | `kgqa_decomposer/schema_bundles/__init__.py` | 220 | 2dcd94e01c4488eda8c179daa5a80b8ba26b36498f1d304f47c3aa24e726b58f |
| `kgqa_decomposer/schema_bundles/builder.py` | `kgqa_decomposer/schema_bundles/builder.py` | 3146 | 7b8e97e4847d9b18b00d3f69497f996c9320cdcd7c07f9fb8f8f2f991a4de94c |
| `kgqa_decomposer/schema_bundles/bundle.py` | `kgqa_decomposer/schema_bundles/bundle.py` | 994 | 8e262ce45cfddeb90539b7b043105f52961066adbbb07748a7ae539934b455d9 |
| `kgqa_decomposer/schema_bundles/registry.py` | `kgqa_decomposer/schema_bundles/registry.py` | 1488 | fac5e6b4bea164d20af7ee21b9bc8e60a71cc9549ad8e214e907cdaae0f5cc46 |
| `scripts/build_bundles.py` | `scripts/build_bundles.py` | 968 | 5b9c80a692f9514f774df0f467af465fe28bf64ea2e4de3f3a71fc3d05ea13e0 |
| `tests/conftest.py` | `tests/conftest.py` | 193 | ff280205172ce97530e329b2c34eb68e94852b4c5a1df82416d7ce0c67c47e3b |
| `tests/fixtures/mini_kg.ttl` | `tests/fixtures/mini_kg.ttl` | 2148 | 59acae46b2faa150825d69d160420d05b7be7edb877d3156e7fe235c6c4aa33c |
| `tests/test_builder.py` | `tests/test_builder.py` | 1478 | 46152fcb22bc2a5a3c49f97a3b39c246d5e8196a0e592dd950f57e47d686b533 |
| `tests/test_decomposer.py` | `tests/test_decomposer.py` | 7383 | c66b25bb1509383b6903478330469f79fb1b7db8847968494d321d0bb896c327 |
| `tests/test_router.py` | `tests/test_router.py` | 2899 | 271ffda0396b2473173664a0e8991d02432f23655ebc87f657ab81fa0dce28cc |
| `tests/test_validator.py` | `tests/test_validator.py` | 1324 | 11caecf029649343bd8c0dafc426afb7ea65d1ea4ad53bc498f20d88bc2c0c78 |
| `extras/Application/README_KGQA_GRAPH.md` | `Application/README_KGQA_GRAPH.md` | 2355 | d150540300f38d5165fd718f9ed16d9ebf8db0d5cd1979f97d637114496d19f6 |
| `extras/Application/app.py` | `Application/app.py` | 22633 | 02f5aadc103ed264688901b70f38a0387aa9edbfbc64838fc2357646cc5e2b0d |
| `extras/README_LLM_SPARQL_PROMPTS.md` | `README_LLM_SPARQL_PROMPTS.md` | 33798 | f42097ebf272e52a915d2abfeedba7eab8cc0cc44d43daf8825392ac98eb972c |
| `extras/README_PROMPT_BUILDER_WALKTHROUGH.md` | `README_PROMPT_BUILDER_WALKTHROUGH.md` | 24575 | 7001cb97b8e8aba0f4c8eb0215095dcb447df1f615461c14e3f10a679300eeb3 |
| `extras/README_SYSTEM_WALKTHROUGH.md` | `README_SYSTEM_WALKTHROUGH.md` | 58573 | e39b44d4bc7cf97c29820943273cd9f27d72881ac63f10cb8f6a0163744254da |
| `extras/README_SYSTEM_WALKTHROUGH_SUMMARY.md` | `README_SYSTEM_WALKTHROUGH_SUMMARY.md` | 5522 | 890a75c29ab4bde22516950627285c4079823f16995f531e201a4b29251033cd |
| `extras/System/README_DECOMPOSERS.md` | `System/README_DECOMPOSERS.md` | 27553 | c87c8324d116b5279c7521a68db16768b47e8e8a0d511cad521268d5a1d40e8d |
| `extras/System/README_ENTITY_EXTRACTION_LINKING.md` | `System/README_ENTITY_EXTRACTION_LINKING.md` | 48704 | f78ed1e32e0e24391c6bc7951bc5d06479825b35c37457ff1b40dc55d4c9e112 |
| `extras/System/README_MULTI_HOP_COUNT_PROMPT_BUILDER.md` | `System/README_MULTI_HOP_COUNT_PROMPT_BUILDER.md` | 31014 | 62cd7fcf692e803982af5a98e672216dce933844956245a145e6d0ba26275e20 |
| `extras/System/README_MULTI_HOP_PROMPT_BUILDER.md` | `System/README_MULTI_HOP_PROMPT_BUILDER.md` | 39275 | b53c688c812ff35b005107d068453127ffa2f748f65d82312bbf6b4358b2c14c |
| `extras/System/README_OFFLINE_PREPARATION_PIPELINE.md` | `System/README_OFFLINE_PREPARATION_PIPELINE.md` | 58108 | 3b19d1954e584f58eeec23a528ed8c2fa28086499da45f831aea0041a5450bba |
| `extras/System/README_SINGLE_HOP_PIPELINE.md` | `System/README_SINGLE_HOP_PIPELINE.md` | 16281 | 16fc1d32f3a069124b39c4369fc6ea39ce11183c11ac4fc5db06d74e802fdb61 |
| `extras/System/README_SINGLE_HOP_PROMPT_BUILDER.md` | `System/README_SINGLE_HOP_PROMPT_BUILDER.md` | 43535 | 46ff6760a5afb9fb56aa6c933848432dcb45c3f473ab2985c29ee4b602de865c |
| `extras/System/README_pipeline_multihop.md` | `System/README_pipeline_multihop.md` | 19660 | b2eb078d13220c7668357bad4b43fde42a628704fa832b98f3f2b2d07542d24b |
| `extras/System/README_pipeline_multihop_count.md` | `System/README_pipeline_multihop_count.md` | 22900 | 0b114790c3b2774e12429c1c1e56f438fe906fd6edfd947912d83317a2aa6ba4 |
| `extras/System/README_pipeline_single_hop.md` | `System/README_pipeline_single_hop.md` | 12850 | e65cf9b6ce6c7c47004d5fbb51810348ed5708a7e493e5a6bc44c69a775ed362 |
| `extras/System/README_pipeline_single_hop_count.md` | `System/README_pipeline_single_hop_count.md` | 8587 | 6df9277ab9f9f4a0521dbee2343fa0c70bfcd5c518c3531eb4844d28ab5445d2 |
| `extras/System/dictionnaire/build_embeddings.py` | `System/dictionnaire/build_embeddings.py` | 18716 | aec94072f107eee2574f0f448719b808af7549812cb761ccec529ab936d4096e |
| `extras/System/dictionnaire/dictionary_sync/__init__.py` | `System/dictionnaire/dictionary_sync/__init__.py` | 183 | 69fa6279b24ded9dd4f8b5f6c5cd82a4bfa9e9bf95898b818ce4b9056040514d |
| `extras/System/dictionnaire/dictionary_sync/config.py` | `System/dictionnaire/dictionary_sync/config.py` | 459 | 409350c84be25f73e5cdccadf19b0a0ff884b6120a222a9a7524f9f34ff40f74 |
| `extras/System/dictionnaire/dictionary_sync/diff_engine.py` | `System/dictionnaire/dictionary_sync/diff_engine.py` | 1188 | 3fd23a054e5afabd2352816392efb2db4b12f65275c9ae6bfc46bde061d5bbb4 |
| `extras/System/dictionnaire/dictionary_sync/fingerprint.py` | `System/dictionnaire/dictionary_sync/fingerprint.py` | 1286 | 8cb8ea0a2e46282b12d9b3f986733d6bd2195fcad27be25c2fd18d2ffcb7d3fe |
| `extras/System/dictionnaire/dictionary_sync/io_utils.py` | `System/dictionnaire/dictionary_sync/io_utils.py` | 2030 | 0f16ec8f52f7d4bee4f896f4b7259f69844fad5cf8547fe71ddc67ef92070a06 |
| `extras/System/dictionnaire/dictionary_sync/kg_extractor.py` | `System/dictionnaire/dictionary_sync/kg_extractor.py` | 5063 | dc2f5901a8ea0ce54107c6f2ec9f800262ad4dc47cda1874e4da6ff6b2b3a24f |
| `extras/System/dictionnaire/dictionary_sync/llm_enricher.py` | `System/dictionnaire/dictionary_sync/llm_enricher.py` | 3670 | bb61432a2f21be962bdac227b710e5794aa959257146d66c522ab221f0573b93 |
| `extras/System/dictionnaire/dictionary_sync/merge.py` | `System/dictionnaire/dictionary_sync/merge.py` | 1764 | 33eba851ec63cf3cb27fed44eeddaaaf193e93b0b93387cdd9c419431bdb19a5 |
| `extras/System/dictionnaire/dictionary_sync/models.py` | `System/dictionnaire/dictionary_sync/models.py` | 3224 | 1c89d4bc9629fbe491d945e84c41db2cb4ddb7893aa83bb757e663401ff4470b |
| `extras/System/dictionnaire/dictionary_sync/sync_dictionary.py` | `System/dictionnaire/dictionary_sync/sync_dictionary.py` | 6481 | 448a590325e3b1d649b637b139f25857d459f58ac214426029ec7f090e894406 |
| `extras/System/dictionnaire/dictionary_sync/validators.py` | `System/dictionnaire/dictionary_sync/validators.py` | 1290 | dc99606a9e1d29c3df9d355229641e1d7c622f35b6cf48c201d5fe0579c04a01 |
| `extras/System/dictionnaire/extract_and_enrich.py` | `System/dictionnaire/extract_and_enrich.py` | 23173 | 7896915360ae1fea82a00c50ad615f77653ec7cc3c13bfe4214f4a7b1ecfa214 |
| `extras/System/dictionnaire/index_chroma_from_embeddings.py` | `System/dictionnaire/index_chroma_from_embeddings.py` | 27370 | 22dd0b26bd2e9020c0cf6e12a513ddd9af09d8c551a345e70107b18269f3f2d6 |
| `extras/System/dictionnaire/kg_dict_step1_kg.jsonl` | `System/dictionnaire/kg_dict_step1_kg.jsonl` | 2430455 | 89b447148c175a879463fbc6a82536037f2420f1355d55cfe6ee852f4a7f6874 |
| `extras/System/dictionnaire/kg_dict_step2_dataset.jsonl` | `System/dictionnaire/kg_dict_step2_dataset.jsonl` | 2440489 | 05651632757d865825a14d12640b70050ad75b0a5399daa95a0a6d456052c7bc |
| `extras/System/dictionnaire/kg_dict_step3_llm.jsonl` | `System/dictionnaire/kg_dict_step3_llm.jsonl` | 2445452 | 64129093579b1fb13e7c3d4d25f4fae7d27d35b74b2ad5536a7c5b77323ebc64 |
| `extras/System/dictionnaire/label_cleaning.py` | `System/dictionnaire/label_cleaning.py` | 1818 | c4e28e54f0a1dff4d7c58c8320e15ba92c9d393529e153aba47990c78fce6285 |
| `extras/System/dictionnaire/merge_and_lemmatize.py` | `System/dictionnaire/merge_and_lemmatize.py` | 33050 | fe074431e806d5ffd4270c8a29f7a93fab3d9e35f88e61a9e4321b89572ba93e |
| `extras/System/dictionnaire/normalize_dictionary.py` | `System/dictionnaire/normalize_dictionary.py` | 12181 | 5ed984ed033da72b33eed2131b27317ce110d1d2d786e786f78694cc278e04dd |
| `extras/System/requirements.txt` | `System/requirements.txt` | 125 | 32ccb4c8144a3dd6c0a159975275f1b0d104efb7b03ab1d648f389d7a0cc1c26 |
| `extras/pyproject.toml` | `pyproject.toml` | 455 | d793426b28da4b44976968e6dd825ff6ec67dd665ba82a8e34cd2232ef0aa5ef |
