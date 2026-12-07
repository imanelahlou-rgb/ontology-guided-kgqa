# Extras

Files kept for reference. They are not imported or read by the framework (verified by tracing the imports from the
entry points and by running the framework without them), and they are not needed to reproduce the article.

- `System/dictionnaire/extract_and_enrich.py`, `merge_and_lemmatize.py`, `normalize_dictionary.py`, `label_cleaning.py`,
  `build_embeddings.py`, `index_chroma_from_embeddings.py`: an alternative dictionary track (enriched and merged
  dictionary with precomputed embeddings) that is not read at question time.
- `System/dictionnaire/dictionary_sync/`: incremental synchronization of the dictionary when the KG changes.
- `System/dictionnaire/kg_dict_step*_*.jsonl`: intermediate outputs of offline Process A (steps 1 to 3).
- `Application/app.py`: earlier interactive interface.
- `*.md` walkthroughs and the earlier `pyproject.toml` and `System/requirements.txt`: development documentation of
  the original project; some passages may describe earlier versions of the code.

The scripts in this folder keep their original relative paths and may need path adjustments to run from here.
