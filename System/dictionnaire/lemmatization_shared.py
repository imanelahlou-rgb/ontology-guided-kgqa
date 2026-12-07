from __future__ import annotations

try:
    import spacy
except ImportError as exc:  # pragma: no cover - runtime environment guard
    raise ImportError("Missing dependency: spacy") from exc

try:
    from dictionnaire.shared_normalize import normalize_text
except ImportError:
    # Script-mode fallback when executed from this directory.
    from shared_normalize import normalize_text  # type: ignore

try:
    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
except OSError as exc:  # pragma: no cover - runtime environment guard
    raise OSError(
        "spaCy model 'en_core_web_sm' is not installed. "
        "Install with: py -3.12 -m spacy download en_core_web_sm"
    ) from exc


def _better_lemma(token) -> str:
    text = token.text.lower()
    lemma = token.lemma_.lower()
    if token.pos_ == "VERB":
        return lemma
    if text.endswith("ed") or text.endswith("ing"):
        try:
            doc2 = nlp(text)
            if doc2 and doc2[0].pos_ == "VERB":
                return doc2[0].lemma_.lower()
        except Exception:
            pass
    return lemma


def lemmatize_normalized_text(text: str) -> str:
    doc = nlp(text or "")
    lemmas: list[str] = []
    for token in doc:
        if token.is_stop or token.is_punct or token.is_space:
            continue
        lemma = _better_lemma(token).strip()
        if lemma:
            lemmas.append(lemma)
    return " ".join(lemmas)


def normalize_and_lemmatize_text(text: str) -> str:
    normalized = normalize_text(text)
    return lemmatize_normalized_text(normalized)
