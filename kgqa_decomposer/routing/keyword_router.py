"""Keyword-based routing signal."""

from __future__ import annotations

import re
from typing import Iterable

from kgqa_decomposer.models import Bundle

NON_ALNUM = re.compile(r"[^a-z0-9\s]+")
MULTISPACE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    lowered = text.lower()
    cleaned = NON_ALNUM.sub(" ", lowered)
    return MULTISPACE.sub(" ", cleaned).strip()


def keyword_match_count(question: str, keywords: Iterable[str]) -> int:
    normalized_question = normalize_text(question)
    if not normalized_question:
        return 0
    question_tokens = normalized_question.split()
    matches = 0
    for keyword in keywords:
        normalized_keyword = normalize_text(keyword)
        if not normalized_keyword:
            continue
        keyword_tokens = normalized_keyword.split()
        token_count = len(keyword_tokens)
        found = False
        for start in range(0, max(len(question_tokens) - token_count + 1, 0)):
            if question_tokens[start : start + token_count] == keyword_tokens:
                found = True
                break
        if found:
            matches += 1
    return matches


class KeywordRouter:
    """Compute keyword match counts for each bundle."""

    def score(self, question: str, bundles: list[Bundle]) -> dict[str, int]:
        return {bundle.name: keyword_match_count(question, bundle.keywords) for bundle in bundles}

