"""
Primary KG mention extractor adapter for KGQA.

This module now uses ``kg_span_extractor.KGSpanExtractor`` as the canonical
mention extraction engine and exposes a project-compatible output contract for
downstream Chroma retrieval.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from dictionnaire.lemmatization_shared import normalize_and_lemmatize_text
from dictionnaire.shared_normalize import normalize_text

from entity_extraction import config
from kg_span_extractor import ExtractedSpan, KGSpanExtractor

logger = logging.getLogger(__name__)


class SpanExtractor:
    def __init__(
        self,
        ontology_path: str | None = None,
        dictionary_terms: Any = None,
        enable_ernie: bool | None = None,
    ) -> None:
        self._extractor = KGSpanExtractor()
        self._max_mentions = max(1, int(config.MAX_MENTIONS_TO_CHROMA))
        self._include_generic = bool(config.INCLUDE_GENERIC_SCHEMA_CONCEPTS)
        self._include_structured_numeric = bool(config.INCLUDE_STRUCTURED_NUMERIC_SPANS)
        self._include_date_spans = bool(config.INCLUDE_DATE_SPANS)
        self._generic_singletons = {"person", "household", "address"}
        self._generic_phrases = {
            "commenced on",
            "started on",
            "begins on",
            "ends on",
            "member of household",
        }
        self._date_re = re.compile(
            r"(?:\b\d{4}-\d{2}-\d{2}\b)|(?:\b(?:january|february|march|april|may|june|"
            r"july|august|september|october|november|december)\s+\d{1,2},?\s+\d{4}\b)",
            re.IGNORECASE,
        )
        use_ernie = config.ENABLE_ERNIE_EXTRACTION if enable_ernie is None else bool(enable_ernie)
        self._ernie = None
        if use_ernie:
            try:
                from entity_extraction.ernie_extractor import ErnieMentionExtractor

                self._ernie = ErnieMentionExtractor(
                    model_name_or_path=config.ERNIE_MODEL_NAME_OR_PATH,
                    device=config.ERNIE_DEVICE,
                    aggregation_strategy=config.ERNIE_AGGREGATION_STRATEGY,
                )
            except Exception as ex:  # pragma: no cover - env-specific
                logger.warning("ERNIE extractor disabled: %s", ex)
                self._ernie = None

    def extract(self, question: str) -> dict[str, list[dict[str, str]]]:
        trace = self.extract_with_trace(question)
        return {"spans": trace["final_spans"]}

    def extract_with_trace(self, question: str) -> dict[str, object]:
        """
        Return extraction output plus debug-friendly intermediate artifacts.

        Keys:
            normalized_question: str
            cleaned_question: str
            raw_generated_spans: list[str]
            ernie_spans: list[str]
            merged_spans: list[dict[str, str]]
            final_spans: list[dict[str, str]]
        """
        normalized_q = normalize_text(question)
        extracted = self._extractor.extract(question)
        rule_spans, structured_constraints = self._adapt_rule_spans_for_pipeline(extracted)
        cleaned_q = self._build_cleaned_question(normalized_q, structured_constraints)
        ernie_spans = self.extract_ernie_spans(cleaned_q)
        merged_spans = self.merge_spans(rule_spans, ernie_spans)
        final_spans = merged_spans[: self._max_mentions]
        return {
            "normalized_question": normalized_q,
            "cleaned_question": cleaned_q,
            "raw_generated_spans": [s.text for s in extracted if s.queryable],
            "ernie_spans": [s["text"] for s in ernie_spans],
            "merged_spans": merged_spans,
            "final_spans": final_spans,
            "structured_constraints": structured_constraints,
        }

    def _build_cleaned_question(
        self, normalized_question: str, structured_constraints: list[dict[str, str]]
    ) -> str:
        cleaned = normalized_question
        norms = sorted(
            {
                (c.get("normalized") or "").strip()
                for c in structured_constraints
                if (c.get("normalized") or "").strip()
            },
            key=len,
            reverse=True,
        )
        for norm in norms:
            pat = r"\b" + re.escape(norm) + r"\b"
            cleaned = re.sub(pat, " ", cleaned)
        while re.search(r",\s*,", cleaned):
            cleaned = re.sub(r",\s*,", ",", cleaned)
        cleaned = re.sub(r"\(\s*,", "(", cleaned)
        cleaned = re.sub(r",\s*\)", ")", cleaned)
        cleaned = re.sub(r"\s+,", ",", cleaned)
        cleaned = re.sub(r",+", ",", cleaned)
        cleaned = re.sub(r"\bwho\s+is\s*,", "who is", cleaned)
        cleaned = re.sub(r",\s+(?=[,.?!;])", "", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" \t,;,.?!")
        return cleaned

    def _adapt_rule_spans_for_pipeline(
        self, extracted: list[ExtractedSpan]
    ) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
        mention_rows: list[dict[str, str]] = []
        constraints: list[dict[str, str]] = []
        seen: set[str] = set()

        for span in extracted:
            base_norm = (getattr(span, "normalized_text", None) or "").strip()
            normalized = normalize_text(base_norm or span.text)
            if not normalized:
                continue

            if not span.queryable or span.span_type == "literal_constraint":
                constraints.append(
                    {
                        "text": span.text,
                        "normalized": normalized,
                        "type": "constraint",
                        "kg_target": span.kg_target,
                        "source": "kg_rule",
                    }
                )
                if self._include_structured_numeric or span.span_type == "literal_constraint":
                    mention_rows.append(
                        {
                            "text": span.text,
                            "normalized": normalized,
                            "type": "constraint",
                            "source": "kg_rule",
                        }
                    )
                continue

            if not self._include_date_spans and self._date_re.search(normalized):
                continue
            if (not self._include_generic) and normalized in self._generic_singletons:
                continue
            if normalized in self._generic_phrases:
                continue

            if normalized in seen:
                continue
            seen.add(normalized)
            mention_rows.append(
                {
                    "text": span.text,
                    "normalized": normalized,
                    "lemmatized_text": normalize_and_lemmatize_text(span.text),
                    "type": "concept",
                    "source": "kg_rule",
                }
            )

        mention_rows.sort(key=lambda s: (-len(s["normalized"].split()), -len(s["normalized"])))
        return mention_rows, constraints

    def extract_ernie_spans(self, text: str) -> list[dict[str, str]]:
        if self._ernie is None:
            return []
        try:
            ernie_mentions = self._ernie.extract(text, max_mentions=int(config.ERNIE_MAX_MENTIONS))
        except Exception as ex:  # pragma: no cover - runtime guard
            logger.warning("ERNIE extraction failed; continuing with rules only: %s", ex)
            return []

        spans: list[dict[str, str]] = []
        for mention in ernie_mentions:
            mention_text = str(mention.get("text") or "").strip()
            normalized = normalize_text(mention_text)
            if not normalized:
                continue
            if (not self._include_generic) and normalized in self._generic_singletons:
                continue
            if normalized in self._generic_phrases:
                continue
            spans.append(
                {
                    "text": mention_text,
                    "normalized": normalized,
                    "lemmatized_text": normalize_and_lemmatize_text(mention_text),
                    "type": "concept",
                    "source": "ernie",
                    "start": str(mention.get("start")) if mention.get("start") is not None else "",
                    "end": str(mention.get("end")) if mention.get("end") is not None else "",
                    "label": str(mention.get("label") or ""),
                }
            )
        return spans

    def merge_spans(
        self, rule_spans: list[dict[str, str]], ernie_spans: list[dict[str, str]]
    ) -> list[dict[str, str]]:
        combined: list[dict[str, str]] = []
        by_norm: dict[str, dict[str, str]] = {}

        for span in rule_spans:
            norm = normalize_text(str(span.get("text") or ""))
            if not norm:
                continue
            row = {
                "text": str(span.get("text") or "").strip(),
                "normalized": norm,
                "lemmatized_text": normalize_and_lemmatize_text(str(span.get("text") or "").strip()),
                "type": str(span.get("type") or "concept"),
                "source": str(span.get("source") or "kg_rule"),
            }
            if norm not in by_norm:
                by_norm[norm] = row
                combined.append(row)

        for span in ernie_spans:
            norm = normalize_text(str(span.get("text") or ""))
            if not norm:
                continue
            existing = by_norm.get(norm)
            if existing is not None:
                existing["source"] = "both"
                if len(str(span.get("text") or "")) > len(existing["text"]):
                    existing["text"] = str(span.get("text") or "").strip()
                    existing["lemmatized_text"] = normalize_and_lemmatize_text(existing["text"])
                continue
            row = {
                "text": str(span.get("text") or "").strip(),
                "normalized": norm,
                "lemmatized_text": normalize_and_lemmatize_text(str(span.get("text") or "").strip()),
                "type": str(span.get("type") or "concept"),
                "source": "ernie",
            }
            by_norm[norm] = row
            combined.append(row)

        combined.sort(key=lambda s: (-len(s["normalized"]), -len(s["normalized"].split())))
        kept: list[dict[str, str]] = []
        for span in combined:
            norm = span["normalized"]
            if any(norm in k["normalized"] for k in kept):
                continue
            kept.append(span)
        kept.sort(key=lambda s: (-len(s["normalized"].split()), -len(s["normalized"])))
        return kept
