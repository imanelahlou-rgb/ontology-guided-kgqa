from __future__ import annotations

import re

_WS_RE = re.compile(r"\s+")
_DIGITS_RE = re.compile(r"^\d+$")
_ALPHA_RE = re.compile(r"[A-Za-z]")


def _is_identifier_like_numeric_token(token: str) -> bool:
    """
    Conservative heuristic for ID-like numeric fragments.

    We only remove obvious machine-like identifiers:
    - zero-padded blocks (e.g., 007, 000010, 01983)
    - long numeric blocks (>=5 digits)
    """
    if not _DIGITS_RE.fullmatch(token):
        return False
    if len(token) >= 5:
        return True
    if len(token) >= 2 and token.startswith("0"):
        return True
    return False


def clean_entity_label(raw_label: str) -> str:
    """
    Remove obvious ID-like numeric noise from label edges.

    Rules:
    - collapse whitespace
    - remove leading/trailing ID-like numeric tokens conservatively
    - keep internal numeric tokens (they may be semantic)
    - return empty string when no textual signal remains
    """
    if not isinstance(raw_label, str):
        return ""
    label = _WS_RE.sub(" ", raw_label).strip()
    if not label:
        return ""

    tokens = [tok for tok in label.split(" ") if tok]
    if not tokens:
        return ""

    # If the label has no alphabetic content, we treat it as non-human canonical text.
    if not any(_ALPHA_RE.search(tok) for tok in tokens):
        return ""

    while len(tokens) > 1 and _is_identifier_like_numeric_token(tokens[0]):
        tokens.pop(0)
    while len(tokens) > 1 and _is_identifier_like_numeric_token(tokens[-1]):
        tokens.pop()

    cleaned = _WS_RE.sub(" ", " ".join(tokens)).strip()
    if not cleaned:
        return ""
    if not any(_ALPHA_RE.search(tok) for tok in cleaned.split(" ")):
        return ""
    return cleaned

