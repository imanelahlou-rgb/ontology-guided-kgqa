"""
SPARQL post-processing: validate and repair PREFIX declarations before execution.

Detects LLM-hallucinated or context-derived malformed namespace URIs (e.g. two
http(s) schemes glued into one PREFIX line) and repairs QName usages in the query body.
"""

from __future__ import annotations

import logging
import re

log = logging.getLogger(__name__)

_PREFIX_LINE_RE = re.compile(
    r"^\s*PREFIX\s+([a-zA-Z_][\w]*)\s*:\s*<\s*([^>]*?)\s*>\s*$",
    re.IGNORECASE,
)
_QNAME_RE = re.compile(r"(?<![?</\w:])([a-zA-Z_][\w]*):([\w-]+)")
_HTTP_SCHEME_RE = re.compile(r"https?://", re.IGNORECASE)


def is_valid_prefix_uri(uri: str) -> bool:
    """
    Return True when ``uri`` is a single well-formed namespace URI for PREFIX.

    Rejects whitespace, multiple http(s) schemes, and glued fragments such as
    ``...COVID#State_http://...Person/``.
    """
    text = str(uri or "").strip()
    if not text:
        return False
    if re.search(r"\s", text):
        return False
    if len(_HTTP_SCHEME_RE.findall(text)) != 1:
        return False
    if re.search(r"#.*https?://", text, re.IGNORECASE):
        return False
    if re.search(r"_https?://", text, re.IGNORECASE):
        return False
    if not text.startswith(("http://", "https://")):
        return False
    return True


def split_concatenated_uri_uris(uri: str) -> list[str]:
    """Extract individual http(s) URIs from a malformed glued namespace string."""
    text = str(uri or "").strip()
    if not text:
        return []
    normalized = re.sub(r"(_)(https?://)", r" \2", text, flags=re.IGNORECASE)
    found = re.findall(r"https?://[^\s<>\"']+", normalized)
    deduped: list[str] = []
    seen: set[str] = set()
    for item in found:
        candidate = item.rstrip("/#")
        if candidate and candidate not in seen:
            seen.add(candidate)
            deduped.append(item if item.endswith(("/", "#")) else item)
    return deduped


def _alias_from_namespace(namespace: str) -> str:
    ns = namespace.rstrip("#/")
    if not ns:
        return "p0"
    segment = ns.rsplit("/", maxsplit=1)[-1].rsplit("#", maxsplit=1)[-1].strip().lower()
    segment = re.sub(r"[^a-z0-9_]", "", segment)
    segment = re.sub(r"^[^a-z]+", "", segment)
    return (segment[:10] or "p0")


def _expand_qname_with_namespace(namespace: str, local: str) -> str:
    ns = str(namespace or "").strip()
    local = str(local or "").strip()
    if not ns or not local:
        return f"<{ns}{local}>"
    if ns.endswith(("#", "/")):
        return f"<{ns}{local}>"
    if "#" in ns:
        return f"<{ns}{local}>"
    return f"<{ns}/{local}>"


def _salvaged_prefix_namespaces(malformed_uri: str) -> list[str]:
    """Return valid PREFIX namespace URIs salvaged from a malformed declaration."""
    namespaces: list[str] = []
    seen: set[str] = set()
    for piece in split_concatenated_uri_uris(malformed_uri):
        if piece.endswith(("#", "/")):
            candidate = piece
        else:
            hash_idx = piece.rfind("#")
            slash_idx = piece.rfind("/")
            cut = max(hash_idx, slash_idx)
            candidate = piece[: cut + 1] if cut >= 0 else piece
        if is_valid_prefix_uri(candidate) and candidate not in seen:
            seen.add(candidate)
            namespaces.append(candidate)
    return namespaces


def _choose_repair_term(
    alias: str,
    local: str,
    bad_namespace: str,
    valid_prefixes: dict[str, str],
    fallback_prefixes: dict[str, str],
) -> str:
    """Pick a repaired term for a QName that used a removed malformed prefix."""
    if alias in fallback_prefixes and is_valid_prefix_uri(fallback_prefixes[alias]):
        good_ns = fallback_prefixes[alias]
        known_alias = next(
            (a for a, u in valid_prefixes.items() if u == good_ns),
            alias if good_ns == valid_prefixes.get(alias) else None,
        )
        if known_alias:
            return f"{known_alias}:{local}"
        return _expand_qname_with_namespace(good_ns, local)

    combined = {**valid_prefixes, **fallback_prefixes}
    if local[:1].isupper() and local[0].isalpha():
        for pref_alias, pref_uri in combined.items():
            if is_valid_prefix_uri(pref_uri) and "COVID#" in pref_uri:
                return f"{pref_alias}:{local}"

    if local.startswith("person_"):
        if "_http" in bad_namespace or "#" in bad_namespace and "http" in bad_namespace:
            return _expand_qname_with_namespace(bad_namespace, local)
        for pref_alias, pref_uri in combined.items():
            if is_valid_prefix_uri(pref_uri) and pref_uri.endswith("Person/"):
                return _expand_qname_with_namespace(pref_uri, local)

    for salvaged_ns in _salvaged_prefix_namespaces(bad_namespace):
        known_alias = next(
            (a for a, u in valid_prefixes.items() if u == salvaged_ns),
            None,
        )
        if known_alias:
            return f"{known_alias}:{local}"

    log.warning(
        "Repairing QName %s:%s using namespace from removed malformed PREFIX",
        alias,
        local,
    )
    return _expand_qname_with_namespace(bad_namespace, local)


def _parse_prefix_lines(sparql: str) -> tuple[list[str], list[str], dict[str, str], dict[str, str]]:
    """
    Split SPARQL into prefix lines and body.

    Returns ``(prefix_lines, body_lines, valid_prefixes, removed_prefixes)`` where
    ``removed_prefixes`` maps alias -> malformed namespace URI.
    """
    prefix_lines: list[str] = []
    body_lines: list[str] = []
    valid_prefixes: dict[str, str] = {}
    removed_prefixes: dict[str, str] = {}
    seen_non_prefix = False

    for line in sparql.splitlines():
        match = _PREFIX_LINE_RE.match(line)
        if match and not seen_non_prefix:
            alias = match.group(1)
            uri = match.group(2).strip()
            prefix_lines.append(line)
            if is_valid_prefix_uri(uri):
                valid_prefixes[alias] = uri
            else:
                log.warning(
                    "Malformed PREFIX declaration removed: %s: <%s>",
                    alias,
                    uri,
                )
                removed_prefixes[alias] = uri
                for salvaged_ns in _salvaged_prefix_namespaces(uri):
                    salvaged_alias = _alias_from_namespace(salvaged_ns)
                    if salvaged_alias in valid_prefixes:
                        continue
                    valid_prefixes[salvaged_alias] = salvaged_ns
            continue

        if line.strip() == "" and not seen_non_prefix:
            prefix_lines.append(line)
            continue

        seen_non_prefix = True
        body_lines.append(line)

    return prefix_lines, body_lines, valid_prefixes, removed_prefixes


def _repair_body_qnames(
    body: str,
    removed_prefixes: dict[str, str],
    valid_prefixes: dict[str, str],
    fallback_prefixes: dict[str, str],
) -> str:
    """Expand QNames that used removed malformed prefixes into full URI terms."""
    if not removed_prefixes:
        return body

    repaired = body
    for alias, bad_namespace in removed_prefixes.items():
        pattern = re.compile(rf"\b{re.escape(alias)}:([\w-]+)")

        def _replace(match: re.Match[str], bad_alias: str = alias, bad_ns: str = bad_namespace) -> str:
            local = match.group(1)
            return _choose_repair_term(
                bad_alias,
                local,
                bad_ns,
                valid_prefixes,
                fallback_prefixes,
            )

        if pattern.search(repaired):
            repaired = pattern.sub(_replace, repaired)

    return repaired


def _merge_prefixes_for_body(
    body: str,
    valid_prefixes: dict[str, str],
    fallback_prefixes: dict[str, str],
) -> dict[str, str]:
    merged = dict(valid_prefixes)
    for alias, uri in fallback_prefixes.items():
        if not is_valid_prefix_uri(uri):
            continue
        if alias in merged:
            continue
        if re.search(rf"\b{re.escape(alias)}:", body):
            merged[alias] = uri
    return merged


def _format_prefix_block(prefixes: dict[str, str]) -> str:
    lines = [f"PREFIX {alias}: <{uri}>" for alias, uri in prefixes.items()]
    return "\n".join(lines)


def postprocess_sparql(
    sparql: str,
    fallback_prefixes: dict[str, str] | None = None,
) -> str:
    """
    Validate PREFIX declarations, drop malformed ones, and repair QName usages.

    ``fallback_prefixes`` supplies known-good namespaces (e.g. from prompt context)
    for prefixes still referenced in the query body after cleanup.
    """
    text = str(sparql or "").strip()
    if not text:
        return text

    fallback = {
        alias: uri
        for alias, uri in (fallback_prefixes or {}).items()
        if is_valid_prefix_uri(str(uri))
    }

    _prefix_lines, body_lines, valid_prefixes, removed_prefixes = _parse_prefix_lines(text)
    body = "\n".join(body_lines).strip()

    body = _repair_body_qnames(body, removed_prefixes, valid_prefixes, fallback)
    final_prefixes = _merge_prefixes_for_body(body, valid_prefixes, fallback)

    if not final_prefixes and not body:
        return text

    parts: list[str] = []
    if final_prefixes:
        parts.append(_format_prefix_block(final_prefixes))
    if body:
        parts.append(body)
    return "\n\n".join(parts) if parts else text


def filter_valid_prefix_map(prefixes: dict[str, str]) -> dict[str, str]:
    """Return only entries whose namespace URI passes validation."""
    cleaned: dict[str, str] = {}
    for alias, uri in prefixes.items():
        uri_text = str(uri).strip()
        if is_valid_prefix_uri(uri_text):
            cleaned[str(alias)] = uri_text
        else:
            log.warning(
                "Skipping malformed prefix mapping %s: <%s>",
                alias,
                uri_text,
            )
    return cleaned
