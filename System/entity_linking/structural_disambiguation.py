from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import networkx as nx
from rdflib import Graph

from entity_linking.config import CrossEncoderRerankConfig

logger = logging.getLogger(__name__)

_CACHE_SINGLETON: dict[str, Any] | None = None
_CACHE_SINGLETON_PATH: Path | None = None


def _to_float01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _build_graph_from_rdf(kg_path: Path, graph_format: str) -> nx.Graph:
    rdf_graph = Graph()
    rdf_graph.parse(str(kg_path), format=graph_format)

    graph = nx.Graph()
    for s, _, o in rdf_graph:
        s_uri = str(s)
        o_uri = str(o)
        if not s_uri or not o_uri:
            continue
        graph.add_node(s_uri)
        graph.add_node(o_uri)
        if s_uri != o_uri:
            graph.add_edge(s_uri, o_uri)
    return graph


def _compute_communities(graph: nx.Graph, seed: int) -> dict[str, int]:
    if graph.number_of_nodes() == 0:
        return {}
    try:
        communities = nx.community.louvain_communities(graph, seed=seed)
    except Exception:
        communities = list(nx.community.greedy_modularity_communities(graph))

    assignment: dict[str, int] = {}
    for idx, community in enumerate(communities):
        for node in community:
            assignment[str(node)] = idx
    return assignment


def _community_coherence(graph: nx.Graph, node: str, node_community: int, communities: dict[str, int]) -> float:
    neighbors = list(graph.neighbors(node))
    total_edges = len(neighbors)
    if total_edges == 0:
        return 0.0
    intra = sum(1 for nb in neighbors if communities.get(str(nb)) == node_community)
    return _to_float01(intra / float(total_edges))


def compute_louvain_centrality_cache(
    *,
    kg_path: Path,
    output_path: Path,
    graph_format: str = "turtle",
    seed: int = 42,
) -> dict[str, Any]:
    graph = _build_graph_from_rdf(kg_path=kg_path, graph_format=graph_format)
    communities = _compute_communities(graph, seed=seed)

    degrees = dict(graph.degree())
    degree_centrality = nx.degree_centrality(graph) if graph.number_of_nodes() > 0 else {}
    betweenness_k = min(100, graph.number_of_nodes()) if graph.number_of_nodes() > 0 else None
    betweenness = (
        nx.betweenness_centrality(graph, k=betweenness_k, seed=seed)
        if graph.number_of_nodes() > 0
        else {}
    )
    pagerank = nx.pagerank(graph, alpha=0.85) if graph.number_of_nodes() > 0 else {}

    nodes_payload: dict[str, Any] = {}
    for node in graph.nodes():
        node_uri = str(node)
        cid = communities.get(node_uri)
        coherence = (
            _community_coherence(graph, node_uri, cid, communities) if cid is not None else 0.0
        )
        nodes_payload[node_uri] = {
            "community_id": cid,
            "degree": int(degrees.get(node, 0)),
            "raw_degree_centrality": float(degree_centrality.get(node, 0.0)),
            "normalized_degree_centrality": _to_float01(float(degree_centrality.get(node, 0.0))),
            "betweenness_centrality": float(betweenness.get(node, 0.0)),
            "pagerank": float(pagerank.get(node, 0.0)),
            "community_coherence_score": float(coherence),
        }

    payload: dict[str, Any] = {
        "meta": {
            "kg_path": str(Path(kg_path).expanduser().resolve()),
            "graph_format": graph_format,
            "seed": int(seed),
            "node_count": graph.number_of_nodes(),
            "edge_count": graph.number_of_edges(),
        },
        "nodes": nodes_payload,
    }

    resolved_output = Path(output_path).expanduser().resolve()
    resolved_output.parent.mkdir(parents=True, exist_ok=True)
    resolved_output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def _safe_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _clamp01(value: float | None) -> float | None:
    if value is None:
        return None
    return max(0.0, min(1.0, float(value)))


def _load_structural_cache(cache_path: Path) -> dict[str, Any]:
    global _CACHE_SINGLETON
    global _CACHE_SINGLETON_PATH
    resolved = cache_path.expanduser().resolve()
    if _CACHE_SINGLETON is not None and _CACHE_SINGLETON_PATH == resolved:
        return _CACHE_SINGLETON
    payload = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("invalid_structural_cache_payload")
    _CACHE_SINGLETON = payload
    _CACHE_SINGLETON_PATH = resolved
    return payload


def _semantic_score(candidate: dict[str, Any]) -> float:
    ce = _safe_float(candidate.get("cross_encoder_score"))
    if ce is not None:
        return ce
    fallback = _safe_float(candidate.get("final_score"))
    return fallback if fallback is not None else -1.0


def _trigger_decision(
    *,
    valid_candidate_count: int,
    top1_score: float | None,
    top2_score: float | None,
    config: CrossEncoderRerankConfig,
) -> tuple[bool, str, float | None]:
    if valid_candidate_count < 2:
        return False, "skipped:valid_candidate_count_lt_2", None
    if top1_score is None or top2_score is None:
        return True, "applied:missing_top_scores", None
    semantic_gap = float(top1_score) - float(top2_score)
    if (
        semantic_gap > config.ambiguity_margin_threshold
        and float(top1_score) >= config.minimum_top1_confidence
    ):
        return False, "skipped:semantic_gap_clear_and_top1_confident", semantic_gap
    return True, "applied:semantic_ambiguity_or_low_confidence", semantic_gap


def _community_frequency(spans: list[dict[str, Any]]) -> dict[str, int]:
    freq: dict[str, int] = {}
    for span in spans:
        for cand in span.get("candidates_after_kg_validation", []):
            cid = cand.get("community_id")
            if cid is None:
                continue
            key = str(cid)
            freq[key] = freq.get(key, 0) + 1
    return freq


def _centrality_score(candidate: dict[str, Any], config: CrossEncoderRerankConfig) -> tuple[float, list[str]]:
    trace_bits: list[str] = []
    deg = _clamp01(_safe_float(candidate.get("degree_centrality")))
    bet = _clamp01(_safe_float(candidate.get("betweenness_centrality")))
    pr = _clamp01(_safe_float(candidate.get("pagerank")))
    weighted_sum = 0.0
    total_weight = 0.0
    if deg is not None:
        weighted_sum += config.structural_degree_weight * deg
        total_weight += config.structural_degree_weight
    else:
        trace_bits.append("missing_degree_centrality")
    if bet is not None:
        weighted_sum += config.structural_betweenness_weight * bet
        total_weight += config.structural_betweenness_weight
    if pr is not None:
        weighted_sum += config.structural_pagerank_weight * pr
        total_weight += config.structural_pagerank_weight
    if total_weight <= 0:
        trace_bits.append("no_centrality_metrics_available")
        return 0.0, trace_bits
    return weighted_sum / total_weight, trace_bits


def apply_structural_disambiguation_to_spans(
    spans: list[dict[str, Any]],
    config: CrossEncoderRerankConfig,
) -> list[dict[str, Any]]:
    if not config.structural_disambiguation_enabled:
        for span in spans:
            span["was_structural_applied"] = False
            span["reason_applied_or_skipped"] = "skipped:structural_disambiguation_disabled"
        return spans

    try:
        payload = _load_structural_cache(config.structural_cache_path)
    except Exception as ex:  # pragma: no cover
        logger.warning("Structural cache unavailable: %s", ex)
        for span in spans:
            span["was_structural_applied"] = False
            span["reason_applied_or_skipped"] = "skipped:structural_cache_unavailable"
            span.setdefault("trace", {}).setdefault("warnings", []).append("structural_cache_unavailable")
        return spans

    nodes = payload.get("nodes", {}) if isinstance(payload, dict) else {}
    community_freq = _community_frequency(spans)
    total_candidates_all_spans = sum(
        len(span.get("candidates_after_kg_validation", [])) for span in spans
    )
    denominator = max(1, total_candidates_all_spans)

    for span in spans:
        if span.get("emit_all_kg_validated_for_span"):
            candidates = list(span.get("candidates_after_kg_validation", []))
            candidates.sort(key=lambda c: str(c.get("uri", "")))
            span["candidates_before"] = [dict(c) for c in candidates]
            span["candidates_after"] = candidates
            span["candidates_after_kg_validation"] = candidates
            span["valid_candidate_count"] = len(candidates)
            span["was_structural_applied"] = False
            span["reason_applied_or_skipped"] = "skipped:property_hint_structural_multi_emit"
            span["top1_final"] = candidates[0] if candidates else None
            if len(candidates) > 1:
                span["final_gap"] = float(candidates[0]["final_score"]) - float(candidates[1]["final_score"])
            else:
                span["final_gap"] = None
            span["ambiguity_flag"] = len(candidates) >= 2
            span.setdefault("trace", {}).setdefault("structural_disambiguation", {})["skipped_reason"] = (
                "property_hint_structural_multi_emit"
            )
            continue

        candidates = list(span.get("candidates_after_kg_validation", []))
        semantic_before = sorted(candidates, key=_semantic_score, reverse=True)
        span["candidates_before"] = [dict(c) for c in semantic_before]
        span["valid_candidate_count"] = len(candidates)

        top1_sem = _semantic_score(semantic_before[0]) if semantic_before else None
        top2_sem = _semantic_score(semantic_before[1]) if len(semantic_before) > 1 else None
        semantic_gap = None if top1_sem is None or top2_sem is None else top1_sem - top2_sem
        span["top1_score"] = top1_sem
        span["top2_score"] = top2_sem
        span["semantic_gap"] = semantic_gap

        should_apply, reason, triggered_gap = _trigger_decision(
            valid_candidate_count=len(candidates),
            top1_score=top1_sem,
            top2_score=top2_sem,
            config=config,
        )
        span["was_structural_applied"] = should_apply
        span["reason_applied_or_skipped"] = reason

        local_trace = {
            "trigger_decision": {
                "valid_candidate_count": len(candidates),
                "top1_score": top1_sem,
                "top2_score": top2_sem,
                "semantic_gap": triggered_gap if triggered_gap is not None else semantic_gap,
                "ambiguity_margin_threshold": config.ambiguity_margin_threshold,
                "minimum_top1_confidence": config.minimum_top1_confidence,
                "reason": reason,
            },
            "community_distribution": dict(community_freq),
            "score_gaps": {},
            "candidate_computation": [],
        }
        span.setdefault("trace", {})["structural_disambiguation"] = local_trace

        if not should_apply:
            semantic_before.sort(key=_semantic_score, reverse=True)
            for idx, cand in enumerate(semantic_before, start=1):
                cand["rank_after_structural"] = idx
                cand["community_coherence_score"] = 0.0
                cand["centrality_score"] = 0.0
                cand["structural_score"] = 0.0
                cand["final_score"] = _semantic_score(cand)
            span["candidates_after"] = semantic_before
            span["candidates_after_kg_validation"] = semantic_before
            span["top1_final"] = semantic_before[0] if semantic_before else None
            final_gap = (
                float(semantic_before[0]["final_score"]) - float(semantic_before[1]["final_score"])
                if len(semantic_before) > 1
                else None
            )
            span["final_gap"] = final_gap
            span["ambiguity_flag"] = (
                final_gap is None or final_gap <= config.ambiguity_margin_threshold
            ) and len(semantic_before) >= 2
            continue

        span_total = len(candidates)
        for cand in candidates:
            node = nodes.get(str(cand.get("uri", "")).strip(), {})
            cid = node.get("community_id")
            degree = (
                node.get("normalized_degree_centrality")
                if node.get("normalized_degree_centrality") is not None
                else node.get("raw_degree_centrality")
            )
            cand["community_id"] = cid
            cand["degree_centrality"] = _safe_float(degree)
            cand["betweenness_centrality"] = _safe_float(node.get("betweenness_centrality"))
            cand["pagerank"] = _safe_float(node.get("pagerank"))

            cached_coherence = _safe_float(node.get("community_coherence_score"))
            if cached_coherence is not None:
                community_score = _clamp01(cached_coherence) or 0.0
            elif span_total <= 1 or cid is None:
                community_score = 0.0
            else:
                # Backward compatibility with older caches that miss coherence.
                community_score = _clamp01(community_freq.get(str(cid), 0) / float(denominator)) or 0.0

            centrality_score, centrality_bits = _centrality_score(cand, config)
            missing_penalty = 0.0
            if cand.get("degree_centrality") is None:
                missing_penalty += config.structural_missing_data_penalty
            if cand.get("betweenness_centrality") is None:
                missing_penalty += config.structural_missing_data_penalty * 0.5
            if cand.get("pagerank") is None:
                missing_penalty += config.structural_missing_data_penalty * 0.5

            isolated = _safe_float(node.get("degree")) == 0
            if isolated:
                missing_penalty += config.structural_isolated_node_penalty

            structural_score = (
                config.structural_community_weight * community_score
                + config.structural_centrality_weight * centrality_score
                - missing_penalty
            )
            semantic = _semantic_score(cand)
            final_score = config.structural_alpha * semantic + config.structural_beta * structural_score

            cand["community_coherence_score"] = community_score
            cand["centrality_score"] = centrality_score
            cand["structural_score"] = structural_score
            cand["final_score"] = final_score
            local_trace["candidate_computation"].append(
                {
                    "uri": cand.get("uri"),
                    "community_id": cid,
                    "degree_centrality": cand.get("degree_centrality"),
                    "betweenness_centrality": cand.get("betweenness_centrality"),
                    "pagerank": cand.get("pagerank"),
                    "community_coherence_score": community_score,
                    "centrality_score": centrality_score,
                    "missing_penalty": missing_penalty,
                    "centrality_warnings": centrality_bits,
                    "structural_score": structural_score,
                    "cross_encoder_score": cand.get("cross_encoder_score"),
                    "final_score": final_score,
                }
            )

        candidates.sort(key=lambda row: float(row.get("final_score", -1.0)), reverse=True)
        for idx, cand in enumerate(candidates, start=1):
            cand["rank_after_structural"] = idx
        span["candidates_after"] = [dict(c) for c in candidates]
        span["candidates_after_kg_validation"] = candidates
        span["top1_final"] = candidates[0] if candidates else None

        final_gap = (
            float(candidates[0]["final_score"]) - float(candidates[1]["final_score"])
            if len(candidates) > 1
            else None
        )
        span["final_gap"] = final_gap
        pairwise = {}
        for idx in range(len(candidates) - 1):
            g = float(candidates[idx]["final_score"]) - float(candidates[idx + 1]["final_score"])
            pairwise[f"gap_top{idx + 1}_top{idx + 2}"] = g
        local_trace["score_gaps"] = pairwise
        span["ambiguity_flag"] = (
            final_gap is None or final_gap <= config.ambiguity_margin_threshold
        ) and len(candidates) >= 2

    return spans
