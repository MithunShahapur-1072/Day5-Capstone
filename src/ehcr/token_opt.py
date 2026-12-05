"""Token Optimization Engine.

Mechanism 1 - Subgraph pruning & top-K edge filtering (+ duplicate-triple merge) before LLM context injection.
Mechanism 2 - Semantic & subgraph caching (Redis): a hit bypasses the LLM prompt entirely.
Mechanism 3 - Codebase graph indexing (scripts/build_code_map.py, graphify): structural map during development.

The *baseline* is what a naive Graph RAG would inject: every raw (duplicated) triple reached by the traversal
serialised as verbose JSON plus the full text of every touched source chunk.  The *optimised* prompt is
the pruned, de-duplicated, compact-line context.  Both are measured with the same tokenizer.
"""
from __future__ import annotations

import json

from .ontology import get_ontology
from .tokenization import count_tokens


def baseline_context(index, sg: dict) -> str:
    parts = []
    # raw triples reached by the traversal, un-pruned and un-merged
    reached = _reached_edge_ids(index, sg)
    for t in index.raw_triples:
        if t.edge_id in reached:
            parts.append(json.dumps(t.to_dict(), indent=1))
    for cid in sorted(sg.get("visited_chunks", [])):
        parts.append(index.chunks[cid].text)
    return "\n".join(parts)


def _reached_edge_ids(index, sg: dict) -> set[str]:
    """Edge ids visited by the traversal before pruning (recomputed cheaply from the seed neighbourhood)."""
    hops = sg["max_hops"]
    reached: set[str] = set()
    for s in sg["seeds"]:
        seen, frontier = {s}, [s]
        for _ in range(hops):
            nxt = []
            for n in frontier:
                for e, other in index.neighbors(n):
                    reached.add(e.edge_id)
                    if other not in seen:
                        seen.add(other)
                        nxt.append(other)
            frontier = nxt
    return reached


def compact_line(e: dict, ont=None) -> str:
    ont = ont or get_ontology()
    doc = e["provenance"][0]["doc_id"] if e.get("provenance") else "?"
    return f"[{e['edge_id']}|{doc}] {ont.name(e['head'])} -{e['relation']}-> {ont.name(e['tail'])}"


def optimized_context(sg_edges: list[dict]) -> str:
    return "\n".join(compact_line(e) for e in sg_edges)


def measure(index, sg: dict, used_edges: list[dict], fixed_prompt: str) -> dict:
    """Exact token accounting for one request (no cache)."""
    base = count_tokens(fixed_prompt) + count_tokens(baseline_context(index, sg))
    opt = count_tokens(fixed_prompt) + count_tokens(optimized_context(used_edges))
    return {"baseline_prompt": base, "optimized_prompt": opt,
            "reduction_pct": round(100 * (1 - opt / base), 2) if base else 0.0}
