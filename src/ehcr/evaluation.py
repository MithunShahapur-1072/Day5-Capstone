"""Offline KPI evaluation against the golden set (spec section 4 KPIs 1, 2, 3, 4-cache, 5)."""
from __future__ import annotations

import json
import time
from pathlib import Path

from .config import KPI_TARGETS, SETTINGS
from .ingestion.extractor import _canonical_direction
from .models import edge_id
from .telemetry import pct
from .workflow import run_query

GOLDEN = SETTINGS.data_dir / "eval" / "golden_set.json"


def _eid(h, r, t):
    h, t = _canonical_direction(h, r, t)
    return edge_id(h, r, t)


def evaluate(rt, tenant: str = "hospital_demo", golden: Path = GOLDEN) -> dict:
    cases = json.loads(Path(golden).read_text())
    rt.cache.clear()
    ix = rt.index(tenant)
    rows, lat_cold, lat_hit = [], [], []
    base = opt = 0
    for c in cases:
        r = run_query(rt, c["query"], tenant)
        sg_edges = {e["edge_id"] for e in _retrieved_edges(rt, c, tenant)}
        exp = [_eid(*e) for e in c.get("expected", [])]
        missing_in_graph = [e for e, i in zip(c.get("expected", []), exp) if i not in ix.edges]
        if exp:
            recall = sum(1 for i in exp if i in sg_edges) / len(exp)
            cited = " ".join(r["citations"])
            all_cited = all(i in cited for i in exp)
        else:  # chunk-level fact
            chunks = rt.index(tenant).supporting_chunks(c["query"], 3)
            recall = 1.0 if any(c["expected_text"] in ch["text"] for ch in chunks) else 0.0
            all_cited = c["expected_text"] in r["answer"]
        mentions = all(m.lower() in r["answer"].lower() for m in c["must_mention"])
        correct = all_cited and mentions
        base += r["tokens"]["baseline_prompt"]
        opt += r["tokens"]["optimized_prompt"]
        lat_cold.append(r["latency_ms"])
        rows.append({"id": c["id"], "hops": c["hops"], "query": c["query"], "recall": round(recall, 3), "correct": correct,
                     "all_expected_cited": all_cited, "mentions_ok": mentions, "groundedness": r["groundedness"],
                     "latency_ms": r["latency_ms"], "missing_in_graph": missing_in_graph, "status": r["status"]})
    for c in cases:  # second pass -> semantic cache hits
        r = run_query(rt, c["query"], tenant)
        if r["cache_hit"]:
            lat_hit.append(r["latency_ms"])
    mean = lambda xs: round(sum(xs) / len(xs), 4) if xs else None
    multi = [x for x in rows if x["hops"] >= 2]
    rep = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "tenant": tenant, "cases": len(rows),
        "context_recall_at_k": mean([x["recall"] for x in rows]),
        "single_hop_recall": mean([x["recall"] for x in rows if x["hops"] == 1]),
        "multi_hop_recall": mean([x["recall"] for x in multi]),
        "groundedness": mean([x["groundedness"] for x in rows if x["groundedness"] is not None]),
        "multi_hop_accuracy": mean([1.0 if x["correct"] else 0.0 for x in multi]),
        "multi_hop_accuracy_2hop": mean([1.0 if x["correct"] else 0.0 for x in rows if x["hops"] == 2]),
        "multi_hop_accuracy_3hop": mean([1.0 if x["correct"] else 0.0 for x in rows if x["hops"] == 3]),
        "single_hop_accuracy": mean([1.0 if x["correct"] else 0.0 for x in rows if x["hops"] == 1]),
        "token_reduction": round(1 - opt / base, 4) if base else None,
        "token_reduction_with_cache_pass": None,
        "p95_latency_ms_cold": round(pct(lat_cold, 95), 2), "p95_latency_ms_cache_hit": round(pct(lat_hit, 95), 2) if lat_hit else None,
        "cache_hits_second_pass": len(lat_hit), "targets": KPI_TARGETS, "rows": rows,
    }
    # second pass served from cache -> 0 optimized tokens against the same baseline
    rep["token_reduction_with_cache_pass"] = round(1 - opt / (2 * base), 4) if base else None
    rep["pass"] = {
        "context_recall_at_k": (rep["context_recall_at_k"] or 0) >= KPI_TARGETS["context_recall_at_k"],
        "groundedness": (rep["groundedness"] or 0) >= KPI_TARGETS["groundedness"],
        "multi_hop_accuracy": (rep["multi_hop_accuracy"] or 0) >= KPI_TARGETS["multi_hop_accuracy"],
        "token_reduction": (rep["token_reduction"] or 0) >= KPI_TARGETS["token_reduction"],
        "p95_cold": rep["p95_latency_ms_cold"] < KPI_TARGETS["p95_latency_ms"],
        "p95_cache_hit": (rep["p95_latency_ms_cache_hit"] or 1e9) < KPI_TARGETS["p95_latency_cache_hit_ms"],
    }
    return rep


def _retrieved_edges(rt, case, tenant):
    """Edges in the pruned subgraph used for the question (re-run through the same MCP/tool path)."""
    from .tools import multi_hop_subgraph_retriever

    seeds = rt.mcp["terminology"].call("find_entities", text=case["query"])
    ids = list(dict.fromkeys(s["entity_id"] for s in seeds))
    if not ids:
        ids = [s["entity_id"] for s in rt.index(tenant).hybrid_seeds(case["query"])]
    sg = multi_hop_subgraph_retriever.invoke({"seed_entities": ids, "max_hops": 2, "hospital_tenant_id": tenant, "query": case["query"]})
    return sg["edges"]


def to_markdown(rep: dict) -> str:
    L = ["# Offline KPI Benchmark", "", f"_Generated {rep['generated_at']} — tenant `{rep['tenant']}`, {rep['cases']} golden cases_", "",
         "| KPI | Result | Target | Pass |", "|---|---|---|---|",
         f"| Context Recall@K (K=15 edges/seed) | {rep['context_recall_at_k']} | ≥ 0.90 | {rep['pass']['context_recall_at_k']} |",
         f"| Groundedness / faithfulness | {rep['groundedness']} | ≥ 0.95 | {rep['pass']['groundedness']} |",
         f"| Multi-hop accuracy (2+3 hop) | {rep['multi_hop_accuracy']} (2-hop {rep['multi_hop_accuracy_2hop']}, 3-hop {rep['multi_hop_accuracy_3hop']}) | ≥ 0.88 | {rep['pass']['multi_hop_accuracy']} |",
         f"| Token reduction (pruning, cold) | {rep['token_reduction']} | ≥ 0.40 | {rep['pass']['token_reduction']} |",
         f"| Token reduction incl. cache pass | {rep['token_reduction_with_cache_pass']} | ≥ 0.40 | — |",
         f"| P95 latency cold (in-process, ms) | {rep['p95_latency_ms_cold']} | < 2500 | {rep['pass']['p95_cold']} |",
         f"| P95 latency cache hit (in-process, ms) | {rep['p95_latency_ms_cache_hit']} | < 400 | {rep['pass']['p95_cache_hit']} |", "",
         "Latency here is in-process (no network, no concurrency); see `tests/load/` for load-test numbers.", "",
         "## Per-case results", "", "| id | hops | recall | correct | groundedness | ms | missing-in-graph |", "|---|---|---|---|---|---|---|"]
    for r in rep["rows"]:
        L.append(f"| {r['id']} | {r['hops']} | {r['recall']} | {r['correct']} | {r['groundedness']} | {r['latency_ms']} | {r['missing_in_graph'] or ''} |")
    return "\n".join(L) + "\n"
