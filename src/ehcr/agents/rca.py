"""RCA Agent: event-driven diagnostic subgraph triggered by SRE alerts.

Pulls evidence through the *mcp-telemetry-store* MCP server, correlates failed / slow requests with stage
latency, MCP tool errors, cache behaviour and faithfulness, ranks root-cause hypotheses and writes a markdown
RCA report with remediation steps.
"""
from __future__ import annotations

import time
from collections import Counter
from pathlib import Path

from .. import chaos
from ..config import SETTINGS
from ..mcp_core import McpClient
from ..telemetry import aggregate

STAGES = ["guard_ms", "cache_ms", "graph_traversal_ms", "mcp_ms", "llm_synthesis_ms", "verify_ms"]


def _avg(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0


class RCAAgent:
    def __init__(self, telemetry_mcp: McpClient, telemetry_store, reports_dir: Path | None = None):
        self.mcp = telemetry_mcp
        self.store = telemetry_store
        self.dir = Path(reports_dir or SETTINGS.reports_dir / "rca")
        self.dir.mkdir(parents=True, exist_ok=True)
        self.reports: list[dict] = []

    # ---------------------------------------------------------------- analysis
    def analyze(self, alert: dict) -> dict:
        now = time.time()
        recent = self.mcp.call("recent_traces", limit=2000, window_s=180)
        baseline = self.mcp.call("recent_traces", limit=5000, window_s=3600)
        m_all = self.mcp.call("query_metrics", window_s=3600)
        # incident onset = first anomalous trace inside the 3-minute look-back; everything before it is the baseline
        anomalous = [t for t in recent if t.get("status") in ("error", "degraded") or t.get("sre_events")]
        onset = min((t["ts"] for t in anomalous), default=alert["ts"]) - 0.25
        pre = [t for t in baseline if t.get("ts", 0) < onset]
        post = [t for t in baseline if t.get("ts", 0) >= onset]
        m_now, m_base = aggregate(post, 180), aggregate(pre, 3600) if pre else m_all
        recent = post or recent
        baseline = pre or baseline
        target = SETTINGS.p95_target_ms

        bad = [t for t in recent if t.get("status") == "error" or t.get("total_ms", 0) > target * 0.5 or t.get("status") == "degraded"]
        bad = bad or sorted(recent, key=lambda t: -t.get("total_ms", 0))[:20]
        calm = [t for t in baseline if t not in bad and t.get("status") == "ok"]
        stage_now = {s: _avg(t.get("timings", {}).get(s, 0) for t in bad) for s in STAGES}
        stage_base = {s: _avg(t.get("timings", {}).get(s, 0) for t in calm) for s in STAGES}
        stage_ratio = {s: (stage_now[s] / stage_base[s] if stage_base[s] > 0.01 else (stage_now[s] > 0.5 and 99.0 or 1.0)) for s in STAGES}
        dominant = max(STAGES, key=lambda s: stage_now[s] - stage_base[s])

        errors = Counter((t.get("error") or "").split(":")[0] for t in recent if t.get("error"))
        ev = Counter(e for t in recent for e in t.get("sre_events", []))
        mcp_err = Counter(e.split(":")[0] for t in recent for e in t.get("mcp_errors", []))
        hops3 = sum(1 for t in bad if t.get("max_hops", 2) >= 3)
        edges_pre = _avg((t.get("edges_before_prune") or 0) for t in bad)
        inflight = max([(t.get("inflight_at_admit") or 0) for t in recent] or [0])
        degraded = sum(1 for t in recent if t.get("status") == "degraded")
        faith_now, faith_base = m_now.get("rolling_faithfulness"), m_base.get("rolling_faithfulness")
        chaos_state = chaos.state()

        hyps = []

        def add(code, title, conf, evidence, fix):
            hyps.append({"code": code, "title": title, "confidence": round(min(conf, 0.99), 2), "evidence": evidence, "remediation": fix})

        if ev.get("llm_429", 0) or alert["code"] == "LLM_RATE_LIMIT":
            add("LLM_429", "LLM provider rate limiting (HTTP 429)", 0.55 + min(ev.get("llm_429", 0), 30) / 80,
                [f"{ev.get('llm_429', 0)} requests hit HTTP 429 in the last 3 min", f"llm_synthesis_ms avg {stage_now['llm_synthesis_ms']:.1f}ms vs baseline {stage_base['llm_synthesis_ms']:.1f}ms",
                 "SRE agent routed affected traffic to the fallback model"],
                ["Keep fallback routing active; request a higher TPM/RPM quota for the primary deployment",
                 "Raise semantic-cache hit ratio (lower HP.cache_threshold only after offline recall review)",
                 "Enable request queue + jittered exponential back-off at the API gateway",
                 "Cut prompt tokens further via lower top_k_edges to reduce tokens-per-minute pressure"])
        if ev.get("cosmos_throttle", 0) or alert["code"] == "COSMOS_RU_THROTTLE":
            add("COSMOS_RU", "Azure Cosmos DB RU/s throttling on graph reads", 0.55 + min(ev.get("cosmos_throttle", 0), 30) / 80,
                [f"{ev.get('cosmos_throttle', 0)} Cosmos 429/RU events", f"graph_traversal_ms avg {stage_now['graph_traversal_ms']:.1f}ms vs baseline {stage_base['graph_traversal_ms']:.1f}ms",
                 *([f"mean un-pruned edges per slow request: {edges_pre:.0f}"] if edges_pre else []), "SRE agent throttled max_hops to 1"],
                ["Increase autoscale max RU/s on the graph containers or enable serverless burst capacity",
                 "Verify partition heat: all reads are keyed by /hospital_tenant_id - a hot tenant needs a hierarchical partition key",
                 "Turn on Redis 2-hop subgraph caching for the hot seed entities",
                 "Keep max_hops=1 until RU consumption recovers"])
        if ev.get("mcp_timeout", 0) or alert["code"] == "MCP_TOOL_TIMEOUT" or stage_ratio["mcp_ms"] > 3:
            add("MCP_TIMEOUT", "MCP tool latency / timeouts", 0.45 + min(ev.get("mcp_timeout", 0), 40) / 100 + (0.15 if dominant == "mcp_ms" else 0),
                [f"MCP errors: {dict(mcp_err) or 'none'}", f"mcp_ms avg {stage_now['mcp_ms']:.1f}ms vs baseline {stage_base['mcp_ms']:.1f}ms ({stage_ratio['mcp_ms']:.1f}x)"],
                ["Inspect the failing MCP server health and restart its container / process",
                 "Set per-tool timeouts with retry budget; fall back to in-process terminology cache",
                 "Move stdio MCP servers to a sidecar with connection pooling"])
        if dominant == "graph_traversal_ms" and (hops3 or edges_pre > 40):
            add("TRAVERSAL", "Graph traversal explosion (wide hop radius / dense hubs)", 0.5 + (0.2 if hops3 else 0),
                [f"{hops3} slow requests used max_hops=3", f"avg un-pruned edges {edges_pre:.0f}", f"graph_traversal_ms is the dominant regressing stage"],
                ["Cap max_hops at 2 in production; lower top_k_edges", "Pre-compute 2-hop neighbourhoods for hub entities and cache them"])
        base_cache, now_cache = m_base.get("cache_hit_ratio", 0), m_now.get("cache_hit_ratio", 0)
        if base_cache - now_cache > 0.15:
            add("CACHE_COLD", "Semantic cache hit-ratio regression", 0.5, [f"cache hit ratio {now_cache:.2f} now vs {base_cache:.2f} baseline"],
                ["Check Redis availability/eviction (maxmemory-policy)", "Warm the cache with the top clinical queries after deploys"])
        if faith_now is not None and faith_now < 0.95:
            add("FAITHFULNESS", "Groundedness below 0.95 target (retrieval gap)", 0.6 + (0.95 - faith_now),
                [f"rolling faithfulness {faith_now:.3f} (baseline {faith_base if faith_base is not None else 'n/a'})"],
                ["Raise top_k_edges / max_hops for affected query classes", "Re-run ingestion and extraction; audit recent corpus changes", "Add failing queries to the golden set"])
        if inflight >= SETTINGS.inflight_soft or alert["code"] in ("P95_LATENCY_BREACH", "CIRCUIT_BREAKER_OPEN"):
            uniform = all(stage_ratio[s] < 3 for s in STAGES)
            add("SATURATION", "Compute / concurrency saturation", 0.35 + (0.25 if inflight >= SETTINGS.inflight_soft else 0) + (0.15 if uniform else 0),
                [f"peak in-flight requests {inflight} (soft limit {SETTINGS.inflight_soft})", f"{degraded} requests served in degraded mode", f"stage inflation ratios: " + ", ".join(f"{s}={r:.1f}x" for s, r in stage_ratio.items())],
                ["Scale out Azure Container Apps (HTTP concurrency rule, min replicas >= 2)", "Increase worker processes / CPU per replica",
                 "Keep the circuit breaker in place to protect P95 while scaling"])
        if not hyps:
            add("UNDETERMINED", "No dominant cause identified", 0.2, [f"dominant regressing stage: {dominant}"], ["Collect more traces; enable debug sampling"])
        hyps.sort(key=lambda h: -h["confidence"])

        rid = alert["id"]
        md = self._markdown(alert, rid, now, m_now, m_base, stage_now, stage_base, stage_ratio, hyps, errors, ev, mcp_err, recent, chaos_state)
        path = self.dir / f"{rid}.md"
        path.write_text(md)
        rec = {"id": rid, "alert": alert, "report_path": str(path), "probable_cause": hyps[0]["title"], "confidence": hyps[0]["confidence"],
               "hypotheses": [h["code"] for h in hyps], "ts": now}
        self.reports.append(rec)
        self.store.add_incident({**{k: alert[k] for k in ("id", "code", "severity", "message", "ts")}, "rca_report": str(path),
                                 "probable_cause": hyps[0]["title"], "tenant": "platform"})
        return {**rec, "markdown": md}

    # ---------------------------------------------------------------- markdown
    def _markdown(self, alert, rid, now, m_now, m_base, s_now, s_base, ratio, hyps, errors, ev, mcp_err, recent, chaos_state) -> str:
        ts = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime(alert["ts"]))
        L = [f"# Root Cause Analysis — {rid}", "",
             f"- **Trigger:** `{alert['code']}` ({alert['severity']}) — {alert['message']}",
             f"- **Detected:** {ts}", f"- **Generated by:** RCA Agent (automated, deterministic correlation rules)",
             f"- **Telemetry window:** from incident onset ({m_now['requests']} requests) vs. pre-incident baseline ({m_base['requests']} requests, up to 1 h)", ""]
        if any(v for k, v in chaos_state.items() if k != "until"):
            L += [f"> ⚠️ Fault-injection is currently active ({chaos_state}). This incident is a controlled chaos drill.", ""]
        L += ["## 1. Summary", "",
              f"Most probable root cause: **{hyps[0]['title']}** (confidence {hyps[0]['confidence']:.2f}).",
              f"During the window the platform served {m_now['requests']} requests; error rate {m_now['error_rate']:.2%}, "
              f"P95 latency {m_now['latency_ms']['p95']:.0f} ms (baseline {m_base['latency_ms']['p95']:.0f} ms), "
              f"{m_now['degraded']} degraded responses.", "", "## 2. Impact", "",
              "| Metric | Since incident onset | Pre-incident baseline |", "|---|---|---|",
              f"| Requests | {m_now['requests']} | {m_base['requests']} |",
              f"| Error rate | {m_now['error_rate']:.2%} | {m_base['error_rate']:.2%} |",
              f"| P50 / P95 / P99 ms | {m_now['latency_ms']['p50']:.0f} / {m_now['latency_ms']['p95']:.0f} / {m_now['latency_ms']['p99']:.0f} | "
              f"{m_base['latency_ms']['p50']:.0f} / {m_base['latency_ms']['p95']:.0f} / {m_base['latency_ms']['p99']:.0f} |",
              f"| Cache hit ratio | {m_now['cache_hit_ratio']:.2f} | {m_base['cache_hit_ratio']:.2f} |",
              f"| Token reduction % | {m_now['tokens']['reduction_pct']} | {m_base['tokens']['reduction_pct']} |",
              f"| Rolling faithfulness | {m_now['rolling_faithfulness']} | {m_base['rolling_faithfulness']} |", "",
              "## 3. Stage-level latency correlation (slow/failed requests vs healthy baseline)", "",
              "| Stage | Slow/failed avg ms | Baseline avg ms | Ratio |", "|---|---|---|---|"]
        for s in STAGES:
            L.append(f"| {s} | {s_now[s]:.2f} | {s_base[s]:.2f} | {ratio[s]:.1f}x |")
        L += ["", "## 4. Failure signals", "",
              f"- Error classes: `{dict(errors) or 'none'}`", f"- SRE events seen in traces: `{dict(ev) or 'none'}`",
              f"- MCP tool errors: `{dict(mcp_err) or 'none'}`", ""]
        L += ["## 5. Ranked hypotheses", ""]
        for i, h in enumerate(hyps, 1):
            L += [f"### {i}. {h['title']} — confidence {h['confidence']:.2f}", "", "**Evidence**", ""] + [f"- {e}" for e in h["evidence"]] + [""]
        L += ["## 6. Remediation", "", "**Immediate (automated by SRE agent)**", "",
              "- max_hops throttled to 1 and/or fallback model routing and/or circuit breaker (see `/sre/state`)", "",
              "**Short-term**", ""] + [f"- {r}" for r in hyps[0]["remediation"]]
        for h in hyps[1:3]:
            L += ["", f"**Also consider — {h['title']}**", ""] + [f"- {r}" for r in h["remediation"]]
        sample = [t.get("request_id") for t in recent if t.get("status") != "ok"][:8]
        L += ["", "## 7. Sample affected trace IDs", "", ", ".join(f"`{s}`" for s in sample) or "_none_", "",
              "## 8. Follow-ups", "", "- [ ] Confirm recovery: P95 < 2,500 ms and error rate < 1 % for 15 min",
              "- [ ] Add a regression scenario to `tests/load/` if the trigger was load-related",
              "- [ ] Review alert thresholds in `EHCR_P95_TARGET_MS`, `EHCR_INFLIGHT_SOFT`, `EHCR_INFLIGHT_HARD`", ""]
        return "\n".join(L)
