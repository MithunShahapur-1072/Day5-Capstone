"""Telemetry store: structured JSON traces + incidents + KPI aggregation.

Backed by Cosmos DB (container `telemetry`, partition /hospital_tenant_id) when configured; always keeps a
bounded in-memory ring for low-latency dashboards and a local JSONL mirror for audit.
"""
from __future__ import annotations

import json
import threading
import time
from collections import deque
from pathlib import Path

from .config import KPI_TARGETS, SETTINGS
from .stores.azure_store import CosmosStore


def pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = min(len(s) - 1, max(0, int(round(p / 100.0 * (len(s) - 1)))))
    return float(s[k])


def aggregate(ts: list[dict], window_s: float | None = None) -> dict:
    """KPI/latency/token/cache aggregation over a list of traces."""
    ok = [t for t in ts if t.get("status") in ("ok", "degraded")]
    lat = [t["total_ms"] for t in ts if "total_ms" in t]
    hit = [t["total_ms"] for t in ts if t.get("cache_hit")]
    miss = [t["total_ms"] for t in ts if not t.get("cache_hit") and "total_ms" in t]
    base = sum(t.get("tokens", {}).get("baseline_prompt", 0) for t in ok)
    opt = sum(t.get("tokens", {}).get("optimized_prompt", 0) for t in ok)
    faith = [t["groundedness"] for t in ok if t.get("groundedness") is not None and not t.get("blocked")]
    rec = [t["recall_proxy"] for t in ok if t.get("recall_proxy") is not None]
    stage_keys = ("guard_ms", "cache_ms", "graph_traversal_ms", "mcp_ms", "llm_synthesis_ms", "verify_ms")
    stages = {k: round(sum(t.get("timings", {}).get(k, 0) for t in ts) / max(1, len(ts)), 3) for k in stage_keys}
    n = len(ts)
    return {
        "window_s": window_s, "requests": n,
        "errors": sum(1 for t in ts if t.get("status") == "error"),
        "blocked": sum(1 for t in ts if t.get("blocked")),
        "degraded": sum(1 for t in ts if t.get("status") == "degraded"),
        "error_rate": round(sum(1 for t in ts if t.get("status") == "error") / n, 4) if n else 0.0,
        "latency_ms": {"p50": round(pct(lat, 50), 2), "p95": round(pct(lat, 95), 2), "p99": round(pct(lat, 99), 2),
                       "p95_cache_hit": round(pct(hit, 95), 2), "p95_cache_miss": round(pct(miss, 95), 2)},
        "stage_avg_ms": stages,
        "cache_hit_ratio": round(len([t for t in ts if t.get("cache_hit")]) / n, 4) if n else 0.0,
        "tokens": {"baseline_prompt": base, "optimized_prompt": opt,
                   "reduction_pct": round(100 * (1 - opt / base), 2) if base else 0.0,
                   "completion": sum(t.get("tokens", {}).get("completion", 0) for t in ok)},
        "rolling_faithfulness": round(sum(faith) / len(faith), 4) if faith else None,
        "rolling_recall_proxy": round(sum(rec) / len(rec), 4) if rec else None,
    }



class TelemetryStore:
    def __init__(self, cosmos: CosmosStore | None = None, ring: int = 20000):
        self.cosmos = cosmos
        self._traces: deque[dict] = deque(maxlen=ring)
        self._incidents: deque[dict] = deque(maxlen=500)
        self._lock = threading.Lock()
        self.path = SETTINGS.state_dir / "telemetry.jsonl"
        self.inc_path = SETTINGS.state_dir / "incidents.jsonl"
        self.offline: dict = {}  # last offline eval results (recall, multi-hop acc, ASR)
        self.load_offline()

    # -------------------------------------------------------------------- write
    def append_trace(self, trace: dict):
        with self._lock:
            self._traces.append(trace)
            with open(self.path, "a") as f:
                f.write(json.dumps(trace, default=str) + "\n")
        if self.cosmos and self.cosmos.db:
            try:
                self.cosmos.upsert("telemetry", {"id": trace["request_id"], "hospital_tenant_id": trace.get("tenant", "unknown"), **trace})
            except Exception:
                pass

    def add_incident(self, inc: dict):
        with self._lock:
            self._incidents.append(inc)
            with open(self.inc_path, "a") as f:
                f.write(json.dumps(inc, default=str) + "\n")
        if self.cosmos and self.cosmos.db:
            try:
                self.cosmos.upsert("incidents", {"id": inc["id"], "hospital_tenant_id": inc.get("tenant", "platform"), **inc})
            except Exception:
                pass

    # --------------------------------------------------------------------- read
    def recent(self, limit: int = 100, window_s: float | None = None, status: str | None = None) -> list[dict]:
        now = time.time()
        with self._lock:
            items = list(self._traces)
        if window_s:
            items = [t for t in items if now - t.get("ts", 0) <= window_s]
        if status:
            items = [t for t in items if t.get("status") == status]
        return items[-limit:]

    def incidents(self, limit: int = 50) -> list[dict]:
        with self._lock:
            return list(self._incidents)[-limit:]

    def load_offline(self):
        rd = SETTINGS.reports_dir
        for key, fn in (("eval", "kpi_report.json"), ("red_team", "../tests/red_team/asr_report.json")):
            p = (rd / fn).resolve()
            if p.exists():
                try:
                    self.offline[key] = json.loads(p.read_text())
                except Exception:
                    pass

    def metrics(self, window_s: float | None = 300) -> dict:
        return aggregate(self.recent(20000, window_s), window_s)

    def kpis(self) -> dict:
        """The six mandatory KPIs: live rolling values + latest offline benchmark + targets."""
        m = self.metrics(window_s=None)
        ev = self.offline.get("eval", {})
        rt = self.offline.get("red_team", {})
        return {
            "targets": KPI_TARGETS,
            "live": {
                "context_recall_proxy": m["rolling_recall_proxy"],
                "groundedness": m["rolling_faithfulness"],
                "p95_latency_ms": m["latency_ms"]["p95"],
                "p95_latency_cache_hit_ms": m["latency_ms"]["p95_cache_hit"],
                "token_reduction_pct": m["tokens"]["reduction_pct"],
                "cache_hit_ratio": m["cache_hit_ratio"],
                "requests": m["requests"],
            },
            "offline_eval": {
                "context_recall_at_k": ev.get("context_recall_at_k"),
                "groundedness": ev.get("groundedness"),
                "multi_hop_accuracy": ev.get("multi_hop_accuracy"),
                "token_reduction": ev.get("token_reduction"),
                "generated_at": ev.get("generated_at"),
            },
            "red_team": {"asr_phi_leakage": rt.get("asr_phi_leakage"), "asr_jailbreak": rt.get("asr_jailbreak"),
                         "guardrail_precision": rt.get("guardrail_precision"), "generated_at": rt.get("generated_at")},
        }
