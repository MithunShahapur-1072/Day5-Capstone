"""SRE Agent: continuous health check + circuit breaker.

Signals : rolling P95 latency, in-flight concurrency, HTTP 429 from the LLM provider, Cosmos DB RU/s throttling,
          error rate.
Actions : (1) throttle max_hops -> 1 (load spike), (2) route to the fallback model (LLM 429s),
          (3) open the circuit breaker -> degraded mode (cached / 1-hop extractive answers, no LLM),
          half-open probe after the cool-down, (4) raise alerts that trigger the RCA agent.
"""
from __future__ import annotations

import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field

from ..config import SETTINGS
from ..telemetry import pct


@dataclass
class SREDecision:
    breaker: str = "closed"  # closed | open | half_open
    max_hops: int | None = None  # None = no override
    route: str = "primary"  # primary | fallback
    degraded: bool = False
    reasons: list = field(default_factory=list)
    inflight: int = 0

    def to_dict(self):
        return self.__dict__.copy()


class SREAgent:
    def __init__(self, on_alert=None, window_s: float = 60.0):
        self.on_alert = on_alert
        self.window_s = window_s
        self._lock = threading.RLock()
        self.samples: deque = deque(maxlen=5000)  # (ts, ms, ok)
        self.events: deque = deque(maxlen=5000)  # (ts, kind)
        self.inflight = 0
        self.breaker = "closed"
        self.opened_at = 0.0
        self._probe_out = False
        self.alerts: deque = deque(maxlen=200)
        self._last_alert: dict[str, float] = {}
        self._stop = threading.Event()
        self._n = 0
        self.transitions: list = []
        self._p95_memo: dict = {}

    # ------------------------------------------------------------ lifecycle
    def start_monitor(self, interval_s: float = 2.0):
        def loop():
            while not self._stop.wait(interval_s):
                try:
                    self.evaluate()
                except Exception:
                    pass

        threading.Thread(target=loop, name="sre-monitor", daemon=True).start()

    def stop(self):
        self._stop.set()

    # --------------------------------------------------------------- inputs
    def record_event(self, kind: str):
        with self._lock:
            self.events.append((time.time(), kind))

    def _recent_events(self, kind: str, window: float | None = None) -> int:
        cut = time.time() - (window or self.window_s)
        with self._lock:
            return sum(1 for ts, k in self.events if k == kind and ts >= cut)

    def p95(self, window: float | None = None, min_samples: int = 20) -> float | None:
        key = (window, min_samples)
        now = time.time()
        memo = self._p95_memo.get(key)
        if memo and now - memo[0] < 0.25:  # sorting thousands of samples per request is wasteful; 250 ms staleness is fine
            return memo[1]
        val = self._p95(window, min_samples)
        self._p95_memo[key] = (now, val)
        return val

    def _p95(self, window, min_samples):
        cut = time.time() - (window or self.window_s)
        with self._lock:
            xs = [ms for ts, ms, _ in self.samples if ts >= cut]
        return pct(xs, 95) if len(xs) >= min_samples else None

    def error_rate(self, window: float = 30.0, min_samples: int = 10) -> float | None:
        cut = time.time() - window
        with self._lock:
            xs = [ok for ts, _, ok in self.samples if ts >= cut]
        return (1 - sum(xs) / len(xs)) if len(xs) >= min_samples else None

    # ------------------------------------------------------------- decision
    def admit(self) -> SREDecision:
        with self._lock:
            self.inflight += 1
            d = SREDecision(inflight=self.inflight)
            now = time.time()
            if self.breaker == "open" and now - self.opened_at >= SETTINGS.breaker_cooldown_s:
                self._transition("half_open", "cool-down elapsed; probing")
            if self.breaker == "open":
                d.breaker, d.degraded, d.max_hops, d.route = "open", True, 1, "fallback"
                d.reasons.append("circuit open: degraded mode")
            elif self.breaker == "half_open":
                d.breaker = "half_open"
                if not self._probe_out:
                    self._probe_out = True  # this request is the probe, served normally
                    d.reasons.append("half-open probe")
                else:
                    d.degraded, d.max_hops, d.route = True, 1, "fallback"
                    d.reasons.append("half-open: awaiting probe")
            p95 = self.p95()
            if p95 is not None and p95 > 0.7 * SETTINGS.p95_target_ms:
                d.max_hops = 1
                d.reasons.append(f"p95 {p95:.0f}ms > 70% of target")
            if self.inflight >= SETTINGS.inflight_soft:
                d.max_hops = 1
                d.reasons.append(f"inflight {self.inflight} >= {SETTINGS.inflight_soft}")
            if self._recent_events("cosmos_throttle") >= 3:
                d.max_hops = 1
                d.reasons.append("cosmos RU/s throttling")
            if self._recent_events("llm_429") >= 3 and d.route == "primary":
                d.route = "fallback"
                d.reasons.append("LLM 429 rate limit -> fallback model")
            return d

    def release(self, latency_ms: float, ok: bool, probe: bool = False):
        with self._lock:
            self.inflight = max(0, self.inflight - 1)
            self.samples.append((time.time(), latency_ms, ok))
            if self.breaker == "half_open" and probe:
                self._probe_out = False
                if ok:
                    self._transition("closed", "probe succeeded")
                else:
                    self.opened_at = time.time()
                    self._transition("open", "probe failed")
            self._n += 1
            run = self._n % 10 == 0
        if run:
            self.evaluate()

    # ------------------------------------------------------------- evaluate
    def _transition(self, new: str, why: str):
        self.transitions.append({"ts": time.time(), "from": self.breaker, "to": new, "why": why})
        self.breaker = new

    def _alert(self, code: str, severity: str, message: str, details: dict):
        now = time.time()
        if now - self._last_alert.get(code, 0) < 30:
            return
        self._last_alert[code] = now
        a = {"id": f"INC-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}", "code": code, "severity": severity,
             "message": message, "ts": now, "details": details}
        self.alerts.append(a)
        if self.on_alert:
            threading.Thread(target=self.on_alert, args=(a,), daemon=True).start()

    def evaluate(self) -> list[dict]:
        out = []
        p95 = self.p95()
        er = self.error_rate()
        with self._lock:
            inflight = self.inflight
        if p95 is not None and p95 > SETTINGS.p95_target_ms:
            self._alert("P95_LATENCY_BREACH", "high", f"P95 {p95:.0f}ms exceeds {SETTINGS.p95_target_ms:.0f}ms target", {"p95_ms": p95, "inflight": inflight})
        n429 = self._recent_events("llm_429")
        if n429 >= 3:
            self._alert("LLM_RATE_LIMIT", "high", f"{n429} LLM HTTP 429 responses in {self.window_s:.0f}s", {"count": n429})
        nc = self._recent_events("cosmos_throttle")
        if nc >= 3:
            self._alert("COSMOS_RU_THROTTLE", "high", f"{nc} Cosmos DB throttling (429/RU) events in {self.window_s:.0f}s", {"count": nc})
        nm = self._recent_events("mcp_timeout")
        if nm >= 3:
            self._alert("MCP_TOOL_TIMEOUT", "medium", f"{nm} MCP tool timeouts/errors in {self.window_s:.0f}s", {"count": nm})
        with self._lock:
            should_open = self.breaker == "closed" and (
                (er is not None and er >= 0.20) or inflight >= SETTINGS.inflight_hard
                or (p95 is not None and p95 > 2 * SETTINGS.p95_target_ms))
            if should_open:
                self.opened_at = time.time()
                self._transition("open", f"error_rate={er} p95={p95} inflight={inflight}")
        if should_open:
            self._alert("CIRCUIT_BREAKER_OPEN", "critical", "Circuit breaker opened; serving degraded 1-hop cached/extractive answers",
                        {"error_rate": er, "p95_ms": p95, "inflight": inflight})
        return list(self.alerts)[-5:]

    def state(self) -> dict:
        return {"breaker": self.breaker, "inflight": self.inflight, "p95_ms_60s": self.p95(min_samples=1),
                "error_rate_30s": self.error_rate(min_samples=1),
                "events_60s": {k: self._recent_events(k) for k in ("llm_429", "cosmos_throttle", "mcp_timeout")},
                "thresholds": {"p95_target_ms": SETTINGS.p95_target_ms, "inflight_soft": SETTINGS.inflight_soft,
                               "inflight_hard": SETTINGS.inflight_hard, "cooldown_s": SETTINGS.breaker_cooldown_s},
                "recent_alerts": list(self.alerts)[-10:], "transitions": self.transitions[-10:]}
