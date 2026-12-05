"""Fault-injection switches for SRE/RCA drills (only reachable when EHCR_ENABLE_CHAOS=1)."""
from __future__ import annotations

import random
import threading
import time

from .config import SETTINGS


class RateLimitError(RuntimeError):
    """HTTP 429 from the LLM provider (real or injected)."""


class CosmosThrottleError(RuntimeError):
    """HTTP 429 / RU/s exhaustion from Cosmos DB (real or injected)."""


class McpTimeoutError(TimeoutError):
    pass


_lock = threading.Lock()
_state = {"llm_429": 0.0, "cosmos_throttle": 0.0, "mcp_latency_ms": 0, "mcp_timeout": 0.0, "until": 0.0}


def configure(**kw) -> dict:
    if not SETTINGS.enable_chaos:
        raise PermissionError("chaos disabled (set EHCR_ENABLE_CHAOS=1)")
    with _lock:
        for k, v in kw.items():
            if k in _state and k != "until":
                _state[k] = v
        dur = kw.get("duration_s")
        _state["until"] = time.time() + float(dur) if dur else 0.0
    return state()


def reset():
    with _lock:
        _state.update({"llm_429": 0.0, "cosmos_throttle": 0.0, "mcp_latency_ms": 0, "mcp_timeout": 0.0, "until": 0.0})


def state() -> dict:
    with _lock:
        if _state["until"] and time.time() > _state["until"]:
            _state.update({"llm_429": 0.0, "cosmos_throttle": 0.0, "mcp_latency_ms": 0, "mcp_timeout": 0.0, "until": 0.0})
        return dict(_state)


def maybe(kind: str):
    s = state()
    if kind == "llm" and random.random() < s["llm_429"]:
        raise RateLimitError("429 Too Many Requests (injected)")
    if kind == "cosmos" and random.random() < s["cosmos_throttle"]:
        raise CosmosThrottleError("429 RequestRateTooLarge - RU/s exhausted (injected)")
    if kind == "mcp":
        if s["mcp_latency_ms"]:
            time.sleep(s["mcp_latency_ms"] / 1000)
        if random.random() < s["mcp_timeout"]:
            raise McpTimeoutError("MCP tool call timed out (injected)")
