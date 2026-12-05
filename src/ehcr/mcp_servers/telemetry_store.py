"""mcp-telemetry-store: incident & metric querying (consumed by the RCA agent)."""
from __future__ import annotations

from ..mcp_core import McpServer

NAME = "mcp-telemetry-store"


def build_server(runtime=None) -> McpServer:
    if runtime is None:
        from ..runtime import get_runtime

        runtime = get_runtime()
    tel = runtime.telemetry
    s = McpServer(NAME)

    @s.tool("query_metrics", "Aggregate latency/token/cache/faithfulness metrics over a trailing window.",
            {"window_s": {"type": "number"}})
    def query_metrics(window_s: float = 300):
        return tel.metrics(window_s)

    @s.tool("recent_traces", "Most recent structured request traces (optionally only errors/degraded).",
            {"limit": {"type": "integer"}, "window_s": {"type": "number"}, "status": {"type": "string"}})
    def recent_traces(limit: int = 100, window_s: float = 300, status: str = ""):
        return tel.recent(limit, window_s, status or None)

    @s.tool("query_incidents", "Recent SRE incidents / alerts.", {"limit": {"type": "integer"}})
    def query_incidents(limit: int = 20):
        return tel.incidents(limit)

    return s


if __name__ == "__main__":
    build_server().serve_stdio()
