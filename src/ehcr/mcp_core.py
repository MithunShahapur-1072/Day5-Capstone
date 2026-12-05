"""Minimal Model Context Protocol (JSON-RPC 2.0) server + client.

Implements the MCP subset needed here (initialize, notifications/initialized, ping, tools/list, tools/call)
with newline-delimited JSON over stdio - wire-compatible with MCP clients - plus an in-process transport that
still goes through the same JSON-RPC dispatch (no shortcut around the protocol).
"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from typing import Callable

from . import chaos

PROTOCOL_VERSION = "2024-11-05"


class McpError(RuntimeError):
    pass


class McpServer:
    def __init__(self, name: str, version: str = "1.0.0"):
        self.name, self.version = name, version
        self.tools: dict[str, tuple[dict, Callable]] = {}

    def tool(self, name: str, description: str, properties: dict, required: list[str] | None = None):
        schema = {"name": name, "description": description,
                  "inputSchema": {"type": "object", "properties": properties, "required": required or []}}

        def deco(fn):
            self.tools[name] = (schema, fn)
            return fn

        return deco

    def handle(self, msg: dict) -> dict | None:
        mid, method, params = msg.get("id"), msg.get("method"), msg.get("params") or {}

        def ok(result):
            return {"jsonrpc": "2.0", "id": mid, "result": result}

        def err(code, text):
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": code, "message": text}}

        if method == "initialize":
            return ok({"protocolVersion": PROTOCOL_VERSION, "capabilities": {"tools": {}},
                       "serverInfo": {"name": self.name, "version": self.version}})
        if method and method.startswith("notifications/"):
            return None
        if method == "ping":
            return ok({})
        if method == "tools/list":
            return ok({"tools": [s for s, _ in self.tools.values()]})
        if method == "tools/call":
            name = params.get("name")
            if name not in self.tools:
                return err(-32602, f"unknown tool {name}")
            try:
                out = self.tools[name][1](**(params.get("arguments") or {}))
                return ok({"content": [{"type": "text", "text": json.dumps(out, default=str)}], "isError": False})
            except Exception as e:  # tool-level failure is reported in-band per MCP spec
                return ok({"content": [{"type": "text", "text": f"{type(e).__name__}: {e}"}], "isError": True})
        return err(-32601, f"method not found: {method}")

    def serve_stdio(self):
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            resp = self.handle(json.loads(line))
            if resp is not None:
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()


class InProcTransport:
    def __init__(self, server: McpServer):
        self.server = server

    def request(self, msg: dict) -> dict | None:
        return self.server.handle(json.loads(json.dumps(msg)))  # force serialisation round-trip

    def close(self):
        pass


class StdioTransport:
    def __init__(self, module: str):
        self.proc = subprocess.Popen([sys.executable, "-m", module], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     text=True, bufsize=1)
        self._lock = threading.Lock()

    def request(self, msg: dict) -> dict | None:
        with self._lock:
            self.proc.stdin.write(json.dumps(msg) + "\n")
            self.proc.stdin.flush()
            if msg.get("id") is None:
                return None
            return json.loads(self.proc.stdout.readline())

    def close(self):
        self.proc.terminate()


class McpClient:
    def __init__(self, name: str, transport):
        self.name, self.t = name, transport
        self._id = 0
        self._lock = threading.Lock()
        self.calls = self.errors = 0
        self.total_ms = 0.0
        self.last_error = ""
        self._init()

    def _rpc(self, method: str, params: dict | None = None, notify: bool = False):
        with self._lock:
            self._id += 1
            mid = self._id
        msg = {"jsonrpc": "2.0", "method": method, "params": params or {}}
        if not notify:
            msg["id"] = mid
        return self.t.request(msg)

    def _init(self):
        self._rpc("initialize", {"protocolVersion": PROTOCOL_VERSION, "capabilities": {},
                                 "clientInfo": {"name": "ehcr-langgraph-agent", "version": "1.0.0"}})
        self._rpc("notifications/initialized", notify=True)

    def list_tools(self) -> list[dict]:
        return self._rpc("tools/list")["result"]["tools"]

    def call(self, tool: str, **arguments):
        """Invoke a tool; returns the decoded JSON payload. Raises McpError / injected timeouts."""
        t0 = time.perf_counter()
        self.calls += 1
        try:
            chaos.maybe("mcp")
            resp = self._rpc("tools/call", {"name": tool, "arguments": arguments})
            if "error" in resp:
                raise McpError(resp["error"]["message"])
            res = resp["result"]
            text = res["content"][0]["text"]
            if res.get("isError"):
                raise McpError(f"{self.name}.{tool}: {text}")
            return json.loads(text)
        except Exception as e:
            self.errors += 1
            self.last_error = f"{type(e).__name__}: {e}"
            raise
        finally:
            self.total_ms += (time.perf_counter() - t0) * 1000

    def stats(self) -> dict:
        return {"server": self.name, "calls": self.calls, "errors": self.errors,
                "avg_ms": round(self.total_ms / self.calls, 3) if self.calls else 0.0, "last_error": self.last_error}
