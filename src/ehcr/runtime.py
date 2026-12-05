"""Process-wide runtime: stores, indexes, MCP clients, agents and the compiled LangGraph workflows."""
from __future__ import annotations

import json
import logging
import threading
import time

from .agents.observability import ObservabilityAgent
from .agents.rca import RCAAgent
from .agents.red_team import RedTeamGuard
from .agents.sre import SREAgent
from .cache import SemanticCache
from .config import HP, SETTINGS
from .index import GraphRAGIndex
from .ingestion.loader import load_documents
from .llm import LLMRouter
from .mcp_core import InProcTransport, McpClient, StdioTransport
from .mcp_servers import azure_cosmos_graph, clinical_terminology, telemetry_store
from .models import Document
from .stores.azure_store import BlobStore, CosmosStore
from .telemetry import TelemetryStore

log = logging.getLogger("ehcr.runtime")


class Runtime:
    def __init__(self, load_indexes: bool = True):
        self.blob, self.cosmos = BlobStore(), CosmosStore()
        self.telemetry = TelemetryStore(self.cosmos)
        self.cache = SemanticCache()
        self.llm = LLMRouter()
        self.guard = RedTeamGuard()
        self.observability = ObservabilityAgent(self.telemetry)
        self.sre = SREAgent(on_alert=self.dispatch_rca)
        self.indexes: dict[str, GraphRAGIndex] = {}
        self._lock = threading.Lock()
        self._rca_seen: set[str] = set()
        self.docs: list[Document] = []
        tenants_file = SETTINGS.data_dir / "tenants.json"
        self.tenants: dict[str, list[str]] = json.loads(tenants_file.read_text()) if tenants_file.exists() else {SETTINGS.default_tenant: ["*"]}

        stdio = SETTINGS.mcp_transport == "stdio"
        self.mcp = {
            "terminology": McpClient(clinical_terminology.NAME, StdioTransport("ehcr.mcp_servers.clinical_terminology") if stdio
                                     else InProcTransport(clinical_terminology.build_server())),
            "graph": McpClient(azure_cosmos_graph.NAME, StdioTransport("ehcr.mcp_servers.azure_cosmos_graph") if stdio
                               else InProcTransport(azure_cosmos_graph.build_server(self))),
            # telemetry is always in-process: it reads this process's live trace ring
            "telemetry": McpClient(telemetry_store.NAME, InProcTransport(telemetry_store.build_server(self))),
        }
        self.rca = RCAAgent(self.mcp["telemetry"], self.telemetry)
        from .workflow import build_rca_graph, build_workflow

        self.workflow = build_workflow(self)
        self.rca_graph = build_rca_graph(self)
        global _rt
        if _rt is None:  # tools resolve the runtime via get_runtime(); never build a second one
            _rt = self
        if load_indexes:
            self.load_indexes()
        self.sre.start_monitor()

    # --------------------------------------------------------------- indexing
    def load_indexes(self, force_rebuild: bool = False):
        self.docs = load_documents()
        for tenant, allow in self.tenants.items():
            docs = [d for d in self.docs if "*" in allow or d.doc_id in allow]
            fp = GraphRAGIndex.corpus_fingerprint(docs)
            ix = None if force_rebuild else GraphRAGIndex.load(tenant, self.blob, fp)
            if ix is None:
                ix = GraphRAGIndex.build(docs, tenant)
                try:
                    ix.save(self.blob, self.cosmos)
                except Exception as e:
                    log.warning("index persistence failed: %s", e)
                for d in docs:  # raw documents to Blob (Step 6)
                    try:
                        self.blob.put(f"raw/{tenant}/{d.doc_id}.txt", d.text.encode())
                    except Exception:
                        pass
            self.indexes[tenant] = ix
        self.cache.clear()

    def index(self, tenant: str) -> GraphRAGIndex:
        try:
            return self.indexes[tenant]
        except KeyError:
            raise KeyError(f"unknown hospital_tenant_id: {tenant}")

    # -------------------------------------------------------------------- RCA
    def dispatch_rca(self, alert: dict):
        with self._lock:
            if alert["id"] in self._rca_seen:
                return
            self._rca_seen.add(alert["id"])
        try:
            self.rca_graph.invoke({"alert": alert})
        except Exception as e:
            log.exception("RCA failed: %s", e)

    def health(self) -> dict:
        return {
            "status": "ok", "tenants": list(self.indexes), "stores": {"blob": self.blob.mode, "cosmos": self.cosmos.mode, "cache": self.cache.mode},
            "llm": {"live": self.llm.live, "primary": self.llm.model_for("primary"), "fallback": self.llm.model_for("fallback")},
            "mcp": {k: v.stats() for k, v in self.mcp.items()}, "hyperparameters": HP.to_dict(), "time": time.time(),
        }


_rt: Runtime | None = None
_rt_lock = threading.Lock()


def get_runtime() -> Runtime:
    global _rt
    if _rt is None:
        with _rt_lock:
            if _rt is None:
                _rt = Runtime()
    return _rt


def set_runtime(rt: Runtime | None):
    global _rt
    _rt = rt
