"""Step 6 - persistence.

* Azure Blob Storage: raw clinical documents + graph snapshots
* Azure Cosmos DB   : adjacency lists, DiskANN/HNSW vectors, telemetry - partitioned by /hospital_tenant_id

Each store transparently falls back to a local directory when the Azure credentials are not configured so the
repository runs end-to-end on a laptop / CI runner.
"""
from __future__ import annotations

import json
import logging
import threading
from pathlib import Path

from ..config import SETTINGS

log = logging.getLogger("ehcr.stores")


class BlobStore:
    def __init__(self):
        self.local = SETTINGS.state_dir / "blob"
        self.local.mkdir(parents=True, exist_ok=True)
        self.client = None
        if SETTINGS.blob_conn:
            try:
                from azure.storage.blob import BlobServiceClient

                svc = BlobServiceClient.from_connection_string(SETTINGS.blob_conn)
                self.client = svc.get_container_client(SETTINGS.blob_container)
                try:
                    self.client.create_container()
                except Exception:
                    pass
            except Exception as e:
                log.warning("Azure Blob unavailable (%s); using local dir", e)

    @property
    def mode(self) -> str:
        return "azure-blob" if self.client else "local-fs"

    def put(self, name: str, data: bytes):
        if self.client:
            self.client.upload_blob(name, data, overwrite=True)
        else:
            p = self.local / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)

    def get(self, name: str) -> bytes | None:
        if self.client:
            try:
                return self.client.download_blob(name).readall()
            except Exception:
                return None
        p = self.local / name
        return p.read_bytes() if p.exists() else None


_VECTOR_CONTAINERS = {"entities": "/embedding", "chunks": "/embedding", "communities": "/embedding"}


class CosmosStore:
    """Document store with mandatory `hospital_tenant_id` partition key."""

    def __init__(self):
        self.local = SETTINGS.state_dir / "cosmos"
        self.local.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.db = None
        self._containers: dict = {}
        if SETTINGS.cosmos_endpoint and SETTINGS.cosmos_key:
            try:
                from azure.cosmos import CosmosClient

                self.db = CosmosClient(SETTINGS.cosmos_endpoint, SETTINGS.cosmos_key).create_database_if_not_exists(SETTINGS.cosmos_database)
            except Exception as e:
                log.warning("Cosmos DB unavailable (%s); using local jsonl", e)

    @property
    def mode(self) -> str:
        return "azure-cosmos" if self.db else "local-jsonl"

    def _container(self, name: str):
        if name in self._containers:
            return self._containers[name]
        from azure.cosmos import PartitionKey

        kw = {}
        if name in _VECTOR_CONTAINERS:  # DiskANN vector index policy (azure-cosmos >= 4.7)
            kw["vector_embedding_policy"] = {"vectorEmbeddings": [{"path": "/embedding", "dataType": "float32", "dimensions": 768, "distanceFunction": "cosine"}]}
            kw["indexing_policy"] = {"indexingMode": "consistent", "automatic": True,
                                     "includedPaths": [{"path": "/*"}], "excludedPaths": [{"path": "/embedding/*"}],
                                     "vectorIndexes": [{"path": "/embedding", "type": "diskANN"}]}
        try:
            c = self.db.create_container_if_not_exists(id=name, partition_key=PartitionKey(path="/hospital_tenant_id"), **kw)
        except TypeError:
            c = self.db.create_container_if_not_exists(id=name, partition_key=PartitionKey(path="/hospital_tenant_id"))
        self._containers[name] = c
        return c

    def _file(self, container: str, tenant: str) -> Path:
        d = self.local / container
        d.mkdir(parents=True, exist_ok=True)
        return d / f"{tenant}.jsonl"

    def upsert(self, container: str, doc: dict):
        if "hospital_tenant_id" not in doc or "id" not in doc:
            raise ValueError("documents require 'id' and 'hospital_tenant_id' (partition key)")
        if self.db:
            self._container(container).upsert_item(doc)
            return
        with self._lock, open(self._file(container, doc["hospital_tenant_id"]), "a") as f:
            f.write(json.dumps(doc, separators=(",", ":")) + "\n")

    def upsert_many(self, container: str, docs: list[dict]):
        if self.db:
            for d in docs:
                self.upsert(container, d)
            return
        by_t: dict[str, list[dict]] = {}
        for d in docs:
            by_t.setdefault(d["hospital_tenant_id"], []).append(d)
        with self._lock:
            for t, ds in by_t.items():
                with open(self._file(container, t), "a") as f:
                    f.writelines(json.dumps(d, separators=(",", ":")) + "\n" for d in ds)

    def query(self, container: str, tenant: str, limit: int = 1000, where: str = "") -> list[dict]:
        """Single-partition query (never cross-tenant)."""
        if self.db:
            q = "SELECT * FROM c" + (f" WHERE {where}" if where else "")
            return list(self._container(container).query_items(q, partition_key=tenant, max_item_count=limit))[:limit]
        p = self._file(container, tenant)
        if not p.exists():
            return []
        latest: dict[str, dict] = {}
        for line in p.read_text().splitlines()[-50000:]:
            try:
                d = json.loads(line)
                latest[d["id"]] = d
            except Exception:
                continue
        return list(latest.values())[-limit:]

    def reset(self, container: str, tenant: str):
        if not self.db:
            self._file(container, tenant).unlink(missing_ok=True)
