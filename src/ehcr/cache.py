"""Semantic + subgraph cache (Redis, with an in-memory fallback).

* semantic cache : query embedding -> cached answer/subgraph when cosine >= HP.cache_threshold (0.94)
* subgraph cache : (tenant, sorted seeds, hops) -> traversed 2-hop subgraph (skips graph traversal)
Keys are tenant-scoped; a lookup never crosses tenants.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import OrderedDict

import numpy as np

from .config import HP, SETTINGS


class SemanticCache:
    def __init__(self, max_items: int = 5000, ttl_s: int = 3600):
        self.ttl, self.max_items = ttl_s, max_items
        self._lock = threading.Lock()
        self._mem: OrderedDict[str, dict] = OrderedDict()  # tenant:key -> entry
        self._sub: OrderedDict[str, dict] = OrderedDict()
        self.r = None
        self.hits = self.misses = self.sub_hits = self.sub_misses = 0
        if SETTINGS.redis_url:
            try:
                import redis

                self.r = redis.Redis.from_url(SETTINGS.redis_url, socket_timeout=0.25, socket_connect_timeout=0.5)
                self.r.ping()
            except Exception:
                self.r = None

    @property
    def mode(self) -> str:
        return "redis" if self.r else "in-memory"

    @staticmethod
    def _vkey(vec) -> str:
        return hashlib.md5(json.dumps(vec).encode()).hexdigest()[:16]

    # ---------------------------------------------------------- semantic cache
    def lookup(self, tenant: str, qvec: np.ndarray, config_sig: str = "") -> tuple[dict | None, float]:
        best, best_sim = None, 0.0
        now = time.time()
        try:
            entries = self._entries(tenant)
        except Exception:
            entries = []
        for e in entries:
            if e["exp"] < now or e.get("sig") != config_sig:
                continue
            vec = e["vec"] if isinstance(e["vec"], np.ndarray) else np.asarray(e["vec"], dtype=np.float32)
            sim = float(np.dot(qvec, vec))
            if sim > best_sim:
                best, best_sim = e, sim
        if best is not None and best_sim >= HP.cache_threshold:
            self.hits += 1
            return best["value"], best_sim
        self.misses += 1
        return None, best_sim

    def store(self, tenant: str, qvec: np.ndarray, value: dict, config_sig: str = ""):
        entry = {"vec": [round(float(x), 5) for x in qvec], "value": value, "exp": time.time() + self.ttl, "sig": config_sig}
        try:
            if self.r:
                k = f"sc:{tenant}:{self._vkey(entry['vec'])}"
                self.r.setex(k, self.ttl, json.dumps(entry))
                self.r.sadd(f"sc:idx:{tenant}", k)
            else:
                entry["vec"] = np.asarray(entry["vec"], dtype=np.float32)  # keep as ndarray in-process
                with self._lock:
                    self._mem[f"{tenant}:{self._vkey(entry['vec'].tolist())}"] = entry
                    while len(self._mem) > self.max_items:
                        self._mem.popitem(last=False)
        except Exception:
            pass

    def _entries(self, tenant: str) -> list[dict]:
        if self.r:
            out = []
            for k in self.r.smembers(f"sc:idx:{tenant}"):
                raw = self.r.get(k)
                if raw:
                    out.append(json.loads(raw))
            return out
        pre = tenant + ":"
        with self._lock:
            return [v for k, v in self._mem.items() if k.startswith(pre)]

    # --------------------------------------------------------- subgraph cache
    def get_subgraph(self, tenant: str, seeds: list[str], hops: int) -> dict | None:
        key = f"sg:{tenant}:{hops}:{'|'.join(sorted(seeds))}"
        try:
            if self.r:
                raw = self.r.get(key)
                val = json.loads(raw) if raw else None
            else:
                with self._lock:
                    ent = self._sub.get(key)
                    val = ent["v"] if ent and ent["exp"] > time.time() else None
        except Exception:
            val = None
        if val is None:
            self.sub_misses += 1
        else:
            self.sub_hits += 1
        return val

    def put_subgraph(self, tenant: str, seeds: list[str], hops: int, sg: dict):
        key = f"sg:{tenant}:{hops}:{'|'.join(sorted(seeds))}"
        try:
            if self.r:
                self.r.setex(key, self.ttl, json.dumps(sg))
            else:
                with self._lock:
                    self._sub[key] = {"v": sg, "exp": time.time() + self.ttl}
                    while len(self._sub) > self.max_items:
                        self._sub.popitem(last=False)
        except Exception:
            pass

    def clear(self):
        with self._lock:
            self._mem.clear()
            self._sub.clear()
        if self.r:
            try:
                for k in self.r.scan_iter("sc:*"):
                    self.r.delete(k)
                for k in self.r.scan_iter("sg:*"):
                    self.r.delete(k)
            except Exception:
                pass

    def stats(self) -> dict:
        tot = self.hits + self.misses
        return {"mode": self.mode, "semantic_hits": self.hits, "semantic_misses": self.misses,
                "semantic_hit_ratio": round(self.hits / tot, 4) if tot else 0.0,
                "subgraph_hits": self.sub_hits, "subgraph_misses": self.sub_misses, "threshold": HP.cache_threshold}
