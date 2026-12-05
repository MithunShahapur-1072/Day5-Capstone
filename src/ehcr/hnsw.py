"""Compact pure-python/numpy HNSW (Malkov & Yashunin) for cosine similarity on unit vectors.

In Azure the same vectors are stored in Cosmos DB with a DiskANN vector policy; this in-process
index serves the low-latency hybrid entry-point lookup.
"""
from __future__ import annotations

import heapq
import math
import random

import numpy as np


class HNSWIndex:
    def __init__(self, dim: int, M: int = 16, ef_construction: int = 100, ef_search: int = 64, seed: int = 7):
        self.dim, self.M, self.M0 = dim, M, 2 * M
        self.efc, self.efs = ef_construction, ef_search
        self.mL = 1.0 / math.log(M)
        self.rng = random.Random(seed)
        self._mat = np.zeros((64, dim), dtype=np.float32)
        self.ids: list[str] = []
        self.neigh: list[list[list[int]]] = []
        self.entry = -1
        self.max_level = -1

    def __len__(self):
        return len(self.ids)

    def _d(self, q, i) -> float:
        return 1.0 - float(self._mat[i] @ q)

    def _search_layer(self, q, eps, ef, level):
        visited = set(eps)
        cand = [(self._d(q, e), e) for e in eps]
        heapq.heapify(cand)
        res = [(-d, e) for d, e in cand]
        heapq.heapify(res)
        while cand:
            d, c = heapq.heappop(cand)
            if len(res) >= ef and d > -res[0][0]:
                break
            for n in self.neigh[c][level] if level < len(self.neigh[c]) else ():
                if n in visited:
                    continue
                visited.add(n)
                dn = self._d(q, n)
                if len(res) < ef or dn < -res[0][0]:
                    heapq.heappush(cand, (dn, n))
                    heapq.heappush(res, (-dn, n))
                    if len(res) > ef:
                        heapq.heappop(res)
        return sorted((-nd, i) for nd, i in res)

    def add(self, id_: str, vec: np.ndarray):
        i = len(self.ids)
        if i >= self._mat.shape[0]:
            self._mat = np.vstack([self._mat, np.zeros_like(self._mat)])
        self._mat[i] = vec
        level = int(-math.log(max(self.rng.random(), 1e-12)) * self.mL)
        self.ids.append(id_)
        self.neigh.append([[] for _ in range(level + 1)])
        if self.entry < 0:
            self.entry, self.max_level = i, level
            return
        ep = [self.entry]
        for l in range(self.max_level, level, -1):
            ep = [self._search_layer(vec, ep, 1, l)[0][1]]
        for l in range(min(level, self.max_level), -1, -1):
            found = self._search_layer(vec, ep, self.efc, l)
            m = self.M0 if l == 0 else self.M
            chosen = [n for _, n in found[:m]]
            self.neigh[i][l] = list(chosen)
            for n in chosen:
                lst = self.neigh[n][l]
                lst.append(i)
                if len(lst) > m:
                    lst.sort(key=lambda x: self._d(self._mat[n], x))
                    del lst[m:]
            ep = [n for _, n in found]
        if level > self.max_level:
            self.entry, self.max_level = i, level

    def search(self, q: np.ndarray, k: int = 10) -> list[tuple[str, float]]:
        if self.entry < 0:
            return []
        ep = [self.entry]
        for l in range(self.max_level, 0, -1):
            ep = [self._search_layer(q, ep, 1, l)[0][1]]
        found = self._search_layer(q, ep, max(self.efs, k), 0)[:k]
        return [(self.ids[i], 1.0 - d) for d, i in found]

    def brute(self, q: np.ndarray, k: int = 10) -> list[tuple[str, float]]:
        sims = self._mat[: len(self.ids)] @ q
        order = np.argsort(-sims)[:k]
        return [(self.ids[i], float(sims[i])) for i in order]
