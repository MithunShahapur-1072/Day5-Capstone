"""Step 4 - dense embeddings.

* ``bge``  : BAAI/bge-base-en-v1.5 via sentence-transformers (768-d) when installed (EHCR_EMBEDDER=bge).
* ``hash`` : deterministic 768-d signed feature-hashing embedder run on *canonicalised* text (brand/generic
             /ICD-10 mentions are first collapsed to node-id tokens), so the stack works offline and in CI.
"""
from __future__ import annotations

import re
import zlib
from functools import lru_cache

import numpy as np

from .config import SETTINGS
from .ontology import get_ontology

DIM = 768
_TOK = re.compile(r"[a-z0-9_]+")
_STOP = set("a an the of to in for and or is are be by with on at as it this that what which who how why does do can should".split())


class HashingEmbedder:
    name = "hash-768"
    dim = DIM

    def __init__(self):
        self.ont = get_ontology()

    @lru_cache(maxsize=20000)
    def _one(self, text: str) -> bytes:
        canon = self.ont.canonicalize_text(text).lower()
        toks = [t for t in _TOK.findall(canon) if t not in _STOP]
        feats: dict[int, float] = {}

        def add(f: str, w: float):
            h = zlib.crc32(f.encode())
            idx = h % DIM
            sign = 1.0 if (h >> 16) & 1 else -1.0
            feats[idx] = feats.get(idx, 0.0) + sign * w

        for t in toks:
            add(t, 2.0 if "_" in t and t.split("_")[0] in {"drug", "cond", "enzyme", "policy", "lab", "proc", "outcome", "reg"} else 1.0)
        for a, b in zip(toks, toks[1:]):
            add(a + " " + b, 0.7)
        v = np.zeros(DIM, dtype=np.float32)
        for i, w in feats.items():
            v[i] = np.sign(w) * np.log1p(abs(w))
        n = np.linalg.norm(v)
        if n > 0:
            v /= n
        return v.tobytes()

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.vstack([np.frombuffer(self._one(t), dtype=np.float32) for t in texts]) if texts else np.zeros((0, DIM), np.float32)


class BGEEmbedder:
    name = "BAAI/bge-base-en-v1.5"
    dim = 768
    _QP = "Represent this sentence for searching relevant passages: "

    def __init__(self):
        from sentence_transformers import SentenceTransformer  # optional heavy dependency

        self.model = SentenceTransformer("BAAI/bge-base-en-v1.5")

    def embed(self, texts: list[str], query: bool = False) -> np.ndarray:
        if query:
            texts = [self._QP + t for t in texts]
        return np.asarray(self.model.encode(texts, normalize_embeddings=True), dtype=np.float32)


@lru_cache(maxsize=1)
def get_embedder():
    if SETTINGS.embedder == "bge":
        try:
            return BGEEmbedder()
        except Exception as e:  # pragma: no cover
            print(f"[embeddings] bge unavailable ({e}); using hashing embedder")
    return HashingEmbedder()


def embed_query(text: str) -> np.ndarray:
    e = get_embedder()
    return (e.embed([text], query=True) if isinstance(e, BGEEmbedder) else e.embed([text]))[0]
