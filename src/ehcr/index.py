"""Steps 4-6: multi-granularity embeddings, hybrid property-graph + HNSW index, persistence.

``GraphRAGIndex`` is tenant-scoped: one instance per ``hospital_tenant_id`` (strict isolation).
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from collections import defaultdict, deque

import numpy as np

from .config import HP, SETTINGS
from .embeddings import DIM, embed_query, get_embedder
from .hnsw import HNSWIndex
from .ingestion.chunker import chunk_document
from .ingestion.extractor import extract_triples
from .models import Chunk, Document, Edge, Triple
from .ontology import get_ontology
from .phi import scrub
from .relations import REL_PHRASE, detect_intent
from .stores.azure_store import BlobStore, CosmosStore


SCHEMA_VERSION = 2  # bump when extraction/merge logic changes (invalidates persisted snapshots)


def _embed_docs(texts: list[str]) -> np.ndarray:
    return get_embedder().embed(texts)


class GraphRAGIndex:
    def __init__(self, tenant_id: str):
        self.tenant_id = tenant_id
        self.ont = get_ontology()
        self.chunks: dict[str, Chunk] = {}
        self.raw_triples: list[Triple] = []
        self.edges: dict[str, Edge] = {}
        self.adj: dict[str, list[str]] = defaultdict(list)  # node -> edge ids (both directions)
        self.entity_chunks: dict[str, list[str]] = defaultdict(list)  # entity -> chunks (reverse pointer)
        self.entities: dict[str, dict] = {}
        self.communities: list[dict] = []
        self.emb: dict[str, dict[str, np.ndarray]] = {"entity": {}, "chunk": {}, "community": {}}
        self.idx = {k: HNSWIndex(DIM) for k in ("entity", "chunk", "community")}
        self.stats: dict = {}
        self.fingerprint = ""

    # ------------------------------------------------------------------ build
    @classmethod
    def build(cls, docs: list[Document], tenant_id: str) -> "GraphRAGIndex":
        t0 = time.time()
        self = cls(tenant_id)
        phi_found: dict[str, int] = {}
        for d in docs:
            clean, counts = scrub(d.text)  # PHI never enters chunks / triples / embeddings
            for k, v in counts.items():
                phi_found[k] = phi_found.get(k, 0) + v
            d2 = Document(d.doc_id, clean, d.source_uri, tenant_id)
            for ch in chunk_document(d2):
                self.chunks[ch.chunk_id] = ch
                for t in extract_triples(ch):
                    t.tenant_id = tenant_id
                    self.raw_triples.append(t)
        self._merge_edges()
        self._build_entities()
        self._build_communities()
        self._embed_and_index()
        self.fingerprint = self.corpus_fingerprint(docs)
        self.stats = {
            "tenant": tenant_id, "documents": len(docs), "chunks": len(self.chunks),
            "raw_triples": len(self.raw_triples), "edges": len(self.edges), "entities": len(self.entities),
            "communities": len(self.communities), "phi_redacted_at_ingest": phi_found,
            "embedder": get_embedder().name, "build_seconds": round(time.time() - t0, 2),
        }
        return self

    @staticmethod
    def corpus_fingerprint(docs: list[Document]) -> str:
        h = hashlib.sha256()
        for d in sorted(docs, key=lambda x: x.doc_id):
            h.update(d.doc_id.encode() + d.text.encode())
        h.update(f"v{SCHEMA_VERSION}/{HP.chunk_size}/{HP.chunk_overlap}/{get_embedder().name}".encode())
        return h.hexdigest()[:16]

    def _merge_edges(self):
        for t in self.raw_triples:
            e = self.edges.get(t.edge_id)
            prov = {"doc_id": t.doc_id, "chunk_id": t.provenance, "evidence": t.evidence}
            if e is None:
                self.edges[t.edge_id] = Edge(t.edge_id, t.head, t.relation, t.tail, t.weight, 1, [prov])
            else:  # noisy-OR evidence aggregation
                e.weight = round(1 - (1 - e.weight) * (1 - t.weight * 0.5), 4)
                e.support += 1
                e.provenance.append(prov)
        for e in self.edges.values():
            self.adj[e.head].append(e.edge_id)
            self.adj[e.tail].append(e.edge_id)

    def _build_entities(self):
        for ch in self.chunks.values():
            for eid in ch.entity_ids:
                self.entity_chunks[eid].append(ch.chunk_id)
        for eid in set(self.adj) | set(self.entity_chunks):
            o = self.ont.entities.get(eid)
            if not o:
                continue
            edges = sorted((self.edges[x] for x in self.adj.get(eid, [])), key=lambda e: -e.weight)
            rel_text = " ".join(f"{self.ont.name(e.head)} {REL_PHRASE.get(e.relation, e.relation)} {self.ont.name(e.tail)}." for e in edges[:6])
            self.entities[eid] = {
                "id": eid, "name": o.name, "type": o.type, "codes": o.codes, "description": o.description,
                "text": f"{o.name} ({o.type}). {o.description} Aliases: {', '.join(o.aliases)}. {rel_text}",
                "centrality": round(sum(e.weight for e in edges), 4), "degree": len(edges),
                "chunk_ids": list(dict.fromkeys(self.entity_chunks.get(eid, []))),
            }

    def _build_communities(self):
        """Weighted label propagation -> hierarchical-level-1 community summaries."""
        nodes = sorted(self.entities)
        label = {n: n for n in nodes}
        for _ in range(10):
            changed = False
            for n in nodes:
                score: dict[str, float] = defaultdict(float)
                for eid in self.adj.get(n, []):
                    e = self.edges[eid]
                    other = e.tail if e.head == n else e.head
                    if other in label:
                        score[label[other]] += e.weight
                if score:
                    best = max(sorted(score), key=lambda k: score[k])
                    if best != label[n]:
                        label[n], changed = best, True
            if not changed:
                break
        groups: dict[str, list[str]] = defaultdict(list)
        for n, l in label.items():
            groups[l].append(n)
        for i, (_, members) in enumerate(sorted(groups.items(), key=lambda kv: -len(kv[1]))):
            if len(members) < 2:
                continue
            ms = set(members)
            top = sorted((e for e in self.edges.values() if e.head in ms and e.tail in ms), key=lambda e: -e.weight)[:8]
            summ = (f"Community of {len(members)} related entities: " + ", ".join(self.ont.name(m) for m in members[:12]) + ". Key relations: "
                    + " ".join(f"{self.ont.name(e.head)} {REL_PHRASE.get(e.relation, e.relation)} {self.ont.name(e.tail)}." for e in top))
            self.communities.append({"id": f"comm-{i:02d}", "members": members, "summary": summ})

    def _embed_and_index(self):
        for kind, items in (
            ("entity", [(k, v["text"]) for k, v in self.entities.items()]),
            ("chunk", [(k, c.text) for k, c in self.chunks.items()]),
            ("community", [(c["id"], c["summary"]) for c in self.communities]),
        ):
            if not items:
                continue
            vecs = _embed_docs([t for _, t in items])
            for (k, _), v in zip(items, vecs):
                self.emb[kind][k] = v
        self._rebuild_hnsw()

    def _rebuild_hnsw(self):
        self.idx = {k: HNSWIndex(DIM) for k in ("entity", "chunk", "community")}
        for kind, d in self.emb.items():
            for k, v in d.items():
                self.idx[kind].add(k, v)

    # --------------------------------------------------------------- retrieval
    def centrality(self, eid: str) -> float:
        return self.entities.get(eid, {}).get("centrality", 0.0)

    def hybrid_seeds(self, query: str, n_extra: int = 2, rrf_k: int | None = None) -> list[dict]:
        """Entry-point lookup: dense entity/chunk/community hits fused with graph centrality via RRF."""
        k = rrf_k or HP.rrf_k
        q = embed_query(query)
        mentions = [e for e in self.ont.entity_ids(query) if e in self.entities]
        ent_hits = [i for i, _ in self.idx["entity"].search(q, 10)]
        chunk_entities: list[str] = []
        for cid, _ in self.idx["chunk"].search(q, 6):
            for e in self.chunks[cid].entity_ids:
                if e not in chunk_entities and e in self.entities:
                    chunk_entities.append(e)
        comm_entities: list[str] = []
        by_id = {c["id"]: c for c in self.communities}
        for cid, _ in self.idx["community"].search(q, 2):
            comm_entities += sorted(by_id[cid]["members"], key=lambda m: -self.centrality(m))[:6]
        cand = list(dict.fromkeys(mentions + ent_hits + chunk_entities + comm_entities))
        lists = {"mention": mentions, "dense_entity": ent_hits, "dense_chunk": chunk_entities,
                 "dense_community": comm_entities, "centrality": sorted(cand, key=lambda e: -self.centrality(e))}
        score: dict[str, float] = defaultdict(float)
        src: dict[str, list[str]] = defaultdict(list)
        for name, lst in lists.items():
            for r, e in enumerate(lst):
                score[e] += (2.0 if name == "mention" else 1.0) / (k + r + 1)
                src[e].append(name)
        ranked = sorted(score, key=lambda e: -score[e])
        seeds = list(mentions[:6])
        for e in ranked:  # dense/graph-centrality entry points only when the query names no known entity
            if len(seeds) >= n_extra or mentions:
                break
            seeds.append(e)
        return [{"entity_id": e, "name": self.ont.name(e), "rrf": round(score[e], 5), "sources": src[e]} for e in seeds]

    def neighbors(self, eid: str) -> list[tuple[Edge, str]]:
        out = []
        for x in self.adj.get(eid, []):
            e = self.edges[x]
            out.append((e, e.tail if e.head == eid else e.head))
        return out

    def traverse(self, seeds: list[str], max_hops: int | None = None, top_k: int | None = None, query: str = "") -> dict:
        """1-3 hop typed traversal with per-seed top-K edge pruning (weight x hop-decay x intent boost)."""
        hops = max(1, min(3, int(max_hops or HP.max_hops)))
        k = top_k or HP.top_k_edges
        seeds = [s for s in dict.fromkeys(seeds) if s in self.entities]
        intent = detect_intent(query) if query else set()
        seedset = set(seeds)
        best: dict[str, dict] = {}
        visited_edges_all: set[str] = set()
        for s in seeds:
            seen_nodes = {s}
            frontier = [s]
            scored: dict[str, tuple[float, int]] = {}
            for h in range(hops):
                nxt = []
                for node in frontier:
                    for e, other in self.neighbors(node):
                        sc = e.weight * (0.78 ** h)
                        if e.relation in intent:
                            sc *= 1.35
                        sc *= 1 + 0.4 * ((e.head in seedset) + (e.tail in seedset) - 1 if h else 0)
                        if e.edge_id not in scored or scored[e.edge_id][0] < sc:
                            scored[e.edge_id] = (sc, min(h, scored.get(e.edge_id, (0, h))[1]))
                        if other not in seen_nodes:
                            seen_nodes.add(other)
                            nxt.append(other)
                frontier = nxt
            visited_edges_all |= set(scored)
            for eid, (sc, h) in sorted(scored.items(), key=lambda kv: -kv[1][0])[:k]:
                cur = best.get(eid)
                if cur is None or cur["score"] < sc:
                    best[eid] = {"score": round(sc, 4), "hop": h}
        edges = []
        for eid, meta in sorted(best.items(), key=lambda kv: -kv[1]["score"]):
            d = self.edges[eid].to_dict()
            d.update(meta)
            edges.append(d)
        nodes = {n for e in edges for n in (e["head"], e["tail"])} | set(seeds)
        raw_before = [t for t in self.raw_triples if t.edge_id in visited_edges_all]
        return {
            "tenant": self.tenant_id, "seeds": seeds, "max_hops": hops, "top_k": k,
            "edges": edges,
            "nodes": [{"id": n, "name": self.ont.name(n), "type": self.entities.get(n, {}).get("type", "?")} for n in sorted(nodes)],
            "edges_before_prune": len(visited_edges_all),
            "raw_triples_before_prune": len(raw_before),
            "visited_chunks": sorted({t.provenance for t in raw_before}),
        }

    def supporting_chunks(self, query: str, k: int = 3) -> list[dict]:
        out = []
        for cid, sim in self.idx["chunk"].search(embed_query(query), k):
            c = self.chunks[cid]
            out.append({"chunk_id": cid, "doc_id": c.doc_id, "section": c.section, "text": c.text, "similarity": round(sim, 4)})
        return out

    # ------------------------------------------------------------ UI projection
    def graph_view(self) -> dict:
        return {
            "tenant": self.tenant_id,
            "nodes": [{"id": k, "name": v["name"], "type": v["type"], "val": 1 + v["degree"]} for k, v in self.entities.items()],
            "links": [{"source": e.head, "target": e.tail, "relation": e.relation, "edge_id": e.edge_id, "weight": e.weight} for e in self.edges.values()],
        }

    # ------------------------------------------------------------- persistence
    def to_snapshot(self) -> dict:
        r = lambda v: [round(float(x), 5) for x in v]
        return {
            "tenant": self.tenant_id, "fingerprint": self.fingerprint, "stats": self.stats,
            "chunks": [c.to_dict() for c in self.chunks.values()],
            "raw_triples": [t.to_dict() for t in self.raw_triples],
            "communities": self.communities,
            "emb": {k: {i: r(v) for i, v in d.items()} for k, d in self.emb.items()},
        }

    @classmethod
    def from_snapshot(cls, snap: dict) -> "GraphRAGIndex":
        self = cls(snap["tenant"])
        self.fingerprint, self.stats = snap["fingerprint"], snap["stats"]
        for c in snap["chunks"]:
            self.chunks[c["chunk_id"]] = Chunk(**c)
        for t in snap["raw_triples"]:
            t.pop("edge_id", None)
            self.raw_triples.append(Triple(**t))
        self._merge_edges()
        self._build_entities()
        self.communities = snap["communities"]
        self.emb = {k: {i: np.asarray(v, dtype=np.float32) for i, v in d.items()} for k, d in snap["emb"].items()}
        self._rebuild_hnsw()
        return self

    def save(self, blob: BlobStore, cosmos: CosmosStore):
        t = self.tenant_id
        blob.put(f"snapshots/{t}/graph.json", json.dumps(self.to_snapshot()).encode())
        r = lambda v: [round(float(x), 5) for x in v]
        for c in ("entities", "chunks", "communities"):
            cosmos.reset(c, t)
        cosmos.upsert_many("entities", [
            {"id": eid, "hospital_tenant_id": t, **{k: v for k, v in ent.items() if k != "text"},
             "adjacency": [{"edge_id": x, "to": (self.edges[x].tail if self.edges[x].head == eid else self.edges[x].head),
                            "relation": self.edges[x].relation, "outgoing": self.edges[x].head == eid, "weight": self.edges[x].weight}
                           for x in self.adj.get(eid, [])],
             "embedding": r(self.emb["entity"][eid])} for eid, ent in self.entities.items() if eid in self.emb["entity"]])
        cosmos.upsert_many("chunks", [{"id": cid.replace("#", "_"), "hospital_tenant_id": t, **c.to_dict(), "embedding": r(self.emb["chunk"][cid])}
                                       for cid, c in self.chunks.items()])
        cosmos.upsert_many("communities", [{"id": c["id"], "hospital_tenant_id": t, **c, "embedding": r(self.emb["community"][c["id"]])}
                                           for c in self.communities if c["id"] in self.emb["community"]])

    @classmethod
    def load(cls, tenant: str, blob: BlobStore, fingerprint: str) -> "GraphRAGIndex | None":
        raw = blob.get(f"snapshots/{tenant}/graph.json")
        if not raw:
            return None
        try:
            snap = json.loads(raw)
            return cls.from_snapshot(snap) if snap.get("fingerprint") == fingerprint else None
        except Exception:
            return None
