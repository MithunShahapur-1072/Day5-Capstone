"""mcp-azure-cosmos-graph: subgraph traversal over the tenant-partitioned property graph.

Exposes a Cypher-subset (``MATCH (a)-[r:REL]->(b) WHERE a.id='..' RETURN ..``) and Gremlin-style helpers.
Every call is single-tenant: ``hospital_tenant_id`` selects the Cosmos partition / index shard.
"""
from __future__ import annotations

import re

from .. import chaos
from ..mcp_core import McpServer

NAME = "mcp-azure-cosmos-graph"
_CYPHER = re.compile(
    r"MATCH\s*\(a(?::\w+)?\)\s*-\s*\[r(?::(?P<rel>\w+))?\]\s*->\s*\(b(?::\w+)?\)"
    r"(?:\s+WHERE\s+(?P<where>.+?))?\s+RETURN\s+.+?(?:\s+LIMIT\s+(?P<limit>\d+))?\s*$", re.I | re.S)
_COND = re.compile(r"(a|b)\.id\s*=\s*'([^']+)'", re.I)


def build_server(runtime=None) -> McpServer:
    if runtime is None:
        from ..runtime import get_runtime

        runtime = get_runtime()
    s = McpServer(NAME)

    def ix(tenant: str):
        chaos.maybe("cosmos")  # RU/s throttling injection point
        return runtime.index(tenant)

    @s.tool("hybrid_seed_search", "Dense (HNSW) + graph-centrality RRF entry-point lookup.",
            {"query": {"type": "string"}, "hospital_tenant_id": {"type": "string"}}, ["query", "hospital_tenant_id"])
    def hybrid_seed_search(query: str, hospital_tenant_id: str):
        return ix(hospital_tenant_id).hybrid_seeds(query)

    @s.tool("subgraph_traverse", "1-3 hop typed traversal with per-seed top-K edge pruning.",
            {"seed_entities": {"type": "array", "items": {"type": "string"}}, "max_hops": {"type": "integer"},
             "top_k": {"type": "integer"}, "hospital_tenant_id": {"type": "string"}, "query": {"type": "string"}},
            ["seed_entities", "hospital_tenant_id"])
    def subgraph_traverse(seed_entities: list, hospital_tenant_id: str, max_hops: int = 2, top_k: int = 15, query: str = ""):
        return ix(hospital_tenant_id).traverse(seed_entities, max_hops, top_k, query)

    @s.tool("get_neighbors", "Gremlin-style g.V(id).bothE() adjacency read (point read).",
            {"entity_id": {"type": "string"}, "hospital_tenant_id": {"type": "string"}}, ["entity_id", "hospital_tenant_id"])
    def get_neighbors(entity_id: str, hospital_tenant_id: str):
        g = ix(hospital_tenant_id)
        return [{"edge_id": e.edge_id, "relation": e.relation, "direction": "out" if e.head == entity_id else "in",
                 "other": other, "weight": e.weight} for e, other in g.neighbors(entity_id)]

    @s.tool("supporting_chunks", "Top source chunks for a query (parent clinical text level).",
            {"query": {"type": "string"}, "k": {"type": "integer"}, "hospital_tenant_id": {"type": "string"}},
            ["query", "hospital_tenant_id"])
    def supporting_chunks(query: str, hospital_tenant_id: str, k: int = 3):
        return ix(hospital_tenant_id).supporting_chunks(query, k)

    @s.tool("cypher_query", "Run a read-only Cypher-subset pattern query against the tenant graph.",
            {"query": {"type": "string"}, "hospital_tenant_id": {"type": "string"}}, ["query", "hospital_tenant_id"])
    def cypher_query(query: str, hospital_tenant_id: str):
        m = _CYPHER.match(query.strip())
        if not m:
            raise ValueError("unsupported Cypher; expected MATCH (a)-[r:REL]->(b) [WHERE a.id='..' AND b.id='..'] RETURN .. [LIMIT n]")
        want = {"a": None, "b": None}
        for who, val in _COND.findall(m.group("where") or ""):
            want[who.lower()] = val
        rel = (m.group("rel") or "").upper()
        limit = int(m.group("limit") or 25)
        g = ix(hospital_tenant_id)
        rows = [{"a": e.head, "r": e.relation, "b": e.tail, "edge_id": e.edge_id, "weight": e.weight}
                for e in g.edges.values()
                if (not rel or e.relation == rel) and (not want["a"] or e.head == want["a"]) and (not want["b"] or e.tail == want["b"])]
        return rows[:limit]

    return s


if __name__ == "__main__":
    build_server().serve_stdio()
