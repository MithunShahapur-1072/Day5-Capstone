"""Typed LangChain @tool functions bound to the LangGraph reasoning node (spec section 5)."""
from __future__ import annotations

import hashlib

from langchain_core.tools import tool

from .config import HP, SETTINGS
from .phi import scrub
from .relations import detect_intent
from .verifier import verify_claim


@tool
def phi_redaction_scrubber(text: str) -> dict:
    """Redact HIPAA/DISHA PHI (SSN, Aadhaar, MRN, DOB, phone, e-mail, address, names) from text.
    Returns {"redacted": str, "counts": {label: n}}."""
    red, counts = scrub(text)
    return {"redacted": red, "counts": counts}


@tool
def multi_hop_subgraph_retriever(seed_entities: list[str], max_hops: int = 2, hospital_tenant_id: str = "", query: str = "") -> dict:
    """Traverse the tenant-partitioned healthcare knowledge graph 1-3 hops from canonical seed entity ids
    (e.g. 'drug:warfarin') through the mcp-azure-cosmos-graph server, with top-K edge pruning and
    Redis subgraph caching. Returns {seeds, edges, nodes, ...}."""
    from .runtime import get_runtime

    rt = get_runtime()
    tenant = hospital_tenant_id or SETTINGS.default_tenant
    hops = max(1, min(3, int(max_hops)))
    ikey = hashlib.md5("|".join(sorted(detect_intent(query))).encode()).hexdigest()[:6]
    ckey = [*seed_entities, f"@{ikey}", f"@k{HP.top_k_edges}"]
    hit = rt.cache.get_subgraph(tenant, ckey, hops)
    if hit is not None:
        return {**hit, "cache": "subgraph_hit"}
    sg = rt.mcp["graph"].call("subgraph_traverse", seed_entities=list(seed_entities), max_hops=hops,
                              top_k=HP.top_k_edges, hospital_tenant_id=tenant, query=query)
    rt.cache.put_subgraph(tenant, ckey, hops, sg)
    return {**sg, "cache": "miss"}


@tool
def citation_verifier(claim: str, subgraph_context: dict) -> dict:
    """Verify that a claim line is supported by the edges/chunks it cites in `subgraph_context`
    ({"edges": [...], "chunks": [...]}). Returns {supported, score, reason, citations}."""
    return verify_claim(claim, subgraph_context)


REASONING_TOOLS = [phi_redaction_scrubber, multi_hop_subgraph_retriever, citation_verifier]
