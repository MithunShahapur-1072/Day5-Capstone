# Architecture

## 1. Why hybrid property-graph + dense vectors
Clinical compliance questions are relational chains (*Active ingredient → CYP450 inhibition → co-prescribed drug → adverse outcome → prior-authorization rule*).
Dense vectors give a semantic **entry point** (brand names, paraphrases, ICD-10 codes collapse to one canonical node id); typed-edge traversal
(1-3 hops, top-K pruned) supplies the **deterministic multi-hop evidence**; every claim is cited to an edge or a source chunk and re-verified.

## 2. Azure topology

```mermaid
flowchart TB
  U[Clients / k6 / JMeter] --> ING[Container Apps ingress<br/>HTTP-concurrency autoscale 2-20]
  subgraph CA["Azure Container Apps replica (FastAPI + LangGraph, uvicorn workers)"]
    API[api.py] --> WF[LangGraph workflow]
    WF --> MCP1[mcp-clinical-terminology]
    WF --> MCP2[mcp-azure-cosmos-graph]
    WF --> MCP3[mcp-telemetry-store]
    WF --> AG[Observability · SRE · RCA · Red Team]
  end
  ING --> API
  MCP2 --> COS[(Cosmos DB NoSQL<br/>autoscale RU/s · DiskANN<br/>partition /hospital_tenant_id)]
  AG --> COS
  WF --> RED[(Azure Cache for Redis<br/>semantic + subgraph cache)]
  CA --> BLOB[(Blob Storage<br/>raw docs · graph snapshots)]
  WF --> LLM[LLM API<br/>primary → fallback]
  CA --> MON[Log Analytics / Azure Monitor]
```

## 3. Request sequence

```mermaid
sequenceDiagram
  participant C as Client
  participant G as guard (Red Team)
  participant S as sre_gate
  participant K as cache (Redis)
  participant M as MCP servers
  participant L as synthesize / verify
  participant O as observe (async)
  C->>G: POST /query
  G-->>C: blocked → refusal (no retrieval)
  G->>S: admit() → max_hops / route / breaker
  S->>K: embed + lookup (cos ≥ 0.94, tenant-scoped)
  K-->>C: hit → finalize (PHI/output guard) → observe
  K->>M: miss → find_entities, hybrid_seed_search (RRF)
  M->>M: subgraph_traverse (≤3 hops, top-K edges/seed)
  M->>L: pruned subgraph + chunks
  L->>L: CO-STAR synthesis (T=0) → citation_verifier per line
  L-->>M: groundedness < 0.95 → widen_hops (cycle)
  L->>O: answer + trace
  O-->>C: response
  O-)O: queue → telemetry store; SRE.release(); alerts → RCA subgraph
```

## 4. Multi-tenancy & privacy
* One graph/index shard per `hospital_tenant_id`; Cosmos queries are single-partition; cache keys are tenant-scoped; unknown tenants → 404.
* PHI is scrubbed **before chunking** (never embedded/indexed), on every query, on every answer, and in telemetry (traces store the scrubbed query).
* The system prompt carries a canary marker; the output guard blocks any response containing it.

## 5. SRE decision table

| Signal | Threshold (env) | Action |
|---|---|---|
| in-flight requests | ≥ `EHCR_INFLIGHT_SOFT` (64) | `max_hops → 1` |
| P95 (60 s window) | > 70 % of `EHCR_P95_TARGET_MS` | `max_hops → 1`; alert at 100 % |
| LLM HTTP 429 | ≥ 3 / 60 s | route to fallback model; alert `LLM_RATE_LIMIT` |
| Cosmos RU throttling | ≥ 3 / 60 s | `max_hops → 1`; retry once at 1 hop; alert `COSMOS_RU_THROTTLE` |
| error rate ≥ 20 % (30 s) · in-flight ≥ hard · P95 > 2× target | — | **breaker OPEN** → degraded cached/extractive 1-hop answers; half-open probe after cool-down |

Each alert fires the RCA subgraph exactly once (de-duplicated by incident id).
