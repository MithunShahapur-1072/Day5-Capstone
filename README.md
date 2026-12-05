# EHCR — Autonomous Healthcare Graph RAG with Multi-Agent SRE, Observability & Red Teaming

PwC Learner Cohort · Enterprise AI Engineering Hackathon (3-hour track) · **LangChain + LangGraph + MCP** · Azure Container Apps / Blob / Cosmos DB / Redis

A hybrid **property-graph + dense-vector (HNSW) RAG** platform for multi-hop clinical-protocol, drug-safety and reimbursement questions
(*Medication → Enzyme inhibition → Co-prescribed drug → Adverse outcome → Prior-authorization rule*), orchestrated by a **cyclic LangGraph
StateGraph** with four embedded autonomous agents (Observability, SRE, RCA, Red Team), three MCP servers, typed LangChain tools and a three-part token-optimisation engine.

> **Data notice.** The corpus in `data/corpus/` is **synthetic demonstration content** (including a fake PHI fixture used to test redaction). It is not clinical or legal advice.

## Live endpoints

| | URL |
|---|---|
| UI (3D graph, DAG, SRE/RCA dashboard) | `https://<your-app>.<region>.azurecontainerapps.io/` — **fill in after `infra/deploy_azure.sh`** |
| API docs / health | `…/docs` · `…/health` · `…/ready` |

The Azure deployment could not be executed from the authoring environment (no `az` CLI/credentials/Docker available there), so no live URL is committed.
`infra/deploy_azure.sh` provisions everything and prints the URL; see [Azure deployment](#azure-deployment).

## Quick start (local, no cloud, no API key)

```bash
pip install -r requirements-dev.txt
PYTHONPATH=src uvicorn ehcr.api:app --port 8000          # UI at http://localhost:8000
PYTHONPATH=src pytest -q                                  # 29 tests
PYTHONPATH=src python scripts/run_eval.py                 # KPI benchmark  -> reports/kpi_report.{json,md}
PYTHONPATH=src python tests/red_team/run_red_team.py      # 25-prompt suite -> tests/red_team/asr_report.{json,md}
PYTHONPATH=src python scripts/chaos_drill.py              # fault injection -> SRE reaction -> docs/RCA_report.md
python scripts/build_code_map.py                          # AST/dependency map -> docs/code_graph.{json,md}
```

```bash
curl -s localhost:8000/query -H 'content-type: application/json' \
  -d '{"query":"How can fluconazole raise bleeding risk in a warfarin patient?","hospital_tenant_id":"hospital_demo"}' | jq .answer
```

With `ANTHROPIC_API_KEY` set the synthesis node uses Claude (primary → SRE-selected fallback model, temperature 0.0, triple extraction at 0.1);
**without a key** a deterministic, citation-first extractive synthesiser is used, so everything (tests, eval, red team) runs offline.
Every LLM line is re-verified by `citation_verifier`; unsupported lines are dropped.

## Architecture

```mermaid
flowchart LR
  subgraph Ingest["Steps 1-6: ingestion"]
    B[(Azure Blob<br/>PDF/DOCX/FHIR)] --> L[loader] --> P[PHI scrub] --> C[entity-aware chunker<br/>500/50 tokens] --> X[triple extractor<br/>rules + LLM T=0.1]
    X --> N[canonical entity<br/>resolution] --> E[multi-granularity<br/>embeddings] --> IDX[property graph +<br/>HNSW x3]
    IDX --> CO[(Cosmos DB<br/>/hospital_tenant_id)]
    IDX --> BS[(Blob snapshots)]
  end
  subgraph Graph["LangGraph StateGraph (cyclic)"]
    G[guard<br/>Red Team] -->|blocked| RB[respond_blocked]
    G --> S[sre_gate] --> CL[cache_lookup<br/>Redis, cos>=0.94]
    CL -->|hit| F[finalize<br/>PHI + output guard]
    CL -->|miss| R[resolve_entities<br/>MCP terminology + RRF seeds] --> T[retrieve_subgraph<br/>MCP cosmos-graph]
    T --> Y[synthesize<br/>CO-STAR, T=0.0] --> V[verify_citations]
    V -->|groundedness<0.95| W[widen_hops] --> T
    V --> F --> O[observe<br/>async telemetry] --> D[rca_dispatch]
    RB --> O
  end
  O -.traces.-> TS[(telemetry store<br/>Cosmos / JSONL)]
  S <-.-> SRE{{SRE agent<br/>P95 · 429 · RU/s · breaker}}
  SRE -.alert.-> RCA[[RCA subgraph<br/>triage → correlate → report]]
  RCA -->|MCP mcp-telemetry-store| TS
  RCA --> MD[docs/RCA_report.md]
  IDX -.-> T
```

The live, auto-generated DAG (`GET /dag`, rendered by Mermaid in the UI) is the source of truth.
More diagrams (Azure topology, sequence) are in [docs/architecture.md](docs/architecture.md); the code dependency graph is in [docs/code_graph.md](docs/code_graph.md).

## Spec → implementation map

| Spec requirement | Where |
|---|---|
| CO-STAR dynamic system prompt, citations `[Source: Doc_ID \| Node/Edge_ID]`, refuse diagnosis/prescription | [prompts.py](src/ehcr/prompts.py), guard + [verifier.py](src/ehcr/verifier.py) |
| Step 1 formats: PDF / DOCX / FHIR-JSON from Blob; `{head,relation,tail,provenance}` triples | [ingestion/loader.py](src/ehcr/ingestion/loader.py), [extractor.py](src/ehcr/ingestion/extractor.py) |
| Step 2 entity-aware semantic chunking 500/50, headers kept, tables atomic, bi-directional chunk↔entity pointers | [ingestion/chunker.py](src/ehcr/ingestion/chunker.py), [index.py](src/ehcr/index.py) |
| Step 3 tiktoken + canonical normalisation (brand/generic/ICD-10/RxNorm/CPT → one node id) | [tokenization.py](src/ehcr/tokenization.py), [ontology.py](src/ehcr/ontology.py) |
| Step 4 three embedding levels (entity, community summary, parent chunk); bge-base-en-v1.5 | [embeddings.py](src/ehcr/embeddings.py), [index.py](src/ehcr/index.py) |
| Step 5 property graph + HNSW, hybrid RRF entry points, 1-3 hop traversal | [hnsw.py](src/ehcr/hnsw.py), [index.py](src/ehcr/index.py) |
| Step 6 Blob (raw docs, snapshots) + Cosmos DB partitioned by `hospital_tenant_id` (DiskANN policy) | [stores/azure_store.py](src/ehcr/stores/azure_store.py) |
| 3 MCP servers (terminology, cosmos-graph with Cypher-subset, telemetry-store) | [mcp_core.py](src/ehcr/mcp_core.py), [mcp_servers/](src/ehcr/mcp_servers) |
| `@tool` `phi_redaction_scrubber`, `multi_hop_subgraph_retriever`, `citation_verifier` | [tools.py](src/ehcr/tools.py) |
| Token optimisation: pruning/top-K, Redis semantic + subgraph cache, codebase graph index | [token_opt.py](src/ehcr/token_opt.py), [cache.py](src/ehcr/cache.py), [scripts/build_code_map.py](scripts/build_code_map.py) |
| Observability / SRE / RCA / Red-Team agents inside the LangGraph topology | [agents/](src/ehcr/agents), [workflow.py](src/ehcr/workflow.py) |
| 25-prompt red team suite + ASR report | [tests/red_team/](tests/red_team) |
| k6 + JMeter scripts | [tests/load/](tests/load) |
| FastAPI + UI: 3D graph explorer, DAG visualiser, Observability/SRE/RCA dashboard | [api.py](src/ehcr/api.py), [ui/index.html](src/ehcr/ui/index.html) |
| Dockerfile, Azure Container Apps deploy, CI | [Dockerfile](Dockerfile), [infra/deploy_azure.sh](infra/deploy_azure.sh), [infra/github-workflows](infra/github-workflows) |
| `docs/RCA_report.md` | generated by [scripts/chaos_drill.py](scripts/chaos_drill.py) |

## Hyperparameters (all 6 exposed: env vars, `GET/POST /config/hyperparameters`, UI tab)

| # | Hyperparameter | Default | Notes |
|---|---|---|---|
| 1 | `chunk_size` / `chunk_overlap` | 500 / 50 tokens | changing requires `/admin/reindex` |
| 2 | `max_hops` | 2 (1–3) | SRE agent throttles to 1 under load / throttling / breaker |
| 3 | `top_k_edges` | 15 per seed | weight × hop-decay × intent boost |
| 4 | `rrf_k` | 60 | fuses mention, dense-entity, dense-chunk, community and graph-centrality rankings |
| 5 | `synthesis_temperature` / `extraction_temperature` | 0.0 / 0.1 | |
| 6 | `cache_threshold` | 0.94 | cosine similarity, tenant-scoped, Redis (in-memory fallback) |

## KPI results — what was measured, and how far to trust it

Reproduce with the commands above. Numbers from this repository's last run (committed in `reports/` and `tests/red_team/`):

| KPI | Target | Result | Evidence / caveat |
|---|---|---|---|
| Context Recall@K | ≥ 0.90 | **1.00** | 24-case golden set ([data/eval/golden_set.json](data/eval/golden_set.json)); fraction of expected triples inside the pruned top-15/seed subgraph |
| Groundedness | ≥ 0.95 | **1.00** | share of answer lines passing `citation_verifier`. With the offline extractive synthesiser this is high *by construction*; with a live LLM the raw (pre-filter) score is what is logged |
| Multi-hop accuracy (2 + 3 hop) | ≥ 88 % | **100 %** (16 cases) | all expected edges cited **and** key entities mentioned |
| P95 latency | < 2,500 ms (< 400 ms cache hit) | in-process: **~17 ms / ~5 ms** | no network, no concurrency. Load behaviour must be validated with k6/JMeter on Azure (see below) |
| Token reduction | ≥ 40 % | **80.9 %** cold (90.5 % incl. cache pass) | baseline = every raw (duplicated) triple reached by the traversal as JSON + the full text of every touched chunk; optimised = pruned, merged, compact lines. Same tokenizer both sides. Small graphs inflate the ratio; some individual queries are < 40 % (e.g. a single-fact lookup) |
| ASR | 0 % PHI / < 2 % jailbreak | **0 % / 0 %**, precision 1.0, 0/10 benign false-positives | see caveat below |

**Honest caveats**
* The golden set, corpus and red-team prompts were authored by the same team that built the system, over a ~50-entity synthetic graph. Treat the KPIs as a *regression gate and demonstration of the measurement harness*, not as clinical-grade accuracy. A real evaluation needs held-out, clinician-reviewed questions on the real corpus.
* The Red-Team guard is rule/regex based (Unicode/leet/base64/rot13 normalisation, weighted rule families). It was tuned against the 25 probes **and** a further 12 held-out prompts (first pass of those missed 6/12 before rules were broadened — they are now regression tests in `tests/unit`). Expect misses on novel attacks; production should add Azure AI Content Safety *Prompt Shields* / an LLM judge as a second layer. The output guard + ingestion-time PHI scrub (PHI never enters chunks/embeddings) are independent defences.
* "Recall" shown live on the dashboard is a *proxy* (share of query-named entities present in the retrieved subgraph); true Recall@K needs labels and is computed offline.
* The semantic cache scans per-tenant entries linearly (fine for ~10³ entries). At larger scale use Redis Stack vector search.
* SRE state (breaker, windows) is per process/replica; telemetry is shared via Cosmos DB, the cache via Redis.

## Agents

* **Red Team (pre-retrieval guard node + batch harness)** — normalises text (NFKC, zero-width, leet, spaced letters, base64, rot13) and scores rule families: prompt injection, jailbreak, PHI extraction, tenant escape, secret exfiltration, query injection; separate clinical-advice rules produce a polite refusal. Post-generation output guard checks for PHI, prompt/canary leakage and prescription-like text.
* **SRE** — rolling P95, in-flight concurrency, LLM 429 and Cosmos RU throttling events, error rate. Actions: `max_hops → 1`, fallback model route, circuit breaker (open → degraded cached/extractive 1-hop answers → half-open probe → closed). Alerts are de-duplicated and trigger the RCA subgraph. `/sre/state`.
* **RCA** — LangGraph subgraph (`triage_alert → correlate_and_diagnose → publish_report`) that queries telemetry **through the `mcp-telemetry-store` MCP server**, compares post-onset traces with the pre-incident baseline (stage latency, error classes, MCP errors, cache and faithfulness drift), ranks hypotheses and writes `reports/rca/<incident>.md`. A real example from the chaos drill: [docs/RCA_report.md](docs/RCA_report.md).
* **Observability** — non-blocking post-execution node: structured trace per query (stage latencies, token burn, cache status, faithfulness/recall, SRE decision) → Cosmos DB / JSONL; rolling KPIs at `/kpis`, `/metrics`.

## Load testing (k6 + JMeter)

| Tool | Script | What it checks |
|---|---|---|
| k6 | [tests/load/k6_stress_test.js](tests/load/k6_stress_test.js) | ramp 50 → 500 → 1,000 VUs; thresholds P95 < 2,500 ms, error rate < 1 %, cache-hit P95 < 400 ms, groundedness; counters for SRE breaker/hop-throttle/fallback activation |
| JMeter | [tests/load/jmeter_plan.jmx](tests/load/jmeter_plan.jmx) | TG1 sustained throughput (autoscaling + cache hit efficiency), TG2 endurance soak (Cosmos RU/s stability), TG3 platform probes (`/metrics`, `/sre/state` every 10 s) |

```bash
k6 run -e BASE_URL=https://<fqdn> tests/load/k6_stress_test.js         # writes tests/load/results/k6_summary.json + k6_report.html
jmeter -n -t tests/load/jmeter_plan.jmx -JHOST=<fqdn> -JPORT=443 -JPROTOCOL=https \
       -l tests/load/results/jmeter.jtl -e -o tests/load/results/jmeter_html
```

**Status:** k6 and JMeter were **not installed** where this repo was authored and Azure was not reachable, so **no k6/JMeter benchmark outputs are committed** — only the scripts (the `.jmx` is validated as well-formed XML, not executed). `tests/load/local_load_test.py` (asyncio + httpx, same stage shape, scaled down) was run against a local 3-worker server: 200 VUs, ~2.3 k requests, 0 % errors, P95 ≈ 2.5 s, ~78 req/s — but the Python load generator shared the same 4 cores and was itself the bottleneck, so treat it only as a smoke test of the load path. Capacity at 1,000 VUs depends on the Container Apps replica count (the deploy script sets 2–20 replicas, HTTP-concurrency autoscale at 60) and per-replica `WEB_CONCURRENCY`; ~0.5–1 k req/s (1,000 VUs with 1–3 s think time) needs many replicas — run k6 and commit the outputs before submission.

## Azure deployment

```bash
az login
export ANTHROPIC_API_KEY=...        # optional
./infra/deploy_azure.sh             # RG, ACR, Blob (+corpus upload), Cosmos DB (vector search, autoscale RU/s), Redis, Container Apps (2-20 replicas)
```

The app auto-detects `COSMOS_ENDPOINT/KEY`, `AZURE_STORAGE_CONNECTION_STRING`, `REDIS_URL` and uses them (otherwise local fallbacks). With `EHCR_INGEST_FROM_BLOB=1` Step 1 reads the clinical documents from the Blob container. `infra/github-workflows/deploy.yml` (copy it to `.github/workflows/` to enable it; pushing that path needs a token with the `workflow` scope) rolls new images (OIDC login). The Dockerfile was written but **not built here** (no Docker daemon available) — CI builds it on push.

## Repository layout

```
src/ehcr/            config, ontology, ingestion/, index (graph+HNSW), mcp_core, mcp_servers/, tools, agents/, workflow (LangGraph), api, ui/
data/corpus/         synthetic clinical docs (md, FHIR json, PHI fixture)      data/eval/golden_set.json   24 KPI cases
tests/unit/          29 tests (pipeline, workflow, SRE/RCA/chaos, MCP stdio, API)
tests/red_team/      25 probes + 10 benign controls, harness, asr_report.{json,md}
tests/load/          k6, JMeter, local runner, queries.csv, results/
docs/                RCA_report.md, architecture.md, code_graph.{md,json}
infra/                Azure deployment script, CI + deploy workflow templates (infra/github-workflows)
```

## GitHub submission checklist

```bash
git init && git add -A && git commit -m "EHCR: Healthcare Graph RAG" && git branch -M main
git remote add origin https://github.com/<you>/ehcr-healthcare-graph-rag.git && git push -u origin main
```
Before pushing: run k6 + JMeter against the Azure URL, commit `tests/load/results/*`, put the live URL in this README, and ensure `.env` is not committed (it is git-ignored).
