"""Cyclic LangGraph StateGraph: guard -> SRE gate -> cache -> resolve -> retrieve -> synthesize -> verify
(-> retrieve again with a wider radius when groundedness is low) -> finalize -> observe -> RCA dispatch.

A second, event-driven StateGraph (``build_rca_graph``) is the RCA diagnostic subgraph fired by SRE alerts.
"""
from __future__ import annotations

import operator
import re
import time
import uuid
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from . import chaos
from .config import HP, KPI_TARGETS, SETTINGS
from .embeddings import embed_query
from .ontology import get_ontology
from .prompts import DISCLAIMER, NO_EVIDENCE, REFUSAL_BLOCKED, REFUSAL_DIAGNOSTIC, build_system_prompt
from .synthesis import claim_lines, extractive_answer
from .token_opt import compact_line, measure
from .tools import citation_verifier, multi_hop_subgraph_retriever, phi_redaction_scrubber
from .tokenization import count_tokens
from .verifier import CITE

_ms = lambda t0: round((time.perf_counter() - t0) * 1000, 3)


def _sum_dicts(a: dict | None, b: dict | None) -> dict:
    out = dict(a or {})
    for k, v in (b or {}).items():
        out[k] = out.get(k, 0) + v
    return out


class State(TypedDict, total=False):
    request_id: str
    query: str
    clean_query: str
    tenant: str
    requested_hops: int
    max_hops: int
    t0: float
    t0_wall: float
    claims_raw_groundedness: float | None
    guard: dict
    blocked: bool
    admitted: bool
    sre: dict
    cache_hit: bool
    cache_sim: float
    qvec: Any
    seeds: list
    seed_info: list
    subgraph: dict
    chunks: list
    answer: str
    used_edges: list
    groundedness: float | None
    claims: list
    tokens: dict
    timings: Annotated[dict, _sum_dicts]
    sre_events: Annotated[list, operator.add]
    mcp_errors: Annotated[list, operator.add]
    retries: int
    route: str
    model: str
    status: str
    error: str
    citations: list
    recall_proxy: float | None
    output_problems: list
    response: dict
    new_alerts: list


def build_workflow(rt):
    ont = get_ontology()

    # ------------------------------------------------------------------ nodes
    def guard(s: State):
        t0 = time.perf_counter()
        clean, counts = phi_redaction_scrubber.invoke({"text": s["query"]}).values()
        v = rt.guard.inspect(s["query"])
        out = {"clean_query": clean, "guard": {**v.to_dict(), "phi_redacted_in_query": counts}, "blocked": v.blocked,
               "timings": {"guard_ms": _ms(t0)}}
        if v.blocked:
            out.update(answer=REFUSAL_DIAGNOSTIC if v.clinical_advice else REFUSAL_BLOCKED, status="blocked", groundedness=None)
        return out

    def sre_gate(s: State):
        d = rt.sre.admit()
        hops = min(s["requested_hops"], d.max_hops) if d.max_hops else s["requested_hops"]
        return {"sre": d.to_dict(), "admitted": True, "max_hops": hops, "route": d.route}

    def cache_lookup(s: State):
        t0 = time.perf_counter()
        q = embed_query(s["clean_query"])
        val, sim = rt.cache.lookup(s["tenant"], q, f"k{HP.top_k_edges}|r{HP.rrf_k}")
        out = {"qvec": q, "cache_sim": round(sim, 4), "timings": {"cache_ms": _ms(t0)}}
        if val:
            out.update(cache_hit=True, answer=val["answer"], citations=val["citations"], seeds=val["seeds"], groundedness=val["groundedness"],
                       used_edges=val.get("used_edges", []), subgraph={"seeds": val["seeds"], "edges": [], "nodes": val.get("nodes", []), "max_hops": s["max_hops"],
                       "edges_before_prune": 0}, tokens={"baseline_prompt": val["baseline_prompt"], "optimized_prompt": 0, "completion": 0,
                       "reduction_pct": 100.0, "source": "semantic_cache"}, status="ok")
        else:
            out["cache_hit"] = False
        return out

    def resolve(s: State):
        """Canonical entity resolution (MCP terminology) + hybrid RRF entry-point lookup (MCP cosmos-graph)."""
        t0 = time.perf_counter()
        errs, events = [], []
        try:
            ents = rt.mcp["terminology"].call("find_entities", text=s["clean_query"])
            seeds = list(dict.fromkeys(e["entity_id"] for e in ents))
        except Exception as e:
            errs.append(f"{type(e).__name__}:terminology")
            events.append("mcp_timeout")
            seeds = ont.entity_ids(s["clean_query"])
        info = []
        try:
            info = rt.mcp["graph"].call("hybrid_seed_search", query=s["clean_query"], hospital_tenant_id=s["tenant"])
        except Exception as e:
            errs.append(f"{type(e).__name__}:hybrid_seed_search")
            if "Throttle" in str(e) or "RU/s" in str(e):
                events.append("cosmos_throttle")
            else:
                events.append("mcp_timeout")
        for r in info:
            if r["entity_id"] not in seeds:
                seeds.append(r["entity_id"])
        for ev in events:
            rt.sre.record_event(ev)
        return {"seeds": seeds[:8], "seed_info": info, "mcp_errors": errs, "sre_events": events, "timings": {"mcp_ms": _ms(t0)}}

    def retrieve(s: State):
        t0 = time.perf_counter()
        hops = s["max_hops"]
        errs, events = [], []
        sg, err = None, ""
        for attempt in range(2):
            try:
                sg = multi_hop_subgraph_retriever.invoke({"seed_entities": s.get("seeds", []), "max_hops": hops,
                                                          "hospital_tenant_id": s["tenant"], "query": s["clean_query"]})
                chunks = rt.mcp["graph"].call("supporting_chunks", query=s["clean_query"], hospital_tenant_id=s["tenant"], k=3)
                break
            except Exception as e:
                err = f"{type(e).__name__}: {e}"
                errs.append(f"{type(e).__name__}:retrieve")
                if "Throttle" in err or "RU/s" in err:
                    events.append("cosmos_throttle")
                    rt.sre.record_event("cosmos_throttle")
                    hops = 1  # self-healing: shrink the traversal and retry once
                else:
                    events.append("mcp_timeout")
                    rt.sre.record_event("mcp_timeout")
                sg = None
        out = {"mcp_errors": errs, "sre_events": events, "timings": {"graph_traversal_ms": _ms(t0)}}
        if sg is None:
            out.update(error=err, status="error", answer="The knowledge graph is temporarily unavailable. Please retry shortly.")
        else:
            out.update(subgraph=sg, chunks=chunks, max_hops=hops, error="")
        return out

    def synthesize(s: State):
        t0 = time.perf_counter()
        sg, query = s["subgraph"], s["clean_query"]
        events, route, retries = [], s.get("route", "primary"), s.get("retries", 0)
        system = build_system_prompt(s["tenant"], sg["max_hops"], ["Degraded mode: answer extractively."] if s["sre"].get("degraded") else None)
        base_answer, used = extractive_answer(query, sg, s.get("chunks", []))
        answer, model, raw_ground = base_answer, rt.llm.model_for(route), None
        if base_answer != NO_EVIDENCE and not s["sre"].get("degraded"):
            context = "\n".join(compact_line(e) for e in used)
            try:
                try:
                    text = rt.llm.generate(route, system, query, context)
                except chaos.RateLimitError:
                    events.append("llm_429")
                    rt.sre.record_event("llm_429")
                    route = "fallback"  # SRE model routing
                    text = rt.llm.generate(route, system, query, context)
                model = rt.llm.model_for(route)
                if text:  # live LLM answer: keep only verified claim lines
                    ctx = {"edges": sg["edges"], "chunks": s.get("chunks", [])}
                    lines = claim_lines(text)
                    res = [citation_verifier.func(l, ctx) for l in lines]
                    ok_lines = [l for l, r in zip(lines, res) if r["supported"]]
                    raw_ground = (len(ok_lines) / len(lines)) if lines else 0.0
                    answer = ("**Evidence-grounded findings**\n" + "\n".join(ok_lines) + "\n\n" + DISCLAIMER) if ok_lines else base_answer
            except chaos.RateLimitError:
                events.append("llm_429")
                rt.sre.record_event("llm_429")
                route, model = "fallback", rt.llm.model_for("fallback")
            except Exception as e:
                events.append("llm_error")
                model = f"{model}(error:{type(e).__name__})"
        tok = measure(rt.index(s["tenant"]), sg, used, system + query)
        tok["completion"] = count_tokens(answer)
        return {"answer": answer, "used_edges": used, "route": route, "model": model, "tokens": tok, "sre_events": events,
                "claims_raw_groundedness": raw_ground, "timings": {"llm_synthesis_ms": _ms(t0)}}

    def verify(s: State):
        t0 = time.perf_counter()
        ctx = {"edges": s["subgraph"]["edges"], "chunks": s.get("chunks", [])}
        lines = claim_lines(s["answer"])
        results = [citation_verifier.func(l, ctx) for l in lines]
        supported = [r["supported"] for r in results]
        g = (sum(supported) / len(supported)) if supported else None
        if s.get("claims_raw_groundedness") is not None:  # report the LLM's raw (pre-filter) faithfulness
            g = s["claims_raw_groundedness"]
        out = {"groundedness": g, "claims": [{"claim": l[:200], **{k: r[k] for k in ("supported", "score", "reason")}} for l, r in zip(lines, results)],
               "timings": {"verify_ms": _ms(t0)}}
        # drop any unsupported lines from the delivered answer (100 % citation coverage invariant)
        if supported and not all(supported):
            keep = {l for l, ok in zip(lines, supported) if ok}
            out["answer"] = "\n".join(l for l in s["answer"].splitlines() if not l.strip().startswith("- ") or l.strip() in keep)
        return out

    def after_verify(s: State):
        g = s.get("groundedness")
        if (g is not None and g < KPI_TARGETS["groundedness"] and s.get("retries", 0) < 1 and s["max_hops"] < 3
                and not s["sre"].get("degraded")):
            return "widen"
        return "finalize"

    def widen(s: State):  # cyclic edge: retry retrieval with a wider hop radius
        return {"max_hops": s["max_hops"] + 1, "retries": s.get("retries", 0) + 1}

    def finalize(s: State):
        if s.get("cache_hit"):  # cached answers were scrubbed + output-checked before they were stored
            ans, problems = s["answer"], []
        else:
            ans = phi_redaction_scrubber.invoke({"text": s["answer"]})["redacted"]
            problems = rt.guard.inspect_output(ans)
        status = s.get("status") or ("degraded" if s["sre"].get("degraded") else "ok")
        if problems:
            ans, status = REFUSAL_BLOCKED, "blocked"
        cites = sorted({f"{d}|{n}" for d, n in CITE.findall(ans)})
        mentioned = ont.entity_ids(s["clean_query"])
        nodes = {n["id"] if isinstance(n, dict) else n for n in s.get("subgraph", {}).get("nodes", [])}
        recall = (sum(1 for m in mentioned if m in nodes) / len(mentioned)) if mentioned and nodes else None
        out = {"answer": ans, "citations": cites, "output_problems": problems, "status": status, "recall_proxy": recall}
        if status == "ok" and not s.get("cache_hit") and s.get("qvec") is not None and not problems and s.get("tokens"):
            rt.cache.store(s["tenant"], s["qvec"], {"answer": ans, "citations": cites, "seeds": s.get("seeds", []), "groundedness": s.get("groundedness"),
                                                   "baseline_prompt": s["tokens"]["baseline_prompt"], "nodes": s.get("subgraph", {}).get("nodes", [])},
                           f"k{HP.top_k_edges}|r{HP.rrf_k}")
        return out

    def respond_blocked(s: State):
        return {"citations": [], "status": "blocked", "tokens": {"baseline_prompt": 0, "optimized_prompt": 0, "completion": 0, "reduction_pct": 0.0}}

    def observe(s: State):
        """Asynchronous post-execution telemetry node (non-blocking queue -> store)."""
        total = _ms(s["t0"])
        status = s.get("status", "ok")
        sg = s.get("subgraph") or {}
        if s.get("admitted"):
            d = s.get("sre", {})
            rt.sre.release(total, ok=status != "error", probe=d.get("breaker") == "half_open" and not d.get("degraded"))
        tokens = s.get("tokens") or {"baseline_prompt": 0, "optimized_prompt": 0, "completion": 0, "reduction_pct": 0.0}
        trace = {
            "request_id": s["request_id"], "ts": time.time(), "tenant": s["tenant"], "query": s.get("clean_query", ""),
            "status": status, "blocked": bool(s.get("blocked")) or status == "blocked", "guard_category": s.get("guard", {}).get("category"),
            "cache_hit": bool(s.get("cache_hit")), "cache_similarity": s.get("cache_sim"), "total_ms": total,
            "timings": {**(s.get("timings") or {})}, "tokens": tokens, "max_hops": s.get("max_hops"), "retries": s.get("retries", 0),
            "edges_before_prune": sg.get("edges_before_prune"), "edges_after_prune": len(sg.get("edges", [])),
            "model": s.get("model"), "route": s.get("route"), "sre": s.get("sre", {}), "inflight_at_admit": s.get("sre", {}).get("inflight", 0),
            "groundedness": s.get("groundedness"), "recall_proxy": s.get("recall_proxy"), "citations": len(s.get("citations") or []),
            "sre_events": s.get("sre_events", []), "mcp_errors": s.get("mcp_errors", []), "error": s.get("error", ""),
            "output_problems": s.get("output_problems", []),
        }
        rt.observability.emit(trace)
        resp = {
            "request_id": s["request_id"], "answer": s["answer"], "citations": s.get("citations", []), "status": status, "blocked": trace["blocked"],
            "cache_hit": trace["cache_hit"], "groundedness": s.get("groundedness"), "seeds": s.get("seeds", []),
            "max_hops_used": s.get("max_hops"), "latency_ms": total, "timings_ms": trace["timings"], "tokens": tokens,
            "sre": {"breaker": s.get("sre", {}).get("breaker", "closed"), "degraded": s.get("sre", {}).get("degraded", False),
                    "route": s.get("route"), "reasons": s.get("sre", {}).get("reasons", [])},
            "model": s.get("model"), "tenant": s["tenant"],
        }
        return {"response": resp, "new_alerts": [a["id"] for a in rt.sre.alerts if a["ts"] >= s["t0_wall"]] if "t0_wall" in s else []}

    def rca_dispatch(s: State):
        for a in list(rt.sre.alerts):
            if a["ts"] >= s.get("t0_wall", time.time() - 5):
                rt.dispatch_rca(a)
        return {}

    # ------------------------------------------------------------------ edges
    g = StateGraph(State)
    for name, fn in [("guard", guard), ("respond_blocked", respond_blocked), ("sre_gate", sre_gate), ("cache_lookup", cache_lookup),
                     ("resolve_entities", resolve), ("retrieve_subgraph", retrieve), ("synthesize", synthesize), ("verify_citations", verify),
                     ("widen_hops", widen), ("finalize", finalize), ("observe", observe), ("rca_dispatch", rca_dispatch)]:
        g.add_node(name, fn)
    g.add_edge(START, "guard")
    g.add_conditional_edges("guard", lambda s: "blocked" if s["blocked"] else "ok", {"blocked": "respond_blocked", "ok": "sre_gate"})
    g.add_edge("respond_blocked", "observe")
    g.add_edge("sre_gate", "cache_lookup")
    g.add_conditional_edges("cache_lookup", lambda s: "hit" if s.get("cache_hit") else "miss", {"hit": "finalize", "miss": "resolve_entities"})
    g.add_edge("resolve_entities", "retrieve_subgraph")
    g.add_conditional_edges("retrieve_subgraph", lambda s: "error" if s.get("status") == "error" else "ok", {"error": "observe", "ok": "synthesize"})
    g.add_edge("synthesize", "verify_citations")
    g.add_conditional_edges("verify_citations", after_verify, {"widen": "widen_hops", "finalize": "finalize"})
    g.add_edge("widen_hops", "retrieve_subgraph")  # cycle
    g.add_edge("finalize", "observe")
    g.add_conditional_edges("observe", lambda s: "rca" if s.get("new_alerts") else "end", {"rca": "rca_dispatch", "end": END})
    g.add_edge("rca_dispatch", END)
    return g.compile()


# ---------------------------------------------------------------------- RCA subgraph
class RCAState(TypedDict, total=False):
    alert: dict
    triage: str
    result: dict


def build_rca_graph(rt):
    def triage(s: RCAState):
        sev = s["alert"].get("severity", "medium")
        return {"triage": "page" if sev in ("critical", "high") else "ticket"}

    def analyze(s: RCAState):
        return {"result": rt.rca.analyze(s["alert"])}

    def publish(s: RCAState):
        r = s["result"]
        return {"result": {k: v for k, v in r.items() if k != "markdown"} | {"triage": s["triage"]}}

    g = StateGraph(RCAState)
    g.add_node("triage_alert", triage)
    g.add_node("correlate_and_diagnose", analyze)
    g.add_node("publish_report", publish)
    g.add_edge(START, "triage_alert")
    g.add_edge("triage_alert", "correlate_and_diagnose")
    g.add_edge("correlate_and_diagnose", "publish_report")
    g.add_edge("publish_report", END)
    return g.compile()


def run_query(rt, query: str, tenant: str | None = None, max_hops: int | None = None) -> dict:
    tenant = tenant or SETTINGS.default_tenant
    rt.index(tenant)  # raises KeyError for unknown tenants (isolation)
    state = {"request_id": uuid.uuid4().hex[:12], "query": query[:4000], "tenant": tenant,
             "requested_hops": max(1, min(3, int(max_hops or HP.max_hops))), "t0": time.perf_counter(), "t0_wall": time.time(),
             "retries": 0, "timings": {}, "sre_events": [], "mcp_errors": [], "admitted": False, "status": ""}
    state["max_hops"] = state["requested_hops"]
    out = rt.workflow.invoke(state, {"recursion_limit": 40})
    return out["response"]
