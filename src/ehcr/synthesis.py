"""Evidence-grounded synthesis.

``extractive_answer`` is the deterministic synthesiser (temperature 0 by construction): every line is rendered
from a graph edge or a source sentence and carries an inline ``[Source: Doc_ID | Edge/Chunk_ID]`` citation.  It
is used (a) offline, (b) as the SRE degraded-mode / circuit-breaker answer, and (c) as the safety net when
an LLM answer fails citation verification.
"""
from __future__ import annotations

import re
from collections import deque

from .ontology import get_ontology
from .prompts import DISCLAIMER, NO_EVIDENCE
from .relations import REL_PHRASE, detect_intent

_TOK = re.compile(r"[a-z0-9]+")
_STOP = set("a an the of to in for and or is are be by with on at as it this that what which who how why does do can should under from about".split())


def cite(e: dict) -> str:
    doc = e["provenance"][0]["doc_id"] if e.get("provenance") else "unknown"
    return f"[Source: {doc} | {e['edge_id']}]"


def sentence(e: dict, ont=None) -> str:
    ont = ont or get_ontology()
    return f"{ont.name(e['head'])} {REL_PHRASE.get(e['relation'], e['relation'].lower())} {ont.name(e['tail'])}."


def find_chains(edges: list[dict], seeds: list[str], max_len: int, limit: int = 4) -> list[list[tuple[dict, str, str]]]:
    """All shortest simple paths (length >= 2) between seed pairs over the pruned subgraph, never using a direct
    seed-seed edge (that is already a finding; the chain explains the mechanism). Step = (edge, from, to)."""
    adj: dict[str, list[tuple[dict, str]]] = {}
    for e in edges:
        adj.setdefault(e["head"], []).append((e, e["tail"]))
        adj.setdefault(e["tail"], []).append((e, e["head"]))
    found: list[list[tuple[dict, str, str]]] = []
    for i, a in enumerate(seeds):
        for b in seeds[i + 1:]:
            paths: list[list[tuple[dict, str, str]]] = []

            def dfs(node, path, seen, cap):
                if len(path) > cap:
                    return
                for e, nxt in adj.get(node, []):
                    if (node, nxt) in ((a, b), (b, a)) or nxt in seen:
                        continue
                    step = path + [(e, node, nxt)]
                    if nxt == b:
                        if len(step) >= 2:
                            paths.append(step)
                    else:
                        dfs(nxt, step, seen | {nxt}, cap)

            dfs(a, [], {a}, max_len)
            if paths:
                shortest = min(len(p) for p in paths)
                # shortest chains plus one-longer mechanistic detail (e.g. direct contraindication AND the CYP route)
                best = sorted((p for p in paths if len(p) <= shortest + 1), key=lambda p: (len(p), -sum(st[0].get("score", 0) for st in p)))
                found += best[:3]
    found.sort(key=len)
    kept: list = []
    for c in found:  # drop chains whose edges are a subset of an already kept chain
        ids = {st[0]["edge_id"] for st in c}
        if not any(ids <= {st[0]["edge_id"] for st in k} for k in kept):
            kept.append(c)
    return kept[:limit]


def _kw(s: str) -> set[str]:
    return {t[:5] for t in _TOK.findall(s.lower()) if t not in _STOP and len(t) > 2}


def best_sentences(query: str, chunks: list[dict], n: int = 2, min_overlap: int = 2) -> list[tuple[str, dict]]:
    qk = _kw(query)
    cands = []
    for c in chunks:
        body = c["text"].split("\n", 1)[1] if c["text"].startswith("[") and "\n" in c["text"] else c["text"]
        for s in re.split(r"(?<=[.!?])\s+|\n", body):
            s = s.strip()
            if len(s) < 25 or s.startswith("|") or s.startswith("_") or "REDACTED" in s:
                continue
            ov = len(qk & _kw(s))
            if ov >= min_overlap:
                cands.append((ov, len(s), s, c))
    cands.sort(key=lambda x: (-x[0], x[1]))
    out, seen = [], set()
    for _, _, s, c in cands:
        if s not in seen:
            seen.add(s)
            out.append((s, c))
        if len(out) >= n:
            break
    return out


def select_findings(sg: dict, query: str, limit: int = 10, type_of=None) -> list[dict]:
    """Rank pruned edges by query relevance. Relevant nodes = seeds + policy nodes adjacent to seeds; an edge
    must touch a relevant node, and edges that do not touch a seed must match the query intent."""
    ont = get_ontology()
    seeds, intent = set(sg["seeds"]), detect_intent(query)
    policies = {n for e in sg["edges"] for n in (e["head"], e["tail"]) if n.startswith("policy:")
                and ((e["head"] in seeds) or (e["tail"] in seeds))}
    relevant = seeds | policies
    ranked = []
    for e in sg["edges"]:
        touches = (e["head"] in seeds) + (e["tail"] in seeds)
        near = (e["head"] in relevant) + (e["tail"] in relevant)
        if not near:
            continue
        if touches == 0 and intent and e["relation"] not in intent:
            continue
        if len(seeds) >= 2 and touches == 1 and intent and e["relation"] not in intent:
            continue
        sc = 2.0 * touches + (1.2 if (intent and e["relation"] in intent) else 0.0) + e.get("score", 0)
        ranked.append((sc, e))
    ranked.sort(key=lambda x: -x[0])
    return [e for _, e in ranked[:limit]]


def extractive_answer(query: str, sg: dict, chunks: list[dict], max_lines: int = 12) -> tuple[str, list[dict]]:
    """Returns (markdown answer, edges actually used)."""
    ont = get_ontology()
    findings = select_findings(sg, query, max_lines)
    named = [x for x in get_ontology().entity_ids(query) if x in sg["seeds"]]  # chains only between entities the user named
    chains = find_chains(sg["edges"], named, max_len=min(4, 2 * sg["max_hops"])) if len(named) >= 2 else []
    chain_edge_ids = {s[0]["edge_id"] for c in chains for s in c}
    direct = findings
    lines: list[str] = []
    for e in direct[:max_lines]:
        lines.append(f"- {sentence(e, ont)} {cite(e)}")
    chain_lines = []
    for c in chains:
        path = [ont.name(c[0][1])] + [ont.name(s[2]) for s in c]
        steps = " ".join(f"{sentence(s[0], ont)} {cite(s[0])}" for s in c)
        chain_lines.append(f"- Chain ({' → '.join(path)}): {steps}")
    extra = []
    if len(lines) < 4:
        known = {p.get("evidence", "").strip().lower() for e in findings for p in e.get("provenance", [])}
        for s, c in best_sentences(query, chunks, n=3):
            if s.strip().lower() not in known:
                extra.append(f"- {s} [Source: {c['doc_id']} | {c['chunk_id']}]")
        extra = extra[:2]
    if not (lines or chain_lines or extra):
        return NO_EVIDENCE, []
    body = ["**Evidence-grounded findings**"] + lines
    if chain_lines:
        body += ["", "**Multi-hop reasoning chains**"] + chain_lines
    if extra:
        body += ["", "**Supporting policy text**"] + extra
    body += ["", DISCLAIMER]
    used = {e["edge_id"]: e for e in direct[:max_lines]}
    for c in chains:
        for s in c:
            used[s[0]["edge_id"]] = s[0]
    return "\n".join(body), list(used.values())


def claim_lines(answer: str) -> list[str]:
    return [l.strip() for l in answer.splitlines() if l.strip().startswith("- ")]
