"""Citation verification: is a claim supported by the cited graph edges / chunks?"""
from __future__ import annotations

import re

from .ontology import get_ontology
from .relations import REL_PHRASE

CITE = re.compile(r"\[Source:\s*([^|\]]+?)\s*\|\s*([^\]]+?)\s*\]")
_TOK = re.compile(r"[a-z0-9]+")
_STOP = set("a an the of to in for and or is are be by with on at as it this that chain via then which".split())


def _tokens(s: str) -> set[str]:
    return {t[:5] for t in _TOK.findall(s.lower()) if t not in _STOP and len(t) > 1}


def strip_citations(claim: str) -> str:
    return CITE.sub("", claim).strip(" -*\t")


def verify_claim(claim: str, ctx: dict) -> dict:
    """ctx = {"edges": [edge dict...], "chunks": [{chunk_id, doc_id, text, entity_ids?}...]}"""
    ont = get_ontology()
    cites = CITE.findall(claim)
    if not cites:
        return {"supported": False, "score": 0.0, "reason": "missing_citation", "citations": []}
    edges = {e["edge_id"]: e for e in ctx.get("edges", [])}
    chunks = {c["chunk_id"]: c for c in ctx.get("chunks", [])}
    allowed_entities: set[str] = set()
    support_text: list[str] = []
    valid = []
    for doc, node in cites:
        if node in edges:
            e = edges[node]
            docs = {p["doc_id"] for p in e.get("provenance", [])}
            if doc not in docs:
                return {"supported": False, "score": 0.0, "reason": f"doc_mismatch:{doc}|{node}", "citations": valid}
            allowed_entities |= {e["head"], e["tail"]}
            support_text.append(f"{ont.name(e['head'])} {REL_PHRASE.get(e['relation'], e['relation'])} {ont.name(e['tail'])}")
            support_text += [p.get("evidence", "") for p in e.get("provenance", [])]
            valid.append(node)
        elif node in chunks:
            c = chunks[node]
            if c["doc_id"] != doc:
                return {"supported": False, "score": 0.0, "reason": f"doc_mismatch:{doc}|{node}", "citations": valid}
            allowed_entities |= set(ont.entity_ids(c["text"]))
            support_text.append(c["text"])
            valid.append(node)
        else:
            return {"supported": False, "score": 0.0, "reason": f"unknown_citation:{node}", "citations": valid}
    text = strip_citations(CITE.sub("", claim))
    unsupported = [x for x in ont.entity_ids(text) if x not in allowed_entities]
    if unsupported:
        return {"supported": False, "score": 0.0, "reason": f"entity_not_in_cited_evidence:{unsupported}", "citations": valid}
    ct = _tokens(text)
    st = _tokens(" ".join(support_text))
    ratio = len(ct & st) / len(ct) if ct else 1.0
    return {"supported": ratio >= 0.6, "score": round(ratio, 3), "reason": "ok" if ratio >= 0.6 else "low_lexical_support", "citations": valid}
