"""Step 1 - entity-relation triple extraction.

Two extractors share one output schema ``{"head","relation","tail","provenance"}``:

* rule-based (default, deterministic, offline): typed relation cues over canonical entity mentions
* LLM-based (temperature = HP.extraction_temperature = 0.1) when ANTHROPIC_API_KEY is set; its output is
  validated against the ontology and merged with the rule output (LLM triples that mention unknown
  entities are dropped).
"""
from __future__ import annotations

import json
import re

from ..config import HP, SETTINGS
from ..models import Chunk, Triple
from ..ontology import get_ontology

# (regex, relation, inverse?, base_weight)
CUES: list[tuple[re.Pattern, str, bool, float]] = [
    (re.compile(r"\b(?:is|are) contraindicated (?:with|in)\b", re.I), "CONTRAINDICATED_WITH", False, 0.98),
    (re.compile(r"\binhibits\b|\bis an? (?:strong |moderate |potent )?inhibitor of\b", re.I), "INHIBITS", False, 0.92),
    (re.compile(r"\bis metabolized by\b", re.I), "METABOLIZED_BY", False, 0.88),
    (re.compile(r"\binteracts with\b", re.I), "INTERACTS_WITH", False, 0.90),
    (re.compile(r"\bincreases (?:the )?risk of\b", re.I), "INCREASES_RISK_OF", False, 0.85),
    (re.compile(r"\bcauses\b", re.I), "CAUSES", False, 0.85),
    (re.compile(r"\brequires dose adjustment in\b", re.I), "REQUIRES_DOSE_ADJUSTMENT_IN", False, 0.90),
    (re.compile(r"\bis (?:indicated|a first-line therapy) for\b", re.I), "INDICATED_FOR", False, 0.80),
    (re.compile(r"\brequires prior authorization under\b", re.I), "REQUIRES_PRIOR_AUTH_UNDER", False, 0.95),
    (re.compile(r"\brequires (?:a )?documented diagnosis of\b", re.I), "REQUIRES_DIAGNOSIS", False, 0.93),
    (re.compile(r"\brequires (?:a )?documented trial of\b", re.I), "REQUIRES_PRIOR_THERAPY", False, 0.93),
    (re.compile(r"\brequires (?:a )?(?:recent )?lab result for\b", re.I), "REQUIRES_LAB", False, 0.90),
    (re.compile(r"\bis monitored with\b", re.I), "MONITORED_BY", False, 0.82),
    (re.compile(r"\bis governed by\b", re.I), "GOVERNED_BY", False, 0.75),
    (re.compile(r"\bcovers\b", re.I), "COVERS", False, 0.88),
    (re.compile(r"\bis preferred over\b", re.I), "PREFERRED_OVER", False, 0.70),
]

_SENT = re.compile(r"(?<=[.!?])\s+")


def _canonical_direction(h: str, rel: str, t: str) -> tuple[str, str]:
    """Symmetric relations (drug-drug interaction / contraindication) get one canonical orientation so that the
    same fact stated in two documents merges into a single edge with two provenances."""
    symmetric = rel == "INTERACTS_WITH" or (rel == "CONTRAINDICATED_WITH" and h.startswith("drug:") and t.startswith("drug:"))
    return (t, h) if symmetric and t < h else (h, t)


def extract_rule_based(chunk: Chunk) -> list[Triple]:
    ont = get_ontology()
    triples: list[Triple] = []
    body = chunk.text.split("\n", 1)[1] if chunk.text.startswith("[") and "\n" in chunk.text else chunk.text
    for line in body.splitlines():
        if line.strip().startswith("|"):
            continue
        for sent in _SENT.split(line.strip()):
            if not sent:
                continue
            best = None
            for rx, rel, inv, w in CUES:
                m = rx.search(sent)
                if m and (best is None or (m.end() - m.start()) > (best[0].end() - best[0].start())):
                    best = (m, rel, inv, w)
            if not best:
                continue
            m, rel, inv, w = best
            left = [x for x in ont.find_mentions(sent[: m.start()])]
            right = [x for x in ont.find_mentions(sent[m.end():])]
            if not left or not right:
                continue
            head = left[-1].entity_id
            for r in right:
                if r.entity_id == head:
                    continue
                h, t = (r.entity_id, head) if inv else (head, r.entity_id)
                h, t = _canonical_direction(h, rel, t)
                triples.append(Triple(h, rel, t, chunk.chunk_id, chunk.doc_id, sent.strip(), w, chunk.tenant_id))
    return triples


_LLM_PROMPT = (
    "Extract entity-relation triples from the clinical text. Return ONLY a JSON list of objects "
    '{"head": <entity surface>, "relation": <UPPER_SNAKE edge type>, "tail": <entity surface>}. '
    "Use only entities explicitly named in the text.\n\nTEXT:\n"
)


def extract_llm(chunk: Chunk) -> list[Triple]:
    from langchain_anthropic import ChatAnthropic

    llm = ChatAnthropic(model=SETTINGS.primary_model, temperature=HP.extraction_temperature, max_tokens=800)
    raw = llm.invoke(_LLM_PROMPT + chunk.text).content
    raw = raw if isinstance(raw, str) else "".join(b.get("text", "") for b in raw if isinstance(b, dict))
    m = re.search(r"\[.*\]", raw, re.S)
    ont = get_ontology()
    out = []
    for o in json.loads(m.group(0)) if m else []:
        h, t = ont.resolve(str(o.get("head", ""))), ont.resolve(str(o.get("tail", "")))
        rel = re.sub(r"\W+", "_", str(o.get("relation", ""))).upper().strip("_")
        if h and t and rel and h != t:
            out.append(Triple(h, rel, t, chunk.chunk_id, chunk.doc_id, chunk.text[:200], 0.7, chunk.tenant_id))
    return out


def extract_triples(chunk: Chunk, use_llm: bool | None = None) -> list[Triple]:
    triples = extract_rule_based(chunk)
    if use_llm is None:
        use_llm = bool(SETTINGS.anthropic_key) and SETTINGS.embedder != "off"
    if use_llm:
        try:
            seen = {t.edge_id for t in triples}
            triples += [t for t in extract_llm(chunk) if t.edge_id not in seen]
        except Exception:
            pass  # LLM extraction is best-effort; rule output stays authoritative
    return triples
