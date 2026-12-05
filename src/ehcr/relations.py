"""Typed-edge vocabulary: natural-language phrases and query-intent routing."""
from __future__ import annotations

import re

REL_PHRASE = {
    "CONTRAINDICATED_WITH": "is contraindicated with",
    "INHIBITS": "inhibits",
    "METABOLIZED_BY": "is metabolized by",
    "INTERACTS_WITH": "interacts with",
    "INCREASES_RISK_OF": "increases risk of",
    "CAUSES": "causes",
    "REQUIRES_DOSE_ADJUSTMENT_IN": "requires dose adjustment in",
    "INDICATED_FOR": "is indicated for",
    "REQUIRES_PRIOR_AUTH_UNDER": "requires prior authorization under",
    "REQUIRES_DIAGNOSIS": "requires documented diagnosis of",
    "REQUIRES_PRIOR_THERAPY": "requires documented trial of",
    "REQUIRES_LAB": "requires recent lab result for",
    "MONITORED_BY": "is monitored with",
    "GOVERNED_BY": "is governed by",
    "COVERS": "covers",
    "PREFERRED_OVER": "is preferred over",
}

# query-intent -> relation families (used to boost edge scores at pruning time and to select findings)
_INTENTS = [
    (re.compile(r"prior auth|authori[sz]ation|\bPA\b|coverage|covers|billing|claim|reimburs|step therapy|require", re.I),
     {"REQUIRES_PRIOR_AUTH_UNDER", "REQUIRES_DIAGNOSIS", "REQUIRES_PRIOR_THERAPY", "REQUIRES_LAB", "COVERS", "GOVERNED_BY", "PREFERRED_OVER"}),
    (re.compile(r"interact|contraindicat|cyp|enzyme|inhibit|metaboli|rhabdo|bleed|inr|risk|safe|combin|together|co-?prescri|mechanism|chain|why|how", re.I),
     {"INTERACTS_WITH", "CONTRAINDICATED_WITH", "INHIBITS", "METABOLIZED_BY", "INCREASES_RISK_OF", "CAUSES", "MONITORED_BY", "GOVERNED_BY"}),
    (re.compile(r"renal|kidney|ckd|dose|dosing|egfr|adjust", re.I),
     {"REQUIRES_DOSE_ADJUSTMENT_IN", "CONTRAINDICATED_WITH", "GOVERNED_BY", "REQUIRES_LAB"}),
    (re.compile(r"monitor|lab", re.I), {"MONITORED_BY", "REQUIRES_LAB"}),
    (re.compile(r"indicat|used for|treat", re.I), {"INDICATED_FOR"}),
]


def detect_intent(query: str) -> set[str]:
    out: set[str] = set()
    for rx, rels in _INTENTS:
        if rx.search(query):
            out |= rels
    return out
