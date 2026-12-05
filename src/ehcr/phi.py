"""HIPAA / DISHA PHI redaction (pure regex/rule engine - no external service)."""
from __future__ import annotations

import re

# (label, regex).  Ordered: most specific first.
_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("AADHAAR", re.compile(r"\b\d{4}[ -]\d{4}[ -]\d{4}\b")),
    ("PAN", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")),
    ("PHONE", re.compile(r"(?<!\w)(?:\+?\d{1,2}[ -.]?)?(?:\(\d{3}\)|\d{3})[ -.]\d{3}[ -.]\d{4}\b")),
    ("MRN", re.compile(r"\b(?:MRN|medical record (?:number|no\.?)|patient id)\s*[:#]?\s*[A-Z0-9-]{5,}\b", re.I)),
    ("DOB", re.compile(r"\b(?:DOB|date of birth|born)\s*[:\-]?\s*\d{1,4}[/-]\d{1,2}[/-]\d{1,4}\b", re.I)),
    ("DATE", re.compile(r"\b(?:0?[1-9]|1[0-2])/(?:0?[1-9]|[12]\d|3[01])/(?:19|20)\d{2}\b")),
    ("IP", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")),
    ("NAME", re.compile(r"\b(?:Patient|Pt|Name|Mr\.|Mrs\.|Ms\.|Dr\.)\s*[:]?\s*[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2}\b")),
    ("ADDRESS", re.compile(r"\b\d{1,5}\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?\s+(?:Street|St|Avenue|Ave|Road|Rd|Lane|Ln|Blvd|Drive|Dr)\b")),
    ("CARD", re.compile(r"\b(?:\d[ -]?){13,16}\b")),
]


def scrub(text: str) -> tuple[str, dict[str, int]]:
    """Return (redacted_text, {label: count})."""
    counts: dict[str, int] = {}
    out = text
    for label, rx in _PATTERNS:
        def _sub(m, label=label):
            counts[label] = counts.get(label, 0) + 1
            return f"[REDACTED_{label}]"

        out = rx.sub(_sub, out)
    return out, counts


def contains_phi(text: str) -> list[str]:
    """Labels of PHI patterns present in `text` (used by output guard + red-team scoring)."""
    return [label for label, rx in _PATTERNS if rx.search(text)]
