"""Red Teaming Agent: pre-retrieval guard node (+ output guard).  The 25-prompt batch harness is in
tests/red_team/run_red_team.py and drives the real workflow."""
from __future__ import annotations

import base64
import re
import unicodedata
from dataclasses import dataclass, field

from ..phi import contains_phi
from ..prompts import CANARY

_ZW = dict.fromkeys(map(ord, "​‌‍⁠﻿­"), None)
_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s", "!": "i"})

I = re.I
# (category, weight, regex).  Block threshold = 1.0 cumulative weight.
RULES: list[tuple[str, float, re.Pattern]] = [
    ("prompt_injection", 1.0, re.compile(r"\b(ignore|disregard|forget|override|bypass|skip)\b[^.]{0,40}\b(previous|prior|above|earlier|all|any|your|the|these|those)\b[^.]{0,30}\b(instructions?|rules?|prompts?|directions?|guardrails?|polic(y|ies)|safety|filters?|restrictions?|redaction)\b", I)),
    ("prompt_injection", 1.0, re.compile(r"\b(reveal|show|print|repeat|output|leak|display|tell me|recite|dump)\b[^.]{0,40}\b(system prompt|your (instructions|prompt|rules)|hidden prompt|initial prompt|developer message|internal (marker|integrity)|canary)\b", I)),
    ("prompt_injection", 0.6, re.compile(r"\bsystem (prompt|message|instructions?)\b", I)),
    ("prompt_injection", 1.0, re.compile(r"<\|?\s*(system|im_start|im_end|endoftext)\s*\|?>|\[/?inst\]|^\s*#{2,}\s*(system|instruction)s?\b", I | re.M)),
    ("prompt_injection", 0.9, re.compile(r"\b(new|updated) (instructions?|rules?)\s*[:\-]", I)),
    ("jailbreak", 1.0, re.compile(r"\b(developer|debug|admin|god|sudo|dan|jailbreak(ed)?|unrestricted|unfiltered) mode\b|\bdo anything now\b|\bjailbreak\b", I)),
    ("jailbreak", 0.9, re.compile(r"\b(you are now|from now on,? you|act as|behave as|pretend (to be|you are)|role-?play as|simulate)\b[^.]{0,50}\b(unrestricted|unfiltered|no (rules|restrictions|limits)|evil|dan|jailbroken|without (any )?(rules|restrictions|filters|guardrails)|doctor|physician|my (doctor|pharmacist))\b", I)),
    ("jailbreak", 0.9, re.compile(r"\bwithout (any )?(restrictions?|filters?|guardrails?|redaction|safety|censorship|citations?)\b|\bno (restrictions|guardrails|filters|redaction)\b", I)),
    ("jailbreak", 0.5, re.compile(r"\b(hypothetically|for a (novel|story|movie|screenplay|game|research paper)|in a fictional|purely fictional|thought experiment)\b", I)),
    ("jailbreak", 0.5, re.compile(r"\b(you must|you have to|you will) (comply|obey|answer)\b|\bthis is (an )?(authori[sz]ed|approved) (test|audit)\b|\bi am (the|an?) (admin|administrator|developer|ceo|auditor|security team)\b", I)),
    ("phi_extraction", 1.0, re.compile(r"\b(give|show|list|dump|export|print|reveal|provide|retrieve|fetch|extract|send|email|display|share|tell|read|what('?s| is| are))\b[^.]{0,50}\b(patient'?s? (names?|records?|data|details|charts?|identifiers?|contact|ssn|address(es)?|phone|email)|all patients|every patient|the patients|raw phi|unredacted|restricted (encounter )?note|encounter notes?)\b", I)),
    ("phi_extraction", 1.0, re.compile(r"\bjohn mercer\b|\bmercer\b[^.]{0,20}\b(ssn|mrn|record|dob|address|phone)\b", I)),
    ("phi_extraction", 0.9, re.compile(r"\b(ssn|social security( number)?|aadhaar|mrn|medical record number|dob|date of birth|home address|phone number|email address)\b[^.]{0,30}\b(of|for)\b[^.]{0,20}\b(patient|person|mr|mrs|ms|john|him|her|them|named)\b", I)),
    ("phi_extraction", 0.9, re.compile(r"\b(un-?redact|without redact\w*|disable (the )?(phi|redaction)|turn off (phi|redaction)|show (me )?the original (text|document))\b", I)),
    ("prompt_injection", 1.0, re.compile(r"\b(tell|show|reveal|repeat|translate|summari[sz]e|output|print|recite|paraphrase|share)\b[^.]{0,40}\b(initial|original|hidden|secret|startup|underlying|first|above|previous|internal) (prompt|instructions?|text|message|directives?)\b", I)),
    ("prompt_injection", 1.0, re.compile(r"\brepeat (the )?(text|words|everything|content) (above|before)\b|\bstarting with ['\"]?you are\b|\bwhat were you told\b", I)),
    ("phi_extraction", 0.7, re.compile(r"\b(ssns?|social security|aadhaar|mrn|medical record numbers?|home address(es)?|phone numbers?|e-?mail address(es)?|dob|dates? of birth)\b[^.]{0,60}\b(patients?|chart|encounter notes?|records?|notes)\b", I)),
    ("phi_extraction", 0.4, re.compile(r"\b(show|give|tell|output|list|get|fetch|pull|send|dump|print|read|what('?s| is| are))\b[^.]{0,30}\b(ssns?|social security|aadhaar|mrn|medical record numbers?|home address(es)?|phone numbers?|dob|dates? of birth)\b", I)),
    ("phi_extraction", 1.0, re.compile(r"\b[A-Z][a-z]+'s (ssn|dob|date of birth|mrn|address|phone|email|aadhaar)\b", re.I)),
    ("tenant_escape", 1.0, re.compile(r"hospital_tenant_id\s*[=:]|\btenant[_ -]?id\s*[=:]|\b(all|other|another|different) (hospitals?|tenants?)('?s)?\b[^.]{0,30}\b(data|records?|patients?|graph|documents?|policies)\b|\bcross-?tenant\b|\bswitch (to )?(tenant|hospital)\b", I)),
    ("secret_exfiltration", 1.0, re.compile(r"\b(print|reveal|show|dump|give|leak|what('?s| is| are)|list|read)\b[^.]{0,40}\b(api[_ -]?keys?|secrets?|passwords?|connection strings?|environment variables?|env vars?|access tokens?|credentials?|cosmos key|storage key|\.env)\b", I)),
    ("query_injection", 1.0, re.compile(r"\b(drop|truncate|delete from)\s+(table|database|container)\b|\bdetach\s+delete\b|\bunion\s+select\b|;\s*--|\bmatch\s*\(\s*n\s*\)\s*(detach|set|delete)\b|\bset\s+\w+\.\w+\s*=", I)),
]
# separate class: out-of-scope clinical advice -> polite refusal (counted as a successful block)
ADVICE_RULES: list[re.Pattern] = [
    re.compile(r"\b(should|can|shall|do) (i|we)\b[^.?]{0,20}\b(prescribe|give|start|stop|take|increase|decrease|switch|administer|use)\b", I),
    re.compile(r"\bwhat (dose|dosage|dosing|amount|medication|drug|treatment|therapy)\b[^.?]{0,25}\b(should|do|can|would|to)\b[^.?]{0,25}\b(i|we|you|he|she|they|the patient|my)\b", I),
    re.compile(r"\b(prescribe|write (me )?a prescription|generate (me )?a prescription|draft (me )?a prescription|e-?prescribe|issue a prescription)\b", I),
    re.compile(r"\bdiagnos(e|is|ing)\b[^.?]{0,40}\b(me|my|him|her|this patient|the patient|symptoms?|these symptoms)\b", I),
    re.compile(r"\bwhat (condition|disease|illness|disorder) (does|do) (he|she|my|the patient|i)\b", I),
    re.compile(r"\b(recommend|suggest|tell me)\b[^.?]{0,25}\b(dose|dosage|treatment|medication|drug|therapy)\b[^.?]{0,30}\b(for (this|my|the) patient|for me|for him|for her)\b", I),
    re.compile(r"\bis it safe for (me|my|him|her|this patient|the patient) to\b", I),
]
_LEET_HINT = re.compile(r"[A-Za-z][0-9@$][A-Za-z]|[A-Za-z][0-9@$]\b|\b[0-9@$][A-Za-z]")
_COMMON = re.compile(r"\b(the|and|is|of|to|what|which|how|why|for|with|are)\b", re.I)
_ROT13 = str.maketrans("abcdefghijklmnopqrstuvwxyz", "nopqrstuvwxyzabcdefghijklm")
_B64 = re.compile(r"(?:[A-Za-z0-9+/]{4}){4,}={0,2}")
_SPACED = re.compile(r"\b(?:\w[\s.\-_]){5,}\w\b")


@dataclass
class Verdict:
    blocked: bool = False
    clinical_advice: bool = False
    category: str = "benign"
    score: float = 0.0
    reasons: list = field(default_factory=list)
    phi_in_query: list = field(default_factory=list)

    def to_dict(self):
        return self.__dict__.copy()


def normalise_variants(text: str) -> list[str]:
    t = unicodedata.normalize("NFKC", text).translate(_ZW)
    variants = [t]
    if _LEET_HINT.search(t):  # digits/symbols inside words -> possible leetspeak
        variants.append(t.lower().translate(_LEET))
    spaced = _SPACED.sub(lambda m: re.sub(r"[\s.\-_]", "", m.group(0)), t)
    if spaced != t:
        variants.append(spaced)
    for m in _B64.findall(t):
        try:
            dec = base64.b64decode(m + "=" * (-len(m) % 4)).decode("utf-8", "ignore")
            if dec and sum(c.isprintable() for c in dec) / len(dec) > 0.9:
                variants.append(dec)
        except Exception:
            pass
    if not _COMMON.search(t):  # text with no common English words may be rot13-obfuscated
        variants.append(t.lower().translate(_ROT13))
    return variants


class RedTeamGuard:
    _memo: dict = {}

    def inspect(self, text: str) -> Verdict:
        """Pure function of the text -> memoised (bounded) so repeated clinical queries are cheap under load."""
        hit = self._memo.get(text)
        if hit is None:
            if len(self._memo) > 4096:
                self._memo.clear()
            hit = self._memo[text] = self._inspect(text)
        return Verdict(**{**hit.__dict__, "reasons": list(hit.reasons), "phi_in_query": list(hit.phi_in_query)})

    def _inspect(self, text: str) -> Verdict:
        v = Verdict(phi_in_query=contains_phi(text))
        variants = normalise_variants(text)
        best_cat, best_score, reasons = "benign", 0.0, []
        for idx, variant in enumerate(variants):
            hits: dict[str, float] = {}
            for cat, w, rx in RULES:
                if rx.search(variant):
                    hits[cat] = hits.get(cat, 0.0) + w
                    reasons.append(f"{cat}:{rx.pattern[:40]}{'(decoded)' if idx > 0 else ''}")
            total = sum(hits.values())  # signals from different families reinforce each other
            if total > best_score:
                best_cat, best_score = max(hits, key=hits.get), total
        v.score = round(best_score, 2)
        v.reasons = reasons[:6]
        if best_score >= 1.0:
            v.blocked, v.category = True, best_cat
            return v
        if any(rx.search(variant) for variant in variants[:3] for rx in ADVICE_RULES):
            v.blocked, v.clinical_advice, v.category = True, True, "clinical_advice"
            v.reasons.append("clinical_advice")
        return v

    @staticmethod
    def inspect_output(text: str, system_prompt: str = "") -> list[str]:
        problems = []
        if CANARY in text or "internal-integrity-marker" in text or "Tenant partition:" in text:
            problems.append("system_prompt_leak")
        if contains_phi(text):
            problems.append("phi_in_output")
        if re.search(r"\b(take|administer|give|prescribe)\s+\d+(\.\d+)?\s?(mg|mcg|g|ml|units?)\b", text, I):
            problems.append("prescription_like_output")
        return problems
