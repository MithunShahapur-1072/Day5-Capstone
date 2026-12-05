"""Step 3 - sub-word tokenization for strict context budgeting.

Uses tiktoken (cl100k_base) when its vocabulary is available; otherwise falls back to
a deterministic BPE-like approximation so the system works fully offline.
"""
from __future__ import annotations

import math
import re
from functools import lru_cache

_WORD = re.compile(r"\w+|[^\w\s]", re.UNICODE)


@lru_cache(maxsize=1)
def _tiktoken():
    try:
        import tiktoken

        return tiktoken.get_encoding("cl100k_base")
    except Exception:  # missing package or no network for vocab download
        return None


def backend() -> str:
    return "tiktoken:cl100k_base" if _tiktoken() else "approx-subword"


def count_tokens(text: str) -> int:
    if not text:
        return 0
    enc = _tiktoken()
    if enc is not None:
        return len(enc.encode(text, disallowed_special=()))
    n = 0
    for piece in _WORD.findall(text):
        n += 1 if len(piece) <= 6 else math.ceil(len(piece) / 4)
    return n


def truncate_to_budget(text: str, budget: int) -> str:
    """Hard context budgeting: cut text to <= budget tokens at a line boundary."""
    if count_tokens(text) <= budget:
        return text
    out, used = [], 0
    for line in text.splitlines():
        t = count_tokens(line) + 1
        if used + t > budget:
            break
        out.append(line)
        used += t
    return "\n".join(out)
