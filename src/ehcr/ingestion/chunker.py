"""Step 2 - entity-aware semantic chunking.

* 500-token segments with 50-token overlap (configurable hyperparameters)
* section headers are preserved and prepended to every chunk of the section
* markdown tables (dosage / contraindication tables) are atomic: never split
* a sentence is never split, and sentences that open with an anaphor ("This", "It", "These") stay
  glued to their antecedent
* each chunk stores the canonical entity IDs it mentions (chunk -> entity); the graph store keeps the
  reverse pointers (entity -> chunks), giving bi-directional links.
"""
from __future__ import annotations

import re

from ..config import HP
from ..models import Chunk, Document
from ..ontology import get_ontology
from ..tokenization import count_tokens

_HEADER = re.compile(r"^(#{1,6})\s+(.*)$", re.M)
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\[(])")
_ANAPHOR = re.compile(r"^(This|These|It|They|Its|Such|However|Therefore)\b")


def _sections(text: str):
    path: list[str] = []
    buf: list[str] = []
    for line in text.splitlines():
        m = _HEADER.match(line)
        if m:
            if any(b.strip() for b in buf):
                yield " > ".join(path), buf
            level = len(m.group(1))
            path = path[: level - 1] + [m.group(2).strip()]
            buf = []
        else:
            buf.append(line)
    if any(b.strip() for b in buf):
        yield " > ".join(path), buf


def _units(lines: list[str]) -> list[str]:
    """Atomic units: whole table blocks, otherwise sentences."""
    units: list[str] = []
    table: list[str] = []
    para: list[str] = []

    def flush_para():
        if para:
            for s in _SENT.split(" ".join(x.strip() for x in para)):
                s = s.strip()
                if not s:
                    continue
                if units and _ANAPHOR.match(s) and not units[-1].startswith("|"):
                    units[-1] += " " + s
                else:
                    units.append(s)
            para.clear()

    def flush_table():
        if table:
            units.append("\n".join(table))
            table.clear()

    for line in lines:
        if line.strip().startswith("|"):
            flush_para()
            table.append(line.strip())
        elif not line.strip():
            flush_para()
            flush_table()
        else:
            flush_table()
            # one sentence/bullet per physical line keeps clinical statements intact
            flush_para()
            para.append(line)
            flush_para()
    flush_para()
    flush_table()
    return units


def chunk_document(doc: Document, chunk_size: int | None = None, overlap: int | None = None) -> list[Chunk]:
    size = chunk_size or HP.chunk_size
    ov = HP.chunk_overlap if overlap is None else overlap
    ont = get_ontology()
    chunks: list[Chunk] = []
    n = 0
    for section, lines in _sections(doc.text) if _HEADER.search(doc.text) else [("", doc.text.splitlines())]:
        header = f"[{section}]\n" if section else ""
        hdr_tokens = count_tokens(header)
        units = _units(lines)
        cur: list[str] = []
        cur_tok = hdr_tokens
        i = 0
        while i < len(units):
            u = units[i]
            ut = count_tokens(u) + 1
            if cur and cur_tok + ut > size:
                chunks.append(_mk(doc, n, section, header, cur, ont))
                n += 1
                # overlap: carry trailing units totalling <= `ov` tokens
                carry, ct = [], 0
                for prev in reversed(cur):
                    pt = count_tokens(prev) + 1
                    if ct + pt > ov or prev.startswith("|"):
                        break
                    carry.insert(0, prev)
                    ct += pt
                cur, cur_tok = carry, hdr_tokens + ct
                continue  # re-evaluate current unit against the fresh chunk
            cur.append(u)
            cur_tok += ut
            i += 1
        if cur:
            chunks.append(_mk(doc, n, section, header, cur, ont))
            n += 1
    for c in chunks:
        c.tenant_id = doc.tenant_id
    return chunks


def _mk(doc, n, section, header, units, ont) -> Chunk:
    body = "\n".join(units)
    text = header + body
    return Chunk(
        chunk_id=f"{doc.doc_id}#c{n:03d}",
        doc_id=doc.doc_id,
        section=section,
        text=text,
        n_tokens=count_tokens(text),
        entity_ids=ont.entity_ids(body),
    )
