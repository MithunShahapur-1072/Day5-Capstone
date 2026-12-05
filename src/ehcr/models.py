from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field


def edge_id(head: str, relation: str, tail: str) -> str:
    return "E-" + hashlib.sha1(f"{head}|{relation}|{tail}".encode()).hexdigest()[:8]


@dataclass
class Document:
    doc_id: str
    text: str
    source_uri: str = ""
    tenant_id: str = ""


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    section: str
    text: str
    n_tokens: int
    entity_ids: list[str] = field(default_factory=list)  # chunk -> entities
    tenant_id: str = ""

    def to_dict(self):
        return asdict(self)


@dataclass
class Triple:
    """Spec Step 1 schema: {"head","relation","tail","provenance"} (+ audit fields)."""

    head: str
    relation: str
    tail: str
    provenance: str  # chunk id
    doc_id: str
    evidence: str  # source sentence
    weight: float = 0.8
    tenant_id: str = ""

    @property
    def edge_id(self) -> str:
        return edge_id(self.head, self.relation, self.tail)

    def spec_json(self) -> dict:
        return {"head": self.head, "relation": self.relation, "tail": self.tail, "provenance": self.provenance}

    def to_dict(self):
        d = asdict(self)
        d["edge_id"] = self.edge_id
        return d


@dataclass
class Edge:
    """Merged (de-duplicated) typed edge of the property graph."""

    edge_id: str
    head: str
    relation: str
    tail: str
    weight: float
    support: int = 1
    provenance: list = field(default_factory=list)  # [{"doc_id","chunk_id","evidence"}]

    def to_dict(self):
        return asdict(self)
