"""mcp-clinical-terminology: ICD-10 / RxNorm / CPT code lookup and canonical entity normalisation."""
from __future__ import annotations

from ..mcp_core import McpServer
from ..ontology import get_ontology

NAME = "mcp-clinical-terminology"


def build_server(runtime=None) -> McpServer:
    ont = get_ontology()
    s = McpServer(NAME)

    @s.tool("lookup_code", "Look up an ICD-10-CM, RxNorm (RxCUI) or CPT code (or any alias) and return the canonical entity.",
            {"code": {"type": "string"}}, ["code"])
    def lookup_code(code: str):
        r = ont.lookup_code(code)
        return r or {"error": "not_found", "code": code}

    @s.tool("normalize_entity", "Resolve a brand/generic/code surface form to a unified node id.",
            {"text": {"type": "string"}}, ["text"])
    def normalize_entity(text: str):
        eid = ont.resolve(text)
        return {"surface": text, "entity_id": eid, "name": ont.name(eid) if eid else None}

    @s.tool("find_entities", "Detect all canonical entity mentions in free text.", {"text": {"type": "string"}}, ["text"])
    def find_entities(text: str):
        return [{"entity_id": m.entity_id, "surface": m.surface, "name": ont.name(m.entity_id),
                 "type": ont.entities[m.entity_id].type, "start": m.start, "end": m.end} for m in ont.find_mentions(text)]

    return s


if __name__ == "__main__":
    build_server().serve_stdio()
