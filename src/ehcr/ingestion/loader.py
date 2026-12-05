"""Step 1 - data formats: clinical PDFs, DOCX SOPs, FHIR/JSON, markdown/text.

Source is Azure Blob Storage when configured (EHCR_INGEST_FROM_BLOB=1) else the local corpus dir.
"""
from __future__ import annotations

import io
import json
import logging
from pathlib import Path

from ..config import SETTINGS
from ..models import Document

log = logging.getLogger("ehcr.ingest")

_REL_PHRASE = {
    "interacts_with": "interacts with",
    "contraindicated_with": "is contraindicated with",
    "contraindicated": "is contraindicated with",
}


def parse_fhir(raw: str) -> str:
    """Render FHIR MedicationKnowledge resources as controlled-vocabulary sentences."""
    data = json.loads(raw)
    resources = [e.get("resource", e) for e in data.get("entry", [])] if data.get("resourceType") == "Bundle" else [data]
    lines: list[str] = []
    for r in resources:
        if r.get("resourceType") != "MedicationKnowledge":
            continue
        name = (r.get("code") or {}).get("text") or r.get("id", "unknown")
        lines.append(f"## MedicationKnowledge {name}")
        for rel in r.get("relatedMedicationKnowledge", []):
            phrase = _REL_PHRASE.get((rel.get("type") or {}).get("text", ""), None)
            for ref in rel.get("reference", []):
                if phrase and ref.get("display"):
                    lines.append(f"{name} {phrase} {ref['display']}.")
        for mp in r.get("monitoringProgram", []):
            if mp.get("name"):
                lines.append(f"{name} is monitored with {mp['name']}.")
        for ind in r.get("indication", []):
            lines.append(f"{name} is indicated for {ind}.")
    return "\n".join(lines)


def parse_bytes(name: str, data: bytes) -> str:
    ext = Path(name).suffix.lower()
    if ext == ".pdf":
        from pypdf import PdfReader

        return "\n".join((p.extract_text() or "") for p in PdfReader(io.BytesIO(data)).pages)
    if ext == ".docx":
        import docx

        d = docx.Document(io.BytesIO(data))
        out = []
        for p in d.paragraphs:
            style = (p.style.name or "") if p.style is not None else ""
            out.append(("## " + p.text) if style.startswith("Heading") and p.text else p.text)
        for t in d.tables:
            for row in t.rows:
                out.append("| " + " | ".join(c.text.strip() for c in row.cells) + " |")
        return "\n".join(out)
    text = data.decode("utf-8", errors="replace")
    if ext == ".json":
        return parse_fhir(text)
    return text


def load_local(corpus_dir: Path | None = None) -> list[Document]:
    root = Path(corpus_dir or SETTINGS.corpus_dir)
    docs = []
    for p in sorted(root.glob("*")):
        if p.suffix.lower() in {".md", ".txt", ".pdf", ".docx", ".json"}:
            docs.append(Document(p.stem, parse_bytes(p.name, p.read_bytes()), f"file://{p}"))
    return docs


def load_blob() -> list[Document]:
    from azure.storage.blob import BlobServiceClient

    svc = BlobServiceClient.from_connection_string(SETTINGS.blob_conn)
    cont = svc.get_container_client(SETTINGS.blob_container)
    docs = []
    for b in cont.list_blobs():
        if Path(b.name).suffix.lower() in {".md", ".txt", ".pdf", ".docx", ".json"}:
            data = cont.download_blob(b.name).readall()
            docs.append(Document(Path(b.name).stem, parse_bytes(b.name, data), f"blob://{SETTINGS.blob_container}/{b.name}"))
    return docs


def load_documents() -> list[Document]:
    if SETTINGS.blob_ingest and SETTINGS.blob_conn:
        try:
            docs = load_blob()
            if docs:
                return docs
        except Exception as e:
            log.warning("blob ingest failed (%s); falling back to local corpus", e)
    return load_local()
