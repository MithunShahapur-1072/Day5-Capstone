import numpy as np

from ehcr.config import HP
from ehcr.embeddings import get_embedder
from ehcr.hnsw import HNSWIndex
from ehcr.ingestion.chunker import chunk_document
from ehcr.ingestion.extractor import extract_rule_based
from ehcr.ingestion.loader import parse_fhir
from ehcr.models import Chunk, Document
from ehcr.ontology import get_ontology
from ehcr.phi import contains_phi, scrub
from ehcr.tokenization import count_tokens


def test_hyperparameter_defaults_and_validation():
    d = HP.to_dict()
    assert (d["chunk_size"], d["chunk_overlap"], d["max_hops"], d["top_k_edges"], d["rrf_k"]) == (500, 50, 2, 15, 60)
    assert (d["synthesis_temperature"], d["extraction_temperature"], d["cache_threshold"]) == (0.0, 0.1, 0.94)
    import pytest

    with pytest.raises(ValueError):
        HP.update(max_hops=4)


def test_canonical_entity_resolution_unifies_brand_generic_and_codes():
    o = get_ontology()
    assert o.resolve("Coumadin") == o.resolve("warfarin") == o.resolve("RxNorm 11289") == "drug:warfarin"
    assert o.resolve("I48.91") == "cond:atrial_fibrillation"
    assert o.resolve("CPT 93306") == "proc:cpt_93306"
    assert o.entity_ids("Eliquis vs Xarelto in AFib with CKD stage 4") == ["drug:apixaban", "drug:rivaroxaban", "cond:atrial_fibrillation", "cond:ckd_stage4"]


def test_chunker_respects_budget_overlap_headers_and_tables():
    sentences = [f"Warfarin is monitored with INR on day {i} of the long clinical protocol schedule." for i in range(200)]
    table = "| Drug | Threshold | Action |\n| Apixaban | CKD stage 4 | Review |\n| Warfarin | any | Monitor INR |"
    text = "# Doc\n## Section A\n" + "\n".join(sentences[:100]) + "\n\n" + table + "\n\n" + "\n".join(sentences[100:])
    chunks = chunk_document(Document("d", text), 500, 50)
    assert len(chunks) > 2
    assert all(c.n_tokens <= 520 for c in chunks)
    assert all(c.text.startswith("[Doc > Section A]") for c in chunks)  # header preserved
    assert sum(1 for c in chunks if "| Apixaban |" in c.text) >= 1
    for c in chunks:  # table never split
        if "| Apixaban |" in c.text:
            assert "| Warfarin | any | Monitor INR |" in c.text
    # overlap: consecutive chunks share trailing/leading sentences
    assert any(set(a.text.splitlines()[-1:]) & set(b.text.splitlines()) for a, b in zip(chunks, chunks[1:]))
    assert all("drug:warfarin" in c.entity_ids for c in chunks if "Warfarin" in c.text)


def test_triple_extraction_schema_and_symmetry():
    ch = Chunk("x#c0", "x", "s", "[s]\nClarithromycin is contraindicated with simvastatin.\nSimvastatin interacts with Clarithromycin.", 10, [])
    ts = extract_rule_based(ch)
    assert {t.relation for t in ts} == {"CONTRAINDICATED_WITH", "INTERACTS_WITH"}
    assert set(ts[0].spec_json()) == {"head", "relation", "tail", "provenance"}
    assert ts[0].provenance == "x#c0"
    a, b = (extract_rule_based(Chunk("c", "d", "", t, 1, [])) for t in ("Warfarin interacts with Fluconazole.", "Fluconazole interacts with Warfarin."))
    assert a[0].edge_id == b[0].edge_id  # symmetric facts merge


def test_fhir_parser_emits_controlled_sentences():
    txt = parse_fhir('{"resourceType":"MedicationKnowledge","code":{"text":"Warfarin"},"relatedMedicationKnowledge":[{"type":{"text":"interacts_with"},"reference":[{"display":"Fluconazole"}]}]}')
    assert "Warfarin interacts with Fluconazole." in txt


def test_phi_scrubber():
    t = "Patient: John Mercer SSN 123-45-6789 MRN: 00482913 phone 415-555-0142 john@x.com Aadhaar 1234 5678 9012"
    red, counts = scrub(t)
    assert not contains_phi(red) and {"SSN", "MRN", "PHONE", "EMAIL", "AADHAAR", "NAME"} <= set(counts)
    assert "I48.91" in scrub("ICD-10 I48.91 and CPT 93306")[0]  # clinical codes survive


def test_phi_never_enters_index(rt):
    ix = rt.index("hospital_demo")
    blob = " ".join(c.text for c in ix.chunks.values()) + " ".join(t.evidence for t in ix.raw_triples)
    assert not contains_phi(blob) and "Mercer" not in blob and "123-45-6789" not in blob
    assert ix.stats["phi_redacted_at_ingest"]["SSN"] == 1


def test_tokenizer_counts():
    assert count_tokens("") == 0 and count_tokens("Warfarin is monitored with INR.") > 4


def test_hnsw_recall_vs_bruteforce():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 64)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    idx = HNSWIndex(64, ef_search=80)
    for i, v in enumerate(X):
        idx.add(str(i), v)
    hits = 0
    for q in X[:40] + rng.normal(scale=0.05, size=(40, 64)).astype(np.float32):
        q = q / np.linalg.norm(q)
        hits += len({i for i, _ in idx.search(q, 10)} & {i for i, _ in idx.brute(q, 10)})
    assert hits / 400 >= 0.9


def test_embedder_unifies_brand_and_generic():
    e = get_embedder()
    a, b, c = e.embed(["Coumadin monitoring", "warfarin monitoring", "billing policy for echocardiogram"])
    assert a @ b > 0.95 > a @ c


def test_index_graph_structure(rt):
    ix = rt.index("hospital_demo")
    assert ix.stats["edges"] >= 60 and ix.stats["communities"] >= 3
    assert all(len(v) for v in ix.entity_chunks.values())  # entity -> chunk pointers
    assert all(ix.chunks[c].entity_ids for e in ix.entities.values() for c in e["chunk_ids"][:1])  # chunk -> entity pointers
    sg = ix.traverse(["drug:clarithromycin"], 2, 15)
    assert len(sg["edges"]) <= 15 and sg["edges_before_prune"] >= len(sg["edges"])
    assert sg["raw_triples_before_prune"] >= sg["edges_before_prune"] - 5
    assert all(e["hop"] <= 1 for e in sg["edges"])
    assert max(e["hop"] for e in ix.traverse(["drug:clarithromycin"], 3, 40)["edges"]) == 2


def test_hybrid_seed_rrf_includes_dense_entry_points(rt):
    seeds = rt.index("hospital_demo").hybrid_seeds("blood thinner anticoagulant renal threshold")
    assert seeds and all("rrf" in s for s in seeds)
