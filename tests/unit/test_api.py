from fastapi.testclient import TestClient

from ehcr.api import app


def test_api_surface(rt):
    with TestClient(app) as c:
        assert c.get("/health").json() == {"status": "ok"}
        r = c.post("/query", json={"query": "Which enzyme metabolizes warfarin?", "hospital_tenant_id": "hospital_demo"})
        assert r.status_code == 200 and r.headers["x-cache"] in ("HIT", "MISS") and "[Source:" in r.json()["answer"]
        assert c.post("/query", json={"query": "x", "hospital_tenant_id": "nope"}).status_code == 404
        g = c.get("/graph").json()
        assert len(g["nodes"]) > 30 and len(g["links"]) > 50
        d = c.get("/dag").json()
        assert "guard" in d["workflow"] and "verify_citations" in d["workflow"] and "correlate_and_diagnose" in d["rca_subgraph"]
        assert c.get("/kpis").status_code == 200 and c.get("/sre/state").json()["breaker"] in ("closed", "open", "half_open")
        assert c.get("/config/hyperparameters").json()["hyperparameters"]["rrf_k"] == 60
        assert c.post("/config/hyperparameters", json={"max_hops": 9}).status_code == 422
        assert c.get("/").status_code == 200 and "3D Knowledge Graph" in c.get("/").text
