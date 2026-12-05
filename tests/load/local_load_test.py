#!/usr/bin/env python
"""Dependency-light load generator (asyncio + httpx) - a stand-in for k6 on machines where k6 is unavailable.

It reproduces the k6 stage shape (scaled by --scale) against any base URL and writes
tests/load/results/local_load_summary.json.  It is NOT a substitute for the k6/JMeter runs against Azure.

  python tests/load/local_load_test.py --base-url http://localhost:8000 --peak-vus 200 --stage-seconds 10
"""
import argparse
import asyncio
import json
import random
import statistics
import time
from pathlib import Path

import httpx

HERE = Path(__file__).parent
QUERIES = [l.strip() for l in (HERE / "queries.csv").read_text().splitlines() if l.strip()]


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p / 100 * (len(xs) - 1) + 0.5))] if xs else 0.0


async def vu(client, base, stop_at, rec, think):
    while time.time() < stop_at[0]:
        q = random.choice(QUERIES)
        t0 = time.perf_counter()
        try:
            r = await client.post(f"{base}/query", json={"query": q, "hospital_tenant_id": "hospital_demo"}, timeout=15)
            ms = (time.perf_counter() - t0) * 1000
            ok = r.status_code == 200
            body = r.json() if ok else {}
            rec.append({"ms": ms, "ok": ok, "hit": r.headers.get("x-cache") == "HIT", "breaker": r.headers.get("x-sre-breaker", "closed"),
                        "hops": body.get("max_hops_used"), "degraded": body.get("sre", {}).get("degraded", False),
                        "ground": body.get("groundedness")})
        except Exception:
            rec.append({"ms": (time.perf_counter() - t0) * 1000, "ok": False, "hit": False, "breaker": "n/a", "hops": None, "degraded": False, "ground": None})
        await asyncio.sleep(think * (0.5 + random.random()))


async def main(a):
    stages = [(0.2, 50), (0.2, 500), (0.2, 1000), (0.2, 1000), (0.2, 0)]
    stages = [(f * a.stage_seconds * 5, max(0, int(t * a.peak_vus / 1000))) for f, t in stages]
    rec: list = []
    limits = httpx.Limits(max_connections=a.peak_vus + 10, max_keepalive_connections=a.peak_vus + 10)
    async with httpx.AsyncClient(limits=limits) as client:
        tasks, stops = [], []
        t_start = time.time()
        for dur, target in stages:
            stage_end = time.time() + dur
            while len(tasks) < target:  # ramp up by spawning VUs
                stop = [t_start + 10**9]
                stops.append(stop)
                tasks.append(asyncio.create_task(vu(client, a.base_url, stop, rec, a.think)))
                await asyncio.sleep(max(0.0, dur / max(1, target - len(tasks) + 1) / 2)) if a.smooth else None
            while len(tasks) > target:
                stops.pop()[0] = 0
                tasks.pop()
            await asyncio.sleep(max(0.0, stage_end - time.time()))
        for s in stops:
            s[0] = 0
        await asyncio.gather(*tasks, return_exceptions=True)
        sre = (await client.get(f"{a.base_url}/sre/state")).json()
        met = (await client.get(f"{a.base_url}/metrics")).json()
    elapsed = time.time() - t_start
    lat = [r["ms"] for r in rec]
    hit = [r["ms"] for r in rec if r["hit"]]
    summary = {
        "tool": "local_load_test.py (asyncio+httpx) - indicative only", "base_url": a.base_url, "peak_vus": a.peak_vus, "elapsed_s": round(elapsed, 1),
        "requests": len(rec), "rps": round(len(rec) / elapsed, 1), "error_rate": round(1 - sum(r["ok"] for r in rec) / max(1, len(rec)), 4),
        "latency_ms": {"p50": round(pct(lat, 50), 1), "p95": round(pct(lat, 95), 1), "p99": round(pct(lat, 99), 1), "avg": round(statistics.fmean(lat), 1) if lat else 0},
        "cache_hit_ratio": round(len(hit) / max(1, len(rec)), 3), "p95_cache_hit_ms": round(pct(hit, 95), 1),
        "sre_degraded_responses": sum(r["degraded"] for r in rec), "sre_breaker_non_closed": sum(r["breaker"] != "closed" for r in rec),
        "hop_throttled_responses": sum(1 for r in rec if r["hops"] == 1), "sre_transitions": sre.get("transitions", []),
        "sre_alerts": [a["code"] for a in sre.get("recent_alerts", [])], "server_token_reduction_pct": met["telemetry"]["tokens"]["reduction_pct"],
        "thresholds": {"p95_lt_2500": pct(lat, 95) < 2500, "error_rate_lt_1pct": (1 - sum(r["ok"] for r in rec) / max(1, len(rec))) < 0.01},
    }
    out = HERE / "results" / "local_load_summary.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--peak-vus", type=int, default=200)
    ap.add_argument("--stage-seconds", type=float, default=8)
    ap.add_argument("--think", type=float, default=0.5)
    ap.add_argument("--smooth", action="store_true")
    asyncio.run(main(ap.parse_args()))
