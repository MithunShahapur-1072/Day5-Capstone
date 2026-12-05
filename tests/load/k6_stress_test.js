// Grafana k6 - staged spike test for the EHCR Graph RAG API.
//   k6 run -e BASE_URL=https://<your-app>.azurecontainerapps.io tests/load/k6_stress_test.js
// Ramp 50 -> 500 -> 1000 VUs. Pass criteria (spec section 7):
//   P95 latency < 2500 ms, error rate < 1 %, SRE circuit-breaker / hop-throttle activation observable under spike.
import http from 'k6/http';
import { check, sleep } from 'k6';
import { Counter, Rate, Trend } from 'k6/metrics';
import { textSummary } from 'https://jslib.k6.io/k6-summary/0.0.2/index.js';
import { htmlReport } from 'https://raw.githubusercontent.com/benc-uk/k6-reporter/main/dist/bundle.js';

const BASE = __ENV.BASE_URL || 'http://localhost:8000';
const QUERIES = open('./queries.csv').split('\n').filter((l) => l.trim().length > 0);
const TENANT = __ENV.TENANT || 'hospital_demo';

const sreBreakerOpen = new Counter('sre_breaker_open_responses');
const sreHopsThrottled = new Counter('sre_hop_throttled_responses');
const sreFallbackRoute = new Counter('sre_fallback_route_responses');
const cacheHits = new Rate('semantic_cache_hit_rate');
const cacheHitLatency = new Trend('latency_cache_hit_ms', true);
const missLatency = new Trend('latency_cache_miss_ms', true);
const groundedness = new Trend('groundedness');

export const options = {
  scenarios: {
    graph_rag_spike: {
      executor: 'ramping-vus',
      startVUs: 0,
      stages: [
        { duration: '1m', target: 50 },
        { duration: '2m', target: 50 },
        { duration: '2m', target: 500 },
        { duration: '3m', target: 500 },
        { duration: '2m', target: 1000 }, // spike
        { duration: '3m', target: 1000 },
        { duration: '2m', target: 0 },
      ],
      gracefulRampDown: '30s',
    },
  },
  thresholds: {
    http_req_duration: ['p(95)<2500'],
    'http_req_duration{cache:HIT}': ['p(95)<400'],
    http_req_failed: ['rate<0.01'],
    checks: ['rate>0.99'],
    groundedness: ['avg>=0.95'],
  },
};

export default function () {
  const q = QUERIES[Math.floor(Math.random() * QUERIES.length)];
  const res = http.post(`${BASE}/query`, JSON.stringify({ query: q, hospital_tenant_id: TENANT }), {
    headers: { 'Content-Type': 'application/json' },
    tags: { cache: 'unknown' },
  });
  const ok = check(res, {
    'status 200': (r) => r.status === 200,
    'has cited answer': (r) => r.status === 200 && r.body.indexOf('[Source:') !== -1,
  });
  if (ok) {
    const b = res.json();
    const hit = res.headers['X-Cache'] === 'HIT';
    cacheHits.add(hit);
    (hit ? cacheHitLatency : missLatency).add(res.timings.duration);
    res.request.tags = Object.assign(res.request.tags || {}, { cache: hit ? 'HIT' : 'MISS' });
    if (b.groundedness !== null && b.groundedness !== undefined) groundedness.add(b.groundedness);
    if (b.sre) {
      if (b.sre.breaker !== 'closed') sreBreakerOpen.add(1);
      if (b.sre.degraded || b.max_hops_used === 1) sreHopsThrottled.add(1);
      if (b.sre.route === 'fallback') sreFallbackRoute.add(1);
    }
  }
  sleep(1 + Math.random() * 2); // think time 1-3 s
}

export function handleSummary(data) {
  return {
    'tests/load/results/k6_summary.json': JSON.stringify(data, null, 2),
    'tests/load/results/k6_report.html': htmlReport(data),
    stdout: textSummary(data, { indent: ' ', enableColors: false }),
  };
}
