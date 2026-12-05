# Load-test results

Drop the artefacts of the **Azure** runs here (committed for submission):

| File | Produced by |
|---|---|
| `k6_summary.json`, `k6_report.html` | `k6 run -e BASE_URL=https://<fqdn> tests/load/k6_stress_test.js` |
| `jmeter.jtl`, `jmeter_html/` | `jmeter -n -t tests/load/jmeter_plan.jmx -JHOST=<fqdn> -JPORT=443 -JPROTOCOL=https -l tests/load/results/jmeter.jtl -e -o tests/load/results/jmeter_html` |
| `local_load_summary.json` | `python tests/load/local_load_test.py` - **indicative local smoke run only** (asyncio client on the same 4-core machine as the server, so the generator is the bottleneck) |
