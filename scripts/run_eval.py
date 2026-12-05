#!/usr/bin/env python
"""Run the golden-set KPI evaluation and write reports/kpi_report.{json,md}."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ehcr.config import SETTINGS  # noqa: E402
from ehcr.evaluation import evaluate, to_markdown  # noqa: E402
from ehcr.runtime import get_runtime  # noqa: E402

if __name__ == "__main__":
    rt = get_runtime()
    rep = evaluate(rt)
    SETTINGS.reports_dir.mkdir(exist_ok=True)
    (SETTINGS.reports_dir / "kpi_report.json").write_text(json.dumps(rep, indent=2))
    (SETTINGS.reports_dir / "kpi_report.md").write_text(to_markdown(rep))
    print(to_markdown(rep))
    sys.exit(0 if all(rep["pass"].values()) else 1)
