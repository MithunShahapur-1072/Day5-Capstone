import os
import tempfile

_tmp = tempfile.mkdtemp(prefix="ehcr-test-")
os.environ.setdefault("EHCR_STATE_DIR", _tmp + "/state")
os.environ.setdefault("EHCR_REPORTS_DIR", _tmp + "/reports")
os.environ["EHCR_ENABLE_CHAOS"] = "1"
os.environ.pop("ANTHROPIC_API_KEY", None)
os.environ.pop("REDIS_URL", None)

import pytest  # noqa: E402


@pytest.fixture(scope="session")
def rt():
    from ehcr.runtime import get_runtime

    return get_runtime()


@pytest.fixture()
def fresh_rt():
    """Isolated runtime (own SRE/telemetry/cache) for fault-injection tests."""
    from ehcr import chaos
    from ehcr.runtime import Runtime, get_runtime, set_runtime

    prev = get_runtime()
    r = Runtime()
    set_runtime(r)
    yield r
    chaos.reset()
    r.sre.stop()
    set_runtime(prev)
