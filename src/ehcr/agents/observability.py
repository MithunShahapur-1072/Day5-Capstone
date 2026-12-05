"""Observability Agent: asynchronous post-execution telemetry node.

``emit`` is non-blocking (bounded queue); a daemon worker persists JSON traces to the telemetry store
(local JSONL + Azure Cosmos DB / Monitor when configured).  Per-request traces carry stage latency, token burn, cache
status and Faithfulness/Recall scores; the rolling KPIs are served by TelemetryStore.kpis().
"""
from __future__ import annotations

import logging
import queue
import threading

from ..telemetry import TelemetryStore

log = logging.getLogger("ehcr.observability")


class ObservabilityAgent:
    def __init__(self, store: TelemetryStore, maxsize: int = 20000):
        self.store = store
        self.q: queue.Queue = queue.Queue(maxsize=maxsize)
        self.dropped = 0
        self.written = 0
        self._t = threading.Thread(target=self._run, name="observability-worker", daemon=True)
        self._t.start()

    def emit(self, trace: dict):
        try:
            self.q.put_nowait(trace)
        except queue.Full:
            self.dropped += 1

    def _run(self):
        while True:
            tr = self.q.get()
            try:
                self.store.append_trace(tr)
                self.written += 1
            except Exception as e:  # never let telemetry break serving
                log.warning("telemetry write failed: %s", e)
            finally:
                self.q.task_done()

    def flush(self, timeout: float = 5.0):
        done = threading.Event()
        threading.Thread(target=lambda: (self.q.join(), done.set()), daemon=True).start()
        done.wait(timeout)
