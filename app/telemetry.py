"""
Prometheus instrumentation for ORACC-Assist.

Exposes a ``/metrics`` endpoint (scraped by Prometheus, visualised in Grafana)
and a small API the router uses to record each query:

* ``oracc_queries_total{task}``            — request counter per task
* ``oracc_query_latency_seconds{task}``    — end-to-end latency histogram
* ``oracc_retrieved_docs{task}``           — docs returned by the retriever
* ``oracc_errors_total{task}``             — failed requests
* ``oracc_up``                             — liveness gauge

Everything degrades gracefully: if ``prometheus_client`` is missing or telemetry
is disabled in the config, the ``track`` context manager becomes a no-op so the
app still runs with zero observability infra.
"""
from __future__ import annotations

import time
from contextlib import contextmanager

try:
    from prometheus_client import Counter, Gauge, Histogram, start_http_server
    _HAVE_PROM = True
except Exception:  # pragma: no cover - optional dependency
    _HAVE_PROM = False

_STARTED = False

if _HAVE_PROM:
    QUERIES = Counter("oracc_queries_total", "Queries handled", ["task"])
    ERRORS = Counter("oracc_errors_total", "Failed queries", ["task"])
    LATENCY = Histogram(
        "oracc_query_latency_seconds", "End-to-end query latency", ["task"],
        buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60),
    )
    RETRIEVED = Histogram(
        "oracc_retrieved_docs", "Docs returned by the retriever", ["task"],
        buckets=(0, 1, 5, 10, 20, 30, 50),
    )
    UP = Gauge("oracc_up", "1 while the service is alive")


def start_metrics_server(cfg: dict) -> bool:
    """Start the Prometheus exporter once, if enabled. Returns True if serving."""
    global _STARTED
    tcfg = cfg.get("telemetry", {})
    if not tcfg.get("enabled", False) or not _HAVE_PROM or _STARTED:
        return _STARTED and _HAVE_PROM
    port = int(tcfg.get("port", 9108))
    try:
        start_http_server(port)
        UP.set(1)
        _STARTED = True
        print(f"[telemetry] Prometheus metrics on :{port}/metrics")
    except Exception as e:  # pragma: no cover
        print(f"[telemetry] could not start metrics server: {e}")
    return _STARTED


@contextmanager
def track(task: str):
    """Time a query and record success/error. Use ``rec.docs = n`` to log hits.

    Example::

        with track("catalog") as rec:
            docs = retriever.invoke(q)
            rec.docs = len(docs)
    """
    rec = _Record()
    start = time.perf_counter()
    try:
        yield rec
    except Exception:
        if _HAVE_PROM:
            ERRORS.labels(task).inc()
        raise
    finally:
        if _HAVE_PROM:
            QUERIES.labels(task).inc()
            LATENCY.labels(task).observe(time.perf_counter() - start)
            if rec.docs is not None:
                RETRIEVED.labels(task).observe(rec.docs)


class _Record:
    __slots__ = ("docs",)

    def __init__(self) -> None:
        self.docs = None
