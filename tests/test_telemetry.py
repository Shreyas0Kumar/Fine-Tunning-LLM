import pytest

pytest.importorskip("prometheus_client")

from prometheus_client import REGISTRY  # noqa: E402

from app import telemetry  # noqa: E402


def _value(name, **labels):
    v = REGISTRY.get_sample_value(name, labels)
    return v or 0.0


def test_track_records_success_and_docs():
    before = _value("oracc_queries_total", task="catalog")
    with telemetry.track("catalog") as rec:
        rec.docs = 5
    after = _value("oracc_queries_total", task="catalog")
    assert after == before + 1
    assert _value("oracc_retrieved_docs_count", task="catalog") >= 1


def test_track_records_errors():
    before = _value("oracc_errors_total", task="translation")
    with pytest.raises(RuntimeError):
        with telemetry.track("translation"):
            raise RuntimeError("boom")
    after = _value("oracc_errors_total", task="translation")
    assert after == before + 1


def test_start_metrics_server_disabled_is_noop():
    # disabled telemetry should not raise and should report not-serving
    assert telemetry.start_metrics_server({"telemetry": {"enabled": False}}) in (False, None)
