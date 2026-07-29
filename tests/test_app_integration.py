"""App-integration tests.

These need the langchain / qdrant stack, so they skip automatically in the
lightweight CI environment and run locally where the full deps are installed.
"""
import pytest

pytest.importorskip("langchain_core")
pytest.importorskip("qdrant_client")


def test_router_classification():
    from app.agent import _classify

    assert _classify("morph tag lu-sipa") == "morphology"
    assert _classify("which tablets mention Hammurapi?") == "catalog"
    assert _classify("a-na be-li-ia qibima") == "translation"


def test_faiss_filter_passthrough_is_dict():
    from app.vectorstore import _to_backend_filter

    f = _to_backend_filter("faiss", {"period": "Neo-Assyrian"})
    assert f == {"period": "Neo-Assyrian"}
    assert _to_backend_filter("faiss", {}) is None


def test_qdrant_filter_translation():
    from qdrant_client import models

    from app.vectorstore import _to_backend_filter

    f = _to_backend_filter("qdrant", {"language": "Akkadian", "genre": "Omen"})
    assert isinstance(f, models.Filter)
    assert len(f.must) == 2
    keys = {c.key for c in f.must}
    assert keys == {"metadata.language", "metadata.genre"}
