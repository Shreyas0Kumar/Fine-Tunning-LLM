from data_prep.build_dataset import _make_examples, _morph_rows, _split_for, _usable_translation
from data_prep.vrt_parser import Sentence


def _sentence(**over):
    base = dict(
        corpus="ribo", text_id="Q1", url="u", period="Middle Babylonian",
        genre="Royal Inscription", provenance="Babylon", language="Akkadian",
        dialect="Standard Babylonian", line="1", transliteration="LUGAL DINGIR",
        normalization="šar ilu", translation="the king of the gods",
        tokens=[
            {"xlit": "LUGAL", "norm": "šar", "lemma": "šarru", "sense": "king",
             "pos": "N", "lang": "akk"},
            {"xlit": "DINGIR", "norm": "ilu", "lemma": "ilu", "sense": "god",
             "pos": "N", "lang": "akk"},
        ],
    )
    base.update(over)
    return Sentence(**base)


def test_usable_translation():
    assert _usable_translation("the king of Babylon")
    assert not _usable_translation("")
    assert not _usable_translation("...")
    assert not _usable_translation("   ...  … ")


def test_morph_rows_drops_broken():
    s = _sentence(tokens=[
        {"xlit": "LUGAL", "lemma": "šarru", "pos": "N", "norm": "", "sense": "", "lang": "akk"},
        {"xlit": "x", "lemma": "_", "pos": "u", "norm": "", "sense": "", "lang": "akk"},
    ])
    rows = _morph_rows(s)
    assert rows == ["LUGAL\tšarru\tN"]


def test_make_examples_emits_translation_and_morphology():
    tasks = {e["task"] for e in _make_examples(_sentence(), "ribo:1")}
    assert tasks == {"translation", "morphology"}


def test_make_examples_translation_output_is_gold():
    tr = next(e for e in _make_examples(_sentence(), "ribo:1")
              if e["task"] == "translation")
    assert tr["output"] == "the king of the gods"
    assert tr["uid"] == "ribo:1"
    # chat form has the gold as the assistant turn
    assert tr["input"] not in ("",)


def test_split_is_deterministic_and_partitions():
    ids = [f"Q{i}" for i in range(500)]
    first = {i: _split_for(i, 0.1, 0.1) for i in ids}
    second = {i: _split_for(i, 0.1, 0.1) for i in ids}
    assert first == second  # deterministic
    assert set(first.values()) <= {"train", "validation", "test"}
    # roughly the configured fractions (loose bounds)
    n_test = sum(v == "test" for v in first.values())
    assert 20 <= n_test <= 80
