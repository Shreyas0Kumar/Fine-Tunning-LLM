import textwrap

from data_prep.vrt_parser import map_language, parse_vrt

# A minimal but structurally faithful VRT fragment (13 tab-separated columns).
SAMPLE_VRT = textwrap.dedent(
    """\
    <text url="http://oracc.org/ribo/babylon2/Q006239" provenance="Babylon" period="Middle Babylonian" genre="Royal Inscription">
    <paragraph id="1">
    <sentence id="1" line="1-2" translation="king of kings, favourite of the gods">
    LUGAL\tšar\tšarru\tking\tN\tking\tN\turl.1\takk-x-stdbab\tLUGAL\tcar\tcarru\t1
    DINGIR.MEŠ\tilāni\tilu\tgod\tN\tgod\tN\turl.1\tsux\tDINGIR\tila_ni\tilu\t2
    </sentence>
    </paragraph>
    </text>
    """
)


def _write(tmp_path, text):
    p = tmp_path / "sample.vrt"
    p.write_text(text, encoding="utf-8")
    return str(p)


def test_map_language():
    assert map_language("sux") == ("Sumerian", None)
    assert map_language("akk-x-stdbab") == ("Akkadian", "Standard Babylonian")
    assert map_language("akk-x-neoass") == ("Akkadian", "Neo-Assyrian")
    assert map_language("akk") == ("Akkadian", None)
    assert map_language("") == ("Unknown", None)


def test_parse_basic_fields(tmp_path):
    sents = list(parse_vrt(_write(tmp_path, SAMPLE_VRT)))
    assert len(sents) == 1
    s = sents[0]
    assert s.text_id == "Q006239"
    assert s.period == "Middle Babylonian"
    assert s.genre == "Royal Inscription"
    assert s.line == "1-2"
    assert s.translation == "king of kings, favourite of the gods"


def test_parse_transliteration_and_tokens(tmp_path):
    s = list(parse_vrt(_write(tmp_path, SAMPLE_VRT)))[0]
    assert s.transliteration == "LUGAL DINGIR.MEŠ"
    assert len(s.tokens) == 2
    assert s.tokens[0]["lemma"] == "šarru"
    assert s.tokens[0]["pos"] == "N"


def test_majority_language(tmp_path):
    # 1 akkadian + 1 sumerian token -> tie broken toward first-seen; both valid.
    s = list(parse_vrt(_write(tmp_path, SAMPLE_VRT)))[0]
    assert s.language in {"Akkadian", "Sumerian"}


def test_empty_sentence_skipped(tmp_path):
    vrt = SAMPLE_VRT.replace(
        "LUGAL\tšar\tšarru\tking\tN\tking\tN\turl.1\takk-x-stdbab\tLUGAL\tcar\tcarru\t1\n",
        "",
    ).replace(
        "DINGIR.MEŠ\tilāni\tilu\tgod\tN\tgod\tN\turl.1\tsux\tDINGIR\tila_ni\tilu\t2\n",
        "",
    )
    assert list(parse_vrt(_write(tmp_path, vrt))) == []
