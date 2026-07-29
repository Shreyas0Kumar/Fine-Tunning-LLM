from eval.metrics import chrf, corpus_chrf, morphology_score, mrr, recall_at_k


def test_chrf_identical_is_100():
    assert chrf("king of Babylon", "king of Babylon") == 100.0


def test_chrf_disjoint_is_0():
    assert chrf("abc", "xyz") == 0.0


def test_chrf_partial_between_bounds():
    score = chrf("king of Babylon", "the king of Akkad")
    assert 0.0 < score < 100.0


def test_chrf_empty_reference():
    assert chrf("something", "") == 0.0


def test_corpus_chrf_is_mean():
    pairs = [("abc", "abc"), ("abc", "xyz")]
    assert corpus_chrf(pairs) == 50.0


def test_morphology_score_perfect():
    tsv = "LUGAL\tšarru\tN\nKI\tŠumeru\tGN"
    m = morphology_score(tsv, tsv)
    assert m["lemma_acc"] == 1.0
    assert m["pos_acc"] == 1.0
    assert m["coverage"] == 1.0


def test_morphology_score_partial():
    pred = "LUGAL\tšarru\tN\nKI\twrong\tGN"
    gold = "LUGAL\tšarru\tN\nKI\tŠumeru\tGN"
    m = morphology_score(pred, gold)
    assert m["lemma_acc"] == 0.5
    assert m["pos_acc"] == 1.0


def test_morphology_missing_token_lowers_coverage():
    pred = "LUGAL\tšarru\tN"
    gold = "LUGAL\tšarru\tN\nKI\tŠumeru\tGN"
    m = morphology_score(pred, gold)
    assert m["coverage"] == 0.5


def test_recall_and_mrr():
    ranked = ["a", "b", "c"]
    assert recall_at_k(ranked, "b", 2) == 1.0
    assert recall_at_k(ranked, "b", 1) == 0.0
    assert mrr(ranked, "b") == 0.5
    assert mrr(ranked, "z") == 0.0
