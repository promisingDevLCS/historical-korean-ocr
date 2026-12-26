import math

import pytest

from src.recognize import KNTrigramLM, beam_rescore
from src.recognize.lm import BOS


@pytest.fixture
def lm():
    seqs = [list("가나다라마바") for _ in range(20)] + [list("가나다라") for _ in range(5)] + [list("하나다")] * 3
    return KNTrigramLM().fit(seqs)


@pytest.mark.parametrize("ctx", [(BOS, BOS), ("가", "나"), ("나", "다"), ("하", "하"), ("없", "음")])
def test_distribution_sums_to_one(lm, ctx):
    total = sum(lm.prob(ctx[0], ctx[1], w) for w in lm.vocab)
    assert abs(total - 1) < 1e-9


def test_seen_trigram_more_likely(lm):
    assert lm.prob("가", "나", "다") > 0.8 > lm.prob("가", "나", "마")
    assert 0 < lm.prob("x", "y", "모름")                      # 어휘 밖 글자도 0 이 아님 (ε 균등 혼합)


def test_lambda_zero_is_top1_and_context_fixes(lm):
    # 셋째 글자를 CNN 이 '마'(0.6)로 잘못 보고 '다'(0.4)는 2순위
    cands = [[("가", math.log(0.9)), ("하", math.log(0.1))],
             [("나", math.log(0.9)), ("다", math.log(0.1))],
             [("마", math.log(0.6)), ("다", math.log(0.4))],
             [("라", math.log(0.9)), ("마", math.log(0.1))]]
    assert beam_rescore(cands, lm, 0.0) == ["가", "나", "마", "라"]
    assert beam_rescore(cands, lm, 1.0) == ["가", "나", "다", "라"]
    assert beam_rescore([], lm, 1.0) == []


def test_perplexity_and_save_load(lm, tmp_path):
    ppl, n = lm.perplexity([list("가나다라")])
    assert n == 4 and 1 < ppl < 3
    lm.save(tmp_path / "lm.pkl")
    lm2 = KNTrigramLM.load(tmp_path / "lm.pkl")
    assert lm2.prob("가", "나", "다") == pytest.approx(lm.prob("가", "나", "다"))
