"""평가 모듈 테스트 — 느리지만 정의 그대로인 기준 구현과 비교한다."""
import itertools
import random

import numpy as np
import pytest

from src.data import parse_page
from src.data.aihub_parser import CharBox, PageRecord
from src.evaluate import (UNK, PredChar, bootstrap_ratio, count_inversions, detection_counts,
                          edit_counts, evaluate_page, evaluate_page_lines, kendall_tau, lines_from_gt,
                          paired_diff, predictions_from_gt)


# ── 편집 거리 ─────────────────────────────────────────────

def _lev(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[-1]


def test_edit_counts_classic():
    e = edit_counts(list("kitten"), list("sitting"))
    assert (e.sub, e.dele, e.ins, e.errors) == (2, 0, 1, 3)


@pytest.mark.parametrize("seed", range(20))
def test_edit_counts_matches_reference(seed):
    rng = random.Random(seed)
    a = [rng.choice("가나다라마") for _ in range(rng.randint(0, 30))]
    b = [rng.choice("가나다라마") for _ in range(rng.randint(0, 30))]
    e = edit_counts(a, b)
    assert e.errors == _lev(a, b)
    assert e.n_ref == len(a)
    assert len(a) - e.dele + e.ins == len(b)          # 연산 수의 일관성


def test_old_hangul_is_one_token():
    """'ᄀᆞ'(코드포인트 2개)를 '가'로 잘못 읽으면 오류 1개여야 한다 (문자열 기준이면 2개)."""
    assert edit_counts(["ᄀᆞ", "니"], ["가", "니"]).errors == 1
    assert _lev("ᄀᆞ니", "가니") == 2


def test_unk_is_always_wrong():
    assert edit_counts(["가", UNK], [UNK, UNK]).sub == 2   # 정답에 '<UNK>' 문자열이 있어도 불일치


# ── 켄달 τ ─────────────────────────────────────────────

@pytest.mark.parametrize("seed", range(10))
def test_inversions_match_bruteforce(seed):
    s = list(range(40))
    random.Random(seed).shuffle(s)
    brute = sum(1 for i, j in itertools.combinations(range(40), 2) if s[i] > s[j])
    assert count_inversions(s) == brute


def test_tau_extremes():
    assert kendall_tau(list(range(10))) == 1.0
    assert kendall_tau(list(range(10))[::-1]) == -1.0
    assert kendall_tau([3]) is None


# ── 탐지와 무시 영역 ─────────────────────────────────────

def test_detection_counts_with_ignore():
    gt = [(0, 0, 10, 10), (0, 20, 10, 30)]
    pred = [(0, 0, 10, 10), (0, 40, 10, 50), (0, 100, 10, 110)]
    region = [(0, 38, 10, 52)]                     # 두 번째 예측은 무시 영역 안
    c, pairs = detection_counts(pred, gt, 0.5, region)
    assert (c.tp, c.fp, c.fn, c.ignored) == (1, 1, 1, 1)
    assert pairs == [(0, 0)]


# ── 쪽 평가 ───────────────────────────────────────────

def test_oracle_page_is_perfect(sample_json):
    rec = parse_page(sample_json)
    r = evaluate_page(rec, predictions_from_gt(rec), vocab={c.text for c in rec.chars})
    assert r["page_errors"] == 0 and r["line_errors"] == 0
    assert r["tau"] == 1.0 and r["tau_cov"] == 1.0
    assert (r["char_tp"], r["char_fp"], r["char_fn"]) == (9, 0, 0)
    assert r["n_oov"] == 0


def test_prev_bug_order_hurts_page_cer_but_not_line_cer(sample_json):
    """선행 정렬 버그 (-col,row): 글자는 모두 맞아도 쪽 CER 은 크고, 라인 정렬 CER 은 0.

    page CER − line CER 이 '라인 사이 읽기 순서 오류'의 몫이라는 해석의 근거가 되는 성질이다.
    """
    rec = parse_page(sample_json)
    r = evaluate_page(rec, predictions_from_gt(rec, "prev_bug"))
    assert r["page_errors"] > 0
    assert r["line_errors"] == 0
    assert r["tau"] < 0                       # 열 순서가 통째로 뒤집혀 음의 상관


def _page_with_gap():
    """한 열에 글자 2개, 그 사이에 글자 하나 들어갈 큰 간격(라벨 없는 한자 자리)."""
    chars = [CharBox(100, 0, 50, 50, 0, 0, "가"), CharBox(100, 150, 50, 50, 0, 1, "나"),
             CharBox(0, 0, 50, 50, 1, 0, "다")]
    return PageRecord("t", 300, 300, "필사본", 1, "t1", chars)


def test_prediction_in_gap_is_ignored():
    rec = _page_with_gap()
    preds = [PredChar(100, 0, 150, 50, "가"), PredChar(100, 75, 150, 125, "漢"),
             PredChar(100, 150, 150, 200, "나"), PredChar(0, 0, 50, 50, "다")]
    r = evaluate_page(rec, preds)
    assert r["char_ignored"] == 1 and r["char_fp"] == 0
    assert r["page_errors"] == 0 and r["line_errors"] == 0


def test_prediction_outside_lines_is_insertion():
    rec = _page_with_gap()
    preds = predictions_from_gt(rec) + [PredChar(250, 250, 290, 290, "x")]
    r = evaluate_page(rec, preds)
    assert r["char_fp"] == 1 and r["page_ins"] == 1 and r["line_ins"] == 1


def test_oracle_with_overlapping_line_boxes():
    """라인 박스가 겹치는 쪽에서도 정답 그대로의 예측은 line CER 0 이어야 한다 (10-15 회귀 테스트).

    col 0 은 글자가 좌우로 어긋나 라인 박스가 넓고(x 100~250, 중심 175), col 1(x 60~110, 중심 85)과
    가깝다. col 0 의 (100,60) 글자는 중심 x=125 라 위치만으로는 col 1 에 더 가깝다.
    """
    chars = [CharBox(200, 0, 50, 50, 0, 0, "가"), CharBox(100, 60, 50, 50, 0, 1, "나"),
             CharBox(60, 0, 50, 50, 1, 0, "다"), CharBox(60, 120, 50, 50, 1, 1, "라")]
    rec = PageRecord("o", 300, 300, "필사본", 1, "o1", chars)
    r = evaluate_page(rec, predictions_from_gt(rec))
    assert r["line_errors"] == 0 and r["page_errors"] == 0 and r["tau"] == 1.0


def test_use_ignore_false_counts_gap_prediction():
    rec = _page_with_gap()
    preds = [PredChar(100, 0, 150, 50, "가"), PredChar(100, 75, 150, 125, "漢"),
             PredChar(100, 150, 150, 200, "나"), PredChar(0, 0, 50, 50, "다")]
    r = evaluate_page(rec, preds, use_ignore=False)
    assert r["char_ignored"] == 0 and r["char_fp"] == 1 and r["page_ins"] == 1


# ── 라인 인식기 평가 ─────────────────────────────────────

def test_line_oracle_and_reversed(sample_json):
    rec = parse_page(sample_json)
    ok = evaluate_page_lines(rec, lines_from_gt(rec))
    assert ok["page_errors"] == 0 and ok["line_errors"] == 0 and ok["tau"] == 1.0
    rv = evaluate_page_lines(rec, lines_from_gt(rec, "reversed"))
    assert rv["page_errors"] > 0 and rv["line_errors"] == 0 and rv["tau"] == -1.0


def test_line_merge_is_penalised(sample_json):
    """두 열을 하나로 합친 예측 라인은 매칭되지 않아 삭제+삽입으로 벌점을 받는다."""
    rec = parse_page(sample_json)
    gl = lines_from_gt(rec)
    merged = type(gl[0])(min(gl[0].x1, gl[1].x1), 0, max(gl[0].x2, gl[1].x2), 1200, gl[0].tokens + gl[1].tokens)
    r = evaluate_page_lines(rec, [merged, gl[2]])
    assert r["lineDet_tp"] == 1 and r["lineDet_fn"] == 2 and r["lineDet_fp"] == 1
    assert r["line_del"] == len(gl[0].tokens) + len(gl[1].tokens)


# ── 부트스트랩 ─────────────────────────────────────────

def test_bootstrap_constant_ratio_has_zero_width():
    ci = bootstrap_ratio([1, 2, 3], [10, 20, 30], B=200)
    assert ci.point == pytest.approx(0.1) and ci.lo == pytest.approx(0.1) and ci.hi == pytest.approx(0.1)


def test_bootstrap_groups_collapse_units():
    ci = bootstrap_ratio([1, 1, 5, 5], [10, 10, 10, 10], groups=["a", "a", "b", "b"], B=200)
    assert ci.n_units == 2 and ci.point == pytest.approx(0.3)


def test_paired_diff_identical_is_zero_and_detects_improvement():
    rng = np.random.default_rng(0)
    den = rng.integers(100, 300, 200)
    a = rng.binomial(den, 0.2)
    ci, _ = paired_diff(a, a, den, B=300)
    assert ci.point == 0 and ci.lo == 0 and ci.hi == 0
    b = rng.binomial(den, 0.15)
    ci, p = paired_diff(a, b, den, B=300)
    assert ci.lo > 0 and p < 0.01
