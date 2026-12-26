"""부트스트랩 신뢰구간 — 비율형 지표(CER = Σ오류/Σ글자, 정밀도 = ΣTP/Σ예측 등).

왜 쪽(또는 작품) 단위로 다시 뽑는가
  같은 쪽의 글자들은 필체·해상도·열화를 공유하므로 독립 표본이 아니다. 글자 단위로 다시 뽑으면
  신뢰구간이 지나치게 좁아진다. 기본은 쪽 단위이고, groups(작품 이름)를 주면 작품 단위
  군집 부트스트랩을 한다. 평가 작품 수가 적으면(필사본 test 8작품) 작품 단위 구간이 매우 넓어지는데,
  그것이 '처음 보는 작품에 대한 일반화'의 실제 불확실성이다. 논문에는 두 가지를 모두 적고 해석한다.

paired_diff: 두 시스템을 **같은 재표본**에서 비교한다. 쪽 난이도의 공통 변동이 상쇄되어
  독립적으로 구한 두 구간을 겹쳐 보는 것보다 차이를 훨씬 정확하게 판단할 수 있다.

복잡도: 재표본 B 회 × 단위 P 개 → O(B·P) 시간. chunk 단위로 인덱스를 만들어 메모리는 O(chunk·P).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np


@dataclass(frozen=True)
class CI:
    point: float
    lo: float
    hi: float
    n_units: int
    B: int

    def __str__(self) -> str:
        return f"{self.point:.4f} [{self.lo:.4f}, {self.hi:.4f}] (단위 {self.n_units}개, B={self.B})"


def _collapse(groups: Optional[Sequence], *arrays: np.ndarray):
    """groups 가 있으면 같은 그룹의 값을 더해 그룹 단위 배열로 만든다."""
    if groups is None:
        return arrays
    keys, inv = np.unique(np.asarray(groups, dtype=object).astype(str), return_inverse=True)
    return tuple(np.bincount(inv, weights=a, minlength=len(keys)) for a in arrays)


def _resample_sums(rng, arrays, B: int, chunk: int = 500):
    p = len(arrays[0])
    outs = [np.empty(B) for _ in arrays]
    for s in range(0, B, chunk):
        b = min(chunk, B - s)
        idx = rng.integers(0, p, size=(b, p), dtype=np.int32)
        for o, a in zip(outs, arrays):
            o[s:s + b] = a[idx].sum(axis=1)
    return outs


def bootstrap_ratio(num, den, *, groups=None, B: int = 2000, seed: int = 42,
                    alpha: float = 0.05) -> CI:
    """Σnum/Σden 의 백분위수 부트스트랩 구간."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    num, den = _collapse(groups, num, den)
    point = num.sum() / den.sum()
    sn, sd = _resample_sums(np.random.default_rng(seed), (num, den), B)
    r = sn / np.where(sd > 0, sd, np.nan)
    lo, hi = np.nanpercentile(r, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return CI(float(point), float(lo), float(hi), len(num), B)


def paired_diff(num_a, num_b, den, *, groups=None, B: int = 2000, seed: int = 42,
                alpha: float = 0.05):
    """(Σa − Σb)/Σden 의 구간과, 재표본 중 차이가 0 이하인 비율(한쪽 검정의 근사 p 값).

    예: a = 기준선 오류 수, b = 제안 방법 오류 수, den = 정답 글자 수 → CER 감소량.
    """
    a, b, d = (np.asarray(x, float) for x in (num_a, num_b, den))
    a, b, d = _collapse(groups, a, b, d)
    point = (a.sum() - b.sum()) / d.sum()
    sa, sb, sd = _resample_sums(np.random.default_rng(seed), (a, b, d), B)
    diff = (sa - sb) / np.where(sd > 0, sd, np.nan)
    lo, hi = np.nanpercentile(diff, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    p_le0 = float(np.nanmean(diff <= 0))
    return CI(float(point), float(lo), float(hi), len(a), B), p_le0
