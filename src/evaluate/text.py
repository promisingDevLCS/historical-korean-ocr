"""글자 토큰 단위 편집 거리와 CER (논문 계획 CER 계산 규칙).

규칙
  1. 단위는 유니코드 코드포인트가 아니라 **라벨 글자 토큰**이다. 고어 음절 'ᄀᆞ' 는 코드포인트 2개지만
     토큰 1개다. 문자열을 이어 붙여 편집 거리를 재면 고어가 많은 쪽일수록 CER 이 부풀어 오른다.
  2. 예측의 <UNK> 는 **어떤 정답 글자와도 일치하지 않는다** (치환 오류). 선행 eval-classifier 는
     <UNK> 일치를 정답으로 셌고, 선행 CER 평가는 <UNK> 를 지워 삭제 오류로 셌다. 여기서는 한 가지
     규칙(치환)으로 통일한다. 어휘 때문에 생긴 오류의 몫은 oov_rate() 로 따로 보고한다.
  3. CER = (S + D + I) / N_ref. 여러 쪽을 합칠 때는 쪽별 CER 의 평균이 아니라 Σ오류 / Σ정답 글자 수
     (micro 평균)로 계산한다. 짧은 쪽이 결과를 좌우하지 않게 하기 위해서다.

복잡도
  편집 거리 DP 는 O(nm) 시간이다. 행 단위로 numpy 벡터화했다 (삽입 항은 누적 최솟값으로 처리).
  S/D/I 를 나누기 위해 (n+1)×(m+1) int32 행렬을 보관하므로 메모리 O(nm): 1,000×1,000 이면 약 4MB.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

UNK = "<UNK>"


@dataclass(frozen=True)
class EditCounts:
    """편집 연산 수. 더하기(+)로 여러 쪽을 합칠 수 있다."""

    sub: int = 0
    dele: int = 0     # 정답에는 있는데 예측에 없음 (deletion)
    ins: int = 0      # 예측에만 있음 (insertion)
    n_ref: int = 0

    @property
    def errors(self) -> int:
        return self.sub + self.dele + self.ins

    @property
    def cer(self) -> Optional[float]:
        return self.errors / self.n_ref if self.n_ref else None

    def __add__(self, other: "EditCounts") -> "EditCounts":
        return EditCounts(self.sub + other.sub, self.dele + other.dele,
                          self.ins + other.ins, self.n_ref + other.n_ref)

    def as_dict(self, prefix: str = "") -> Dict[str, float]:
        return {f"{prefix}sub": self.sub, f"{prefix}del": self.dele, f"{prefix}ins": self.ins,
                f"{prefix}n_ref": self.n_ref, f"{prefix}errors": self.errors}


def _encode(ref: Sequence[str], hyp: Sequence[str], unk: str) -> Tuple[np.ndarray, np.ndarray]:
    """토큰을 정수로 바꾼다. 예측의 <UNK> 는 -1 → 정답(0 이상)과 절대 같지 않다."""
    table: Dict[str, int] = {}
    r = np.fromiter((table.setdefault(t, len(table)) for t in ref), np.int64, len(ref))
    h = np.fromiter((-1 if t == unk else table.setdefault(t, len(table)) for t in hyp),
                    np.int64, len(hyp))
    return r, h


def edit_counts(ref: Sequence[str], hyp: Sequence[str], unk: str = UNK) -> EditCounts:
    """정답·예측 토큰 리스트 사이의 최소 편집 연산 수 (치환·삭제·삽입 비용 각 1)."""
    n, m = len(ref), len(hyp)
    if n == 0 or m == 0:
        return EditCounts(0, n, m, n)
    r, h = _encode(ref, hyp, unk)

    d = np.empty((n + 1, m + 1), np.int32)
    d[0] = np.arange(m + 1)
    js = np.arange(m + 1)
    for i in range(1, n + 1):
        prev = d[i - 1]
        tmp = np.empty(m + 1, np.int32)
        tmp[0] = i
        np.minimum(prev[1:] + 1, prev[:-1] + (h != r[i - 1]), out=tmp[1:])
        # 삽입: d[i, j] = min_k (tmp[k] + (j - k)) = j + cummin(tmp[k] - k)
        d[i] = js + np.minimum.accumulate(tmp - js)

    # 역추적으로 S/D/I 분리 (대각선 우선 → 같은 거리라도 치환으로 셈: 표준 관례)
    i, j, s, de, ins = n, m, 0, 0, 0
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            cost = int(h[j - 1] != r[i - 1])
            if d[i, j] == d[i - 1, j - 1] + cost:
                s += cost
                i, j = i - 1, j - 1
                continue
        if i > 0 and d[i, j] == d[i - 1, j] + 1:
            de += 1
            i -= 1
        else:
            ins += 1
            j -= 1
    return EditCounts(s, de, ins, n)


def edit_ops(ref: Sequence[str], hyp: Sequence[str], unk: str = UNK) -> List[Tuple[str, int, int]]:
    """edit_counts 와 같은 DP·같은 역추적 규칙으로 정렬 연산 목록을 앞→뒤 순서로 돌려준다 (10-29, 오류 진단용).

    원소 (op, i, j): op ∈ {"=", "S", "D", "I"}, i = 정답 위치(삽입이면 −1), j = 예측 위치(삭제면 −1).
    S/D/I 개수는 항상 edit_counts 와 같다 (tests/test_rq2_diag.py 가 무작위 열로 확인).
    """
    n, m = len(ref), len(hyp)
    if n == 0 or m == 0:
        return [("D", i, -1) for i in range(n)] + [("I", -1, j) for j in range(m)]
    r, h = _encode(ref, hyp, unk)
    d = np.empty((n + 1, m + 1), np.int32)
    d[0] = np.arange(m + 1)
    js = np.arange(m + 1)
    for i in range(1, n + 1):
        prev = d[i - 1]
        tmp = np.empty(m + 1, np.int32)
        tmp[0] = i
        np.minimum(prev[1:] + 1, prev[:-1] + (h != r[i - 1]), out=tmp[1:])
        d[i] = js + np.minimum.accumulate(tmp - js)
    ops: List[Tuple[str, int, int]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            cost = int(h[j - 1] != r[i - 1])
            if d[i, j] == d[i - 1, j - 1] + cost:
                ops.append(("S" if cost else "=", i - 1, j - 1))
                i, j = i - 1, j - 1
                continue
        if i > 0 and d[i, j] == d[i - 1, j] + 1:
            ops.append(("D", i - 1, -1))
            i -= 1
        else:
            ops.append(("I", -1, j - 1))
            j -= 1
    return ops[::-1]


def oov_count(ref: Iterable[str], vocab: Set[str]) -> Tuple[int, int]:
    """정답 글자 중 어휘 밖(인식기가 원리상 맞힐 수 없는) 글자 수와 전체 수."""
    toks = list(ref)
    return sum(t not in vocab for t in toks), len(toks)
