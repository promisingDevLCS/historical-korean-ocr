"""읽기 순서 지표 — 켄달 순위 상관 τ.

정의: 예측 글자와 정답 글자를 IoU 로 짝지은 뒤, 예측 순서대로 나열한 정답 순번 수열 s 에 대해
    τ = 1 - 4·inv(s) / (n(n-1))
inv(s) 는 뒤집힌 쌍(i<j 인데 s_i > s_j)의 수. 순열이므로 동률이 없어 τ-a 와 τ-b 가 같다.
τ = 1 이면 짝지어진 글자의 순서가 완전히 일치, -1 이면 완전히 반대.

주의: τ 는 **짝지어진 글자만** 본다. 탐지가 글자를 많이 놓쳐도 τ 는 높게 나올 수 있으므로
짝지은 비율(coverage)을 함께 보고해야 한다.

복잡도: 병합 정렬로 뒤집힌 쌍을 세므로 O(n log n) 시간, O(n) 메모리.
scipy.stats.kendalltau 를 쓰지 않는 이유: 로컬 에서 scipy 일부 DLL 이 차단된 적이 있다(로그 10-15).
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple


def count_inversions(seq: Sequence[int]) -> int:
    a = list(seq)
    n = len(a)
    inv = 0
    width = 1
    buf = a[:]
    while width < n:                       # 반복형 병합 정렬 (재귀 깊이 문제 없음)
        for lo in range(0, n, 2 * width):
            mid, hi = min(lo + width, n), min(lo + 2 * width, n)
            i, j, k = lo, mid, lo
            while i < mid and j < hi:
                if a[i] <= a[j]:
                    buf[k] = a[i]; i += 1
                else:
                    buf[k] = a[j]; j += 1
                    inv += mid - i
                k += 1
            buf[k:hi] = a[i:mid] + a[j:hi]
        a, buf = buf, a
        width *= 2
    return inv


def kendall_tau(seq: Sequence[int]) -> Optional[float]:
    """서로 다른 정수 수열이 오름차순과 얼마나 같은 순서인지. 원소 2개 미만이면 None."""
    n = len(seq)
    if n < 2:
        return None
    return 1.0 - 4.0 * count_inversions(seq) / (n * (n - 1))


def order_from_pairs(pairs: List[Tuple[int, int]]) -> List[int]:
    """(예측 인덱스, 정답 인덱스) 쌍 → 예측 순서대로 정렬한 정답 인덱스 수열."""
    return [g for _, g in sorted(pairs)]
