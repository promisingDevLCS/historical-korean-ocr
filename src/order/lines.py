"""안 A — 라인 탐지 박스 기반 읽기 순서 (논문 계획, 2026-10-23 결정).

절차
  1. 배정: 글자 중심이 '라인 박스를 글자 크기 절반만큼 넓힌 영역' 안에 있으면 그 라인 후보.
     후보가 여럿이면 가로 중심이 가장 가까운 라인. 후보가 없으면 고아(orphan) 글자.
  2. 고아 글자: 각자 한 글자짜리 가상 라인이 된다 (지우지 않는다 — 지우면 정렬이 아니라 탐지 결과를 바꾸게 됨).
  3. 라인 순서: 세로 띠(band)로 묶은 뒤, 띠는 오른쪽→왼쪽, 띠 안은 위→아래.
     띠 = 가로로 많이 겹치고(좁은 쪽 너비의 band_overlap 이상) 세로로는 거의 안 겹치는 라인들
     (한 열이 공격·그림 등으로 끊겨 두 라인으로 탐지된 경우를 한 열로 읽기 위함).
     띠 배정은 오른쪽 라인부터 탐욕적으로 한다 — 쪽 전체를 가로지르는 넓은 라인(제목 등)이 여러 열을
     하나로 잇지 않도록 연쇄(union) 하지 않는다.
  4. 라인 안: 글자 중심 y 오름차순.

라인 박스가 없으면(탐지 0개) 모든 글자가 고아 → 결과는 '중심 x 내림차순, 같은 x 면 y' 와 같아진다.
복잡도: 배정 O(n·L), 띠 O(L²), 정렬 O(n log n). 메모리 O(n·L) (n 글자, L 라인).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np


@dataclass
class LineOrder:
    order: List[int]                 # 읽기 순서의 글자 인덱스
    line_of: np.ndarray              # 글자별 배정 라인 (-1 = 고아)
    line_order: List[int]            # 읽기 순서의 라인 인덱스 (고아 가상 라인 제외)
    n_orphan: int


def _bands(lines: np.ndarray, band_overlap: float, y_overlap_max: float) -> List[List[int]]:
    L = len(lines)
    cx = (lines[:, 0] + lines[:, 2]) / 2
    w = lines[:, 2] - lines[:, 0]
    h = lines[:, 3] - lines[:, 1]
    bands: List[List[int]] = []
    for i in sorted(range(L), key=lambda i: -cx[i]):
        placed = False
        for band in bands:
            ok = True
            for j in band:
                xo = min(lines[i, 2], lines[j, 2]) - max(lines[i, 0], lines[j, 0])
                yo = min(lines[i, 3], lines[j, 3]) - max(lines[i, 1], lines[j, 1])
                if xo < band_overlap * min(w[i], w[j]) or yo > y_overlap_max * min(h[i], h[j]):
                    ok = False
                    break
            if ok:
                band.append(i)
                placed = True
                break
        if not placed:
            bands.append([i])
    return bands


def order_by_lines(chars: np.ndarray, lines: np.ndarray, *, band_overlap: float = 0.5,
                   y_overlap_max: float = 0.3, pad_ratio: float = 0.5,
                   char_size: Optional[float] = None) -> LineOrder:
    """chars: (n,4), lines: (L,4) xyxy (같은 좌표계). pad_ratio × 글자 크기 중앙값만큼 라인 박스를 넓혀 배정한다."""
    c = np.asarray(chars, float).reshape(-1, 4)
    ln = np.asarray(lines, float).reshape(-1, 4)
    n, L = len(c), len(ln)
    if n == 0:
        return LineOrder([], np.zeros(0, int), [], 0)
    cx = (c[:, 0] + c[:, 2]) / 2
    cy = (c[:, 1] + c[:, 3]) / 2
    if L:
        if char_size is None:
            char_size = float(np.median(np.maximum(c[:, 2] - c[:, 0], c[:, 3] - c[:, 1])))
        p = pad_ratio * char_size
        inside = ((cx[:, None] >= ln[None, :, 0] - p) & (cx[:, None] <= ln[None, :, 2] + p) &
                  (cy[:, None] >= ln[None, :, 1] - p) & (cy[:, None] <= ln[None, :, 3] + p))
        dist = np.abs(cx[:, None] - (ln[None, :, 0] + ln[None, :, 2]) / 2)
        dist[~inside] = np.inf
        line_of = np.where(np.isfinite(dist.min(axis=1)), dist.argmin(axis=1), -1)
    else:
        line_of = np.full(n, -1)

    # 띠 단위 정렬. 고아 글자는 자기 박스를 라인으로 하는 가상 라인으로 띠 구성에 참여시킨다
    used = sorted(set(int(k) for k in line_of if k >= 0))
    orphans = [int(i) for i in np.nonzero(line_of < 0)[0]]
    units = [("line", k) for k in used] + [("orphan", i) for i in orphans]
    ub = np.array([ln[k] if t == "line" else c[k] for t, k in units], float).reshape(-1, 4)
    order: List[int] = []
    line_order: List[int] = []
    members = {k: [] for k in used}
    for i in range(n):
        if line_of[i] >= 0:
            members[int(line_of[i])].append(i)
    for band in _bands(ub, band_overlap, y_overlap_max):
        for u in sorted(band, key=lambda u: ub[u, 1]):
            t, k = units[u]
            if t == "line":
                line_order.append(k)
                order += sorted(members[k], key=lambda i: cy[i])
            else:
                order.append(k)
    return LineOrder(order, line_of.astype(int), line_order, len(orphans))


def order_lines_only(lines: np.ndarray, *, band_overlap: float = 0.5, y_overlap_max: float = 0.3) -> List[int]:
    """라인 박스만으로 읽기 순서 (RQ2 라인 인식기용): order_by_lines 와 같은 띠 규칙 — 띠는 오른쪽→왼쪽, 띠 안은 위→아래.

    글자 배정 단계가 없을 뿐 띠 묶기·정렬은 안 A 와 같다 → RQ2 비교에서 라인 순서 규칙을 두 파이프라인이 공유한다.
    """
    ln = np.asarray(lines, float).reshape(-1, 4)
    out: List[int] = []
    for band in _bands(ln, band_overlap, y_overlap_max):
        out += sorted(band, key=lambda u: ln[u, 1])
    return out
