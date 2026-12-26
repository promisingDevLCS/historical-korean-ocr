"""박스 매칭, 탐지 정밀도·재현율, 무시 영역.

매칭 규칙: IoU 행렬에서 IoU 가 큰 쌍부터 차례로 1:1 로 짝짓는 탐욕적 매칭(IoU ≥ thr).
  - 신뢰도 점수 없이도 결정적으로 같은 결과가 나온다 (같은 입력 → 같은 매칭).
  - COCO 는 예측을 점수 순으로 처리한다. 고정 conf 임계값에서의 P/R 을 보고하는 본 연구에서는
    차이가 거의 없지만, 논문에는 '점수 무관 IoU 내림차순 탐욕 매칭'이라고 명시한다.
  - 시간 O(NM log NM) (모든 쌍 정렬), 메모리 O(NM). 쪽당 글자 1,000개면 100만 쌍.

무시 영역: 정답 열 안의 큰 간격(라벨 없는 한자 의심 구간, aihub_parser.column_gaps).
  이 영역 안에 대부분(cover 이상) 들어간 예측은 매칭되지 않아도 오탐지로 세지 않고, CER 계산에서도 뺀다.
  라벨이 아예 없는 한자 열은 무시 영역으로 잡히지 않는다 (한계 — 논문 계획).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np


def as_boxes(boxes) -> np.ndarray:
    """(N,4) xyxy float 배열로 바꾼다. 빈 입력도 (0,4) 로."""
    a = np.asarray(boxes, dtype=np.float64)
    return a.reshape(-1, 4)


def iou_matrix(a, b) -> np.ndarray:
    a, b = as_boxes(a), as_boxes(b)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def greedy_match(iou: np.ndarray, thr: float = 0.5) -> List[Tuple[int, int]]:
    """IoU 내림차순 1:1 매칭. 반환: [(예측 인덱스, 정답 인덱스)] (예측 인덱스 오름차순)."""
    if iou.size == 0:
        return []
    pi, gi = np.nonzero(iou >= thr)
    order = np.argsort(-iou[pi, gi], kind="stable")
    used_p, used_g, pairs = set(), set(), []
    for k in order:
        p, g = int(pi[k]), int(gi[k])
        if p in used_p or g in used_g:
            continue
        used_p.add(p)
        used_g.add(g)
        pairs.append((p, g))
    return sorted(pairs)


def inside_fraction(boxes, regions) -> np.ndarray:
    """각 박스 면적 중 무시 영역들과 겹치는 최대 비율 (영역끼리 겹침은 무시)."""
    b, r = as_boxes(boxes), as_boxes(regions)
    if len(b) == 0:
        return np.zeros(0)
    if len(r) == 0:
        return np.zeros(len(b))
    ix = np.clip(np.minimum(b[:, None, 2], r[None, :, 2]) - np.maximum(b[:, None, 0], r[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(b[:, None, 3], r[None, :, 3]) - np.maximum(b[:, None, 1], r[None, :, 1]), 0, None)
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    frac = (ix * iy).max(axis=1)
    return np.divide(frac, area, out=np.zeros_like(frac), where=area > 0)


@dataclass(frozen=True)
class DetCounts:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    ignored: int = 0          # 무시 영역에 들어가 FP 로 세지 않은 예측 수

    def __add__(self, o: "DetCounts") -> "DetCounts":
        return DetCounts(self.tp + o.tp, self.fp + o.fp, self.fn + o.fn, self.ignored + o.ignored)

    @property
    def precision(self):
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else None

    @property
    def recall(self):
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else None

    @property
    def f1(self):
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p and r else None

    def as_dict(self, prefix: str = ""):
        return {f"{prefix}tp": self.tp, f"{prefix}fp": self.fp, f"{prefix}fn": self.fn,
                f"{prefix}ignored": self.ignored}


def detection_counts(pred, gt, thr: float = 0.5, ignore_regions=None, cover: float = 0.5,
                     ) -> Tuple[DetCounts, List[Tuple[int, int]]]:
    """탐지 TP/FP/FN. 매칭되지 않은 예측 중 무시 영역에 cover 이상 들어간 것은 FP 에서 뺀다."""
    pred, gt = as_boxes(pred), as_boxes(gt)
    pairs = greedy_match(iou_matrix(pred, gt), thr)
    matched_p = {p for p, _ in pairs}
    unmatched = [i for i in range(len(pred)) if i not in matched_p]
    ign = 0
    if unmatched and ignore_regions is not None and len(as_boxes(ignore_regions)):
        ign = int((inside_fraction(pred[unmatched], ignore_regions) >= cover).sum())
    return DetCounts(len(pairs), len(unmatched) - ign, len(gt) - len(pairs), ign), pairs


def ignore_mask(boxes, regions, cover: float = 0.5) -> np.ndarray:
    """True = 무시 영역 안 (평가에서 뺄 예측)."""
    return inside_fraction(boxes, regions) >= cover
