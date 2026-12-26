"""기울기 보정 — 좌표가 바뀌는 기하 변환이라 photometric 경로(paths.py)와 분리했다.

선행 프로젝트 대비 수정 사항
---------------------------------------------------------------
1. [버그 수정] 기존 코드는 np.where() 가 돌려주는 (행, 열) = (y, x) 좌표를 그대로
   cv2.minAreaRect 에 넣었다. minAreaRect 는 (x, y) 를 기대하므로 축이 뒤바뀌어
   각도 부호와 기준축이 틀어진다. 여기서는 (x, y) 순서로 넘긴다.
2. OpenCV 4.5.1 이후 minAreaRect 의 각도 범위는 (0, 90] 이다. 기존 코드는 예전 규약
   [-90, 0) 을 가정했다. 여기서는 어떤 규약이든 (-45, 45] 로 정규화한다.
3. 회전 행렬을 함께 돌려주어, 라벨 BBox 도 같은 변환으로 옮길 수 있게 했다.
   (기존에는 추론 때만 이미지를 회전시켜 라벨 좌표계와 어긋났다.)

기울기 추정 O(HW) (전경 픽셀 수집) + O(N log N) (볼록 껍질, N 은 전경 픽셀 수).
"""
from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np


def estimate_skew(gray: np.ndarray, max_angle: float = 10.0,
                  dark_thresh: int = 128) -> Optional[float]:
    """글자(어두운) 픽셀 전체를 감싸는 최소 회전 사각형의 각도로 기울기를 추정한다.

    반환: 이미지를 바로 세우기 위해 돌려야 할 각도(도, 반시계 +).
          전경이 너무 적거나 |각도| > max_angle 이면 None (오검출 방지).
    """
    ys, xs = np.where(gray < dark_thresh)
    if len(xs) < 100:
        return None
    pts = np.column_stack([xs, ys]).astype(np.float32)        # (x, y) 순서
    angle = cv2.minAreaRect(pts)[-1]
    while angle > 45:                                          # 규약 정규화 → (-45, 45]
        angle -= 90
    while angle <= -45:
        angle += 90
    if abs(angle) > max_angle:
        return None
    return float(angle)


def rotate(image: np.ndarray, angle: float, border_value: int = 255
           ) -> Tuple[np.ndarray, np.ndarray]:
    """이미지 중심 기준 회전. (회전된 이미지, 2×3 아핀 행렬)을 반환한다."""
    h, w = image.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    out = cv2.warpAffine(image, m, (w, h), flags=cv2.INTER_CUBIC,
                         borderMode=cv2.BORDER_CONSTANT,
                         borderValue=(border_value,) * 3 if image.ndim == 3 else border_value)
    return out, m


def transform_boxes(boxes_xyxy: np.ndarray, m: np.ndarray) -> np.ndarray:
    """축 정렬 BBox (N, 4) 를 아핀 행렬로 옮긴 뒤 다시 축 정렬 외접 사각형으로 만든다.

    회전 후 외접 사각형은 원래보다 약간 커진다 (|각도| ≤ 10° 에서 변 길이 최대 약 17% 증가).
    """
    if len(boxes_xyxy) == 0:
        return boxes_xyxy.reshape(0, 4)
    b = np.asarray(boxes_xyxy, dtype=np.float64)
    corners = np.stack([
        b[:, [0, 1]], b[:, [2, 1]], b[:, [2, 3]], b[:, [0, 3]],
    ], axis=1)                                                  # (N, 4, 2)
    ones = np.ones((*corners.shape[:2], 1))
    moved = np.concatenate([corners, ones], axis=2) @ m.T       # (N, 4, 2)
    return np.concatenate([moved.min(axis=1), moved.max(axis=1)], axis=1)


def deskew(image: np.ndarray, max_angle: float = 10.0
           ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """기울기를 추정해 보정한다. 보정하지 않았으면 행렬 자리에 None 을 돌려준다."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    angle = estimate_skew(gray, max_angle=max_angle)
    if angle is None or abs(angle) < 1e-3:
        return image, None
    return rotate(image, angle)
