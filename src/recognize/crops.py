"""인식기 학습용 글자 크롭 — 추론(eval_e2e.recognize_cnn + preprocess_crops)과 같은 규칙으로 자른다.

추론 규칙 (기준)
  1. 쪽 이미지를 컬러로 읽고 cv2.cvtColor(BGR2GRAY) — IMREAD_GRAYSCALE 로 바로 읽으면 JPEG 디코더의
     회색 변환이 달라 화소값이 미세하게 다를 수 있어 쓰지 않는다.
  2. 박스 좌표를 int 절사 후 이미지 경계로 클립 (선행 크롭 규칙).
  3. 크롭을 가로세로 비율 무시하고 64×64 로 쌍선형(INTER_LINEAR) 리사이즈.

저장 형식: 박스가 가운데 64×64 를 차지하고 둘레에 margin 화소(기본 4)의 문맥을 더한 (64+2m)² 영상.
  - 가운데 [m:m+64, m:m+64] = 추론 입력과 (보간 정밀도 차이를 빼면) 같은 영상 → 검증·평가에 그대로 쓴다.
  - 학습 때는 둘레 문맥을 이용해 박스를 조금 흔든다(jitter_batch) — 탐지 박스가 정답 박스와 어긋나는 상황 모사.
  구현: cv2.resize 의 좌표 대응 src = x1 + (u + 0.5)·(w/64) − 0.5 를 그대로 아핀 행렬로 옮겨
  cv2.warpAffine(WARP_INVERSE_MAP) 한 번으로 만든다. 이미지 밖은 BORDER_REPLICATE.
  차이: resize 는 박스 경계에서 박스 안쪽 화소로 고정(clamp)하고, warpAffine 은 박스 밖 실제 화소를 보간하며,
  보간 계수 정밀도도 다르다(1/32 화소). 차이는 가장자리 한 줄 수준 (tests/test_crops.py 에서 확인).

복잡도: 크롭 하나 O(S²) (S = 64+2m), 메모리 S² 바이트 (72² = 5,184 B).
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

SIZE = 64
MARGIN = 4
STORE = SIZE + 2 * MARGIN


def int_box(box: Sequence[float], W: int, H: int) -> Optional[Tuple[int, int, int, int]]:
    """추론과 같은 정수화: int 절사 후 경계 클립. 빈 박스면 None."""
    x1, y1, x2, y2 = box
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(W, int(x2)), min(H, int(y2))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def crop_padded(gray: np.ndarray, box: Sequence[float], size: int = SIZE, margin: int = MARGIN) -> Optional[np.ndarray]:
    """gray (H,W) uint8 에서 box(xyxy, 이미지 좌표)를 잘라 (size+2m)² uint8 로 돌려준다. 빈 박스면 None."""
    H, W = gray.shape[:2]
    ib = int_box(box, W, H)
    if ib is None:
        return None
    x1, y1, x2, y2 = ib
    sx, sy = (x2 - x1) / size, (y2 - y1) / size
    M = np.array([[sx, 0.0, x1 + (0.5 - margin) * sx - 0.5],
                  [0.0, sy, y1 + (0.5 - margin) * sy - 0.5]], np.float64)
    S = size + 2 * margin
    return cv2.warpAffine(gray, M, (S, S), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


def center(x: np.ndarray, size: int = SIZE, margin: int = MARGIN) -> np.ndarray:
    """저장 크롭 (..., S, S) → 가운데 (..., size, size). 검증·평가 입력."""
    return x[..., margin:margin + size, margin:margin + size]


def jitter_batch(x, *, scale: float = 0.08, shift_px: float = 3.0, photo: float = 0.15,
                 generator=None, size: int = SIZE, margin: int = MARGIN):
    """학습용 증강 (GPU 에서 배치 단위). x: (B,1,S,S) float 0~255 텐서 → (B,1,size,size) float 0~255.

    - 박스 흔들기: 가로·세로 배율 각각 U[1−scale, 1+scale], 이동 U[−shift_px, +shift_px] 화소(64 기준).
      창이 저장 영역(S)을 넘으면 경계 화소를 복제한다(padding_mode='border').
    - 명암: 대비 c ~ U[1−photo, 1+photo] (영상 평균 기준), 밝기 b ~ U[−photo, +photo]·64.
    - 좌우·상하 반전은 하지 않는다 (글자 모양이 바뀜).
    항등 매개변수(배율 1, 이동 0)이면 결과는 center(x) 와 정확히 같다 (affine_grid, align_corners=False).
    """
    import torch
    import torch.nn.functional as F

    B, S = x.shape[0], x.shape[-1]
    dev = x.device

    def U(lo, hi):
        return torch.rand(B, generator=generator, device="cpu").to(dev) * (hi - lo) + lo

    k = size / S
    sxs, sys_ = U(1 - scale, 1 + scale), U(1 - scale, 1 + scale)
    tx, ty = U(-shift_px, shift_px) * 2 / S, U(-shift_px, shift_px) * 2 / S
    theta = torch.zeros(B, 2, 3, device=dev, dtype=x.dtype)
    theta[:, 0, 0], theta[:, 1, 1] = k * sxs, k * sys_
    theta[:, 0, 2], theta[:, 1, 2] = tx, ty
    grid = F.affine_grid(theta, (B, 1, size, size), align_corners=False)
    out = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
    if photo > 0:
        c = U(1 - photo, 1 + photo).view(B, 1, 1, 1)
        b = (U(-photo, photo) * 64).view(B, 1, 1, 1)
        m = out.mean(dim=(2, 3), keepdim=True)
        out = ((out - m) * c + m + b).clamp(0, 255)
    return out


def normalize(x, mean: float = 0.5, std: float = 0.5):
    """0~255 → (x/255 − mean)/std. preprocess_crops 와 같은 정규화."""
    return (x / 255.0 - mean) / std
