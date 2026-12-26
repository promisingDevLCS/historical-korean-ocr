"""RQ2 — 세로 라인 입력 CRNN + CTC 인식기 (Shi et al., CRNN 구조를 따른 축소판; 10-27 기여 보강 실험 B).

입력: 세로 라인 크롭(그레이, 위→아래가 읽기 방향)을 가로 폭 W=48 로 맞춰 비율 유지 리사이즈 → (1, H, 48).
  세로쓰기라 회전하지 않고, CNN 이 폭 방향을 1 로 접고 높이 방향을 시간축(T = H/4)으로 쓴다.
구조:
  [Conv 64 → MaxPool 2×2] → [Conv 128 → MaxPool 2×2] → [Conv 256 ×2 → MaxPool (1×2)] → [Conv 384 ×2 → MaxPool (1×2)]
  → 폭 평균 → (T, B, 384) → BiLSTM 2층(은닉 256) → Linear → 클래스 C+1 (마지막 = CTC blank).
  (모든 Conv 3×3 + BN + ReLU.) 파라미터 약 680만 (C = 1,366). 높이 방향 축소 4배 → 글자 높이 48px 이면 글자당 약 12 프레임.
CTC: torch.nn.functional.ctc_loss (log_softmax 는 float32 로 계산, zero_infinity=True). 복호화는 최적 경로(greedy):
  프레임별 argmax → 연속 중복 제거 → blank 제거. O(T·C).
라인 크롭 규칙 (line_crop, 학습·추론 공통):
  박스를 int 절사·클립 → 폭 배율 s = W/w, 높이도 같은 배율(가로세로 비율 유지), 높이가 max_h 를 넘으면 높이만 max_h 로 압축.
  둘레 margin 화소(목표 해상도 기준)의 문맥을 붙여 저장 → 학습 때 박스 흔들기, 평가 때 가운데(core)만 사용.
  축소는 INTER_AREA (라인 폭 100~200px → 48px 는 2~4배 축소라 쌍선형은 계단 현상).
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn

WIDTH = 48
MARGIN = 8
MAX_H = 1920          # 40 글자 × 48px. 넘으면 높이 압축 (빌드 스크립트가 개수를 기록)


def line_crop(gray: np.ndarray, box: Sequence[float], width: int = WIDTH, margin: int = MARGIN,
              max_h: int = MAX_H) -> Optional[np.ndarray]:
    """세로 라인 박스(xyxy, 이미지 좌표) → (H+2m, W+2m) uint8. 가운데 [m:-m, m:-m] 이 박스. 빈 박스면 None."""
    Hi, Wi = gray.shape[:2]
    x1, y1 = max(0, int(box[0])), max(0, int(box[1]))
    x2, y2 = min(Wi, int(box[2])), min(Hi, int(box[3]))
    if x2 <= x1 or y2 <= y1:
        return None
    w, h = x2 - x1, y2 - y1
    sx = width / w
    H = max(4, int(round(h * sx)))
    if H > max_h:
        H = max_h
    sy = H / h
    ex, ey = margin / sx, margin / sy                      # 원본 화소 단위 여백
    X1, X2 = int(np.floor(x1 - ex)), int(np.ceil(x2 + ex))
    Y1, Y2 = int(np.floor(y1 - ey)), int(np.ceil(y2 + ey))
    pad = (max(0, -Y1), max(0, Y2 - Hi), max(0, -X1), max(0, X2 - Wi))
    reg = gray[max(0, Y1):min(Hi, Y2), max(0, X1):min(Wi, X2)]
    if any(pad):
        reg = cv2.copyMakeBorder(reg, *pad, cv2.BORDER_REPLICATE)
    return cv2.resize(reg, (width + 2 * margin, H + 2 * margin), interpolation=cv2.INTER_AREA)


def core(x: np.ndarray, margin: int = MARGIN) -> np.ndarray:
    return x[margin:x.shape[0] - margin, margin:x.shape[1] - margin]


def _cbr(i, o):
    return [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True)]


class CRNN(nn.Module):
    def __init__(self, num_classes: int, width_mult: float = 1.0, hidden: int = 256):
        super().__init__()
        c = [max(8, int(v * width_mult)) for v in (64, 128, 256, 384)]
        self.cnn = nn.Sequential(
            *_cbr(1, c[0]), nn.MaxPool2d(2, 2),
            *_cbr(c[0], c[1]), nn.MaxPool2d(2, 2),
            *_cbr(c[1], c[2]), *_cbr(c[2], c[2]), nn.MaxPool2d((1, 2), (1, 2)),
            *_cbr(c[2], c[3]), *_cbr(c[3], c[3]), nn.MaxPool2d((1, 2), (1, 2)),
        )
        self.rnn = nn.LSTM(c[3], hidden, num_layers=2, bidirectional=True, dropout=0.2)
        self.fc = nn.Linear(2 * hidden, num_classes + 1)
        self.blank = num_classes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B,1,H,W) → 로짓 (T,B,C+1), T = H/4."""
        f = self.cnn(x).mean(dim=3)                 # (B, C, T)
        f = f.permute(2, 0, 1)                      # (T, B, C)
        y, _ = self.rnn(f)
        return self.fc(y)


def greedy_decode(logits: torch.Tensor, lengths: Sequence[int], blank: int) -> List[List[int]]:
    """(T,B,C) → 배치별 클래스 id 열 (중복 제거·blank 제거)."""
    best = logits.argmax(dim=2).cpu().numpy()       # (T, B)
    out = []
    for b, L in enumerate(lengths):
        seq, prev = [], -1
        for t in range(int(L)):
            k = int(best[t, b])
            if k != prev and k != blank:
                seq.append(k)
            prev = k
        out.append(seq)
    return out


def to_batch(imgs: Sequence[np.ndarray], mean: float = 0.5, std: float = 0.5) -> Tuple[torch.Tensor, List[int]]:
    """폭이 같은 (H_i, W) uint8 목록 → (B,1,Hmax,W) 정규화 텐서(아래쪽을 흰색으로 채움), 프레임 길이 H_i//4."""
    H = max(int(np.ceil(i.shape[0] / 4) * 4) for i in imgs)
    W = imgs[0].shape[1]
    x = np.full((len(imgs), 1, H, W), 255, np.uint8)
    for k, im in enumerate(imgs):
        x[k, 0, :im.shape[0]] = im
    t = (torch.from_numpy(x).float() / 255.0 - mean) / std
    return t, [max(1, im.shape[0] // 4) for im in imgs]


@torch.no_grad()
def recognize_lines(model: CRNN, gray: np.ndarray, boxes: Sequence[Sequence[float]], device: str = "cpu",
                    batch: int = 32) -> List[List[int]]:
    """라인 박스들 → 라인별 클래스 id 열 (추론 경로: line_crop → core → 높이순 배치 → greedy)."""
    model.eval()
    crops = [line_crop(gray, b) for b in boxes]
    idx = [i for i, c in enumerate(crops) if c is not None]
    out: List[List[int]] = [[] for _ in boxes]
    order = sorted(idx, key=lambda i: crops[i].shape[0])
    for s in range(0, len(order), batch):
        ii = order[s:s + batch]
        x, lens = to_batch([core(crops[i]) for i in ii])
        dec = greedy_decode(model(x.to(device)).float(), lens, model.blank)
        for i, d in zip(ii, dec):
            out[i] = d
    return out
