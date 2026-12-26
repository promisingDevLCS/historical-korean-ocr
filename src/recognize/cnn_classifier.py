"""글자 분류 CNN — 선행 프로젝트 cnn_classifier.py 이식본 (구조 동일).

구조를 한 글자도 바꾸지 않았다. 따라서 선행 프로젝트 체크포인트
(checkpoints/classifier/cnn/best_model.pt)를 strict=True 로 그대로 불러올 수 있고,
기준선(S0~S2)을 재학습 없이 재현할 수 있다.

    입력 1×64×64 → [Conv3×3-BN-ReLU-MaxPool] ×2 → Conv3×3-BN-ReLU → AdaptiveAvgPool(4×4)
    → FC 2048→512 → ReLU → Dropout(0.3) → FC 512→클래스 수

파라미터 수 (769 클래스): 합성곱 약 9.3만 + FC1 약 105만 + FC2 약 39만 ≈ 153만 (약 6MB, float32).
연산량은 첫 두 블록이 지배하며 64×64 입력 한 장에 수십 MFLOPs 수준이다.

선행 프로젝트 대비 수정 사항
---------------------------------------------------------------
1. 설정 파일을 내부에서 열지 않고 dropout 등을 인자로 받는다.
2. 추론 전처리(preprocess_crops)를 이 모듈에 함께 둔다. 기존에는 albumentations 의
   Resize(64,64) + Normalize(0.5, 0.5) 였고, 같은 연산을 numpy 로 재현했다
   (가로세로 비율을 무시하고 늘이는 리사이즈까지 동일).
3. 배치 추론 predict() 를 추가했다. 기존 파이프라인은 글자마다 한 장씩 분류했다.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn


class CNNClassifier(nn.Module):
    def __init__(self, num_classes: int, in_channels: int = 1, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),      # 입력 크기와 무관하게 4×4 로 고정
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def load_cnn(ckpt_path: str | Path, num_classes: int, device: str = "cpu",
             in_channels: int = 1, dropout: float = 0.3) -> CNNClassifier:
    """state_dict 체크포인트를 불러온다. 구조가 다르면 strict 로딩이 즉시 실패한다."""
    model = CNNClassifier(num_classes, in_channels=in_channels, dropout=dropout)
    state = torch.load(str(ckpt_path), map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def preprocess_crops(crops: Sequence[np.ndarray], size: int = 64,
                     mean: float = 0.5, std: float = 0.5) -> torch.Tensor:
    """글자 crop 목록 → (N, 1, size, size) 텐서. 선행 프로젝트 학습 변환과 동일.

    Resize 는 albumentations 기본값과 같은 쌍선형 보간(INTER_LINEAR),
    정규화는 (x/255 − mean)/std.
    """
    batch = np.empty((len(crops), 1, size, size), dtype=np.float32)
    for i, c in enumerate(crops):
        if c.ndim == 3:
            c = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
        r = cv2.resize(c, (size, size), interpolation=cv2.INTER_LINEAR)
        batch[i, 0] = (r.astype(np.float32) / 255.0 - mean) / std
    return torch.from_numpy(batch)


@torch.no_grad()
def predict(model: CNNClassifier, crops: Sequence[np.ndarray], device: str = "cpu",
            batch_size: int = 256) -> Tuple[np.ndarray, np.ndarray]:
    """배치 추론. (예측 클래스 ID (N,), softmax 확률 행렬 (N, C)) 을 돌려준다.

    메모리: 확률 행렬이 N×C×4 바이트다 (쪽당 400자 × 769 클래스 ≈ 1.2MB).
    """
    model.eval()
    probs_all: List[np.ndarray] = []
    for s in range(0, len(crops), batch_size):
        x = preprocess_crops(crops[s:s + batch_size]).to(device)
        probs_all.append(torch.softmax(model(x), dim=1).cpu().numpy())
    if not probs_all:
        return np.zeros(0, dtype=int), np.zeros((0, 0), dtype=np.float32)
    probs = np.concatenate(probs_all)
    return probs.argmax(axis=1), probs
