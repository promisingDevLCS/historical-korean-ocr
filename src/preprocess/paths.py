"""전처리 경로 P0 / P1 / P2 와 RQ3 용 이미지 통계량 — 선행 프로젝트 preprocess.py 의 수정 이식본.

경로 정의 (논문 계획)
    P0 : 그레이스케일 + 가우시안 블러(3×3)              — "원본 유지"
    P1 : P0 + CLAHE(clip 2.0, 8×8 타일)                — 대비 보정
    P2 : P1 + Sauvola 이진화(창 25, k 0.2) + 형태학 열림·닫힘(2×2)
파라미터는 선행 프로젝트 값을 그대로 유지했다 (기준선 재현을 위해).

선행 프로젝트 대비 수정 사항
---------------------------------------------------------------
1. [버그 수정] 학습-추론 불일치: 기존에는 탐지기·분류기를 *원본* 이미지로 학습하고,
   추론 때만 CLAHE·Sauvola·기울기 보정·640 패딩 리사이즈를 적용했다. 이제 경로는
   apply_path() 하나로만 정의되며, 학습 데이터 생성과 추론에 같은 함수를 써야 한다.
2. 모든 경로는 **이미지 크기를 바꾸지 않는다**. 따라서 라벨 좌표를 변환할 필요가 없다.
   기존의 640×640 패딩 리사이즈는 제거했다. 리사이즈는 YOLO 가 내부에서 수행하며,
   미리 줄이면 4,900px 쪽 이미지의 획 정보가 두 번 손실된다.
3. 기울기 보정은 좌표를 바꾸는 기하 변환이므로 geometry.py 로 분리했다 (기본 꺼짐).
4. RQ3 경로 선택에 쓸 통계량 image_stats() 를 추가했다.
5. [2026-10-15] 국소 엔트로피를 skimage.filters.rank.entropy 대신 OpenCV 로 직접 계산한다.
   skimage.filters.rank 는 import 시 scipy.spatial 의 DLL 을 불러오는데, 로컬(Windows 스마트 앱
   컨트롤)가 이 DLL 을 차단했다. 장비마다 다른 구현을 쓰면 RQ3 특징값이 달라지므로 모든 장비에서
   같은 구현(local_entropy)만 쓴다.

복잡도 (H×W 이미지): 블러·CLAHE O(HW), Sauvola 는 적분 영상 기반 O(HW),
국소 엔트로피는 축소 영상(H'×W')에서 밝기 구간 B 개마다 상자 필터 1회 → O(B·H'W').
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import cv2
import numpy as np

PATH_IDS = ("P0", "P1", "P2")


@dataclass(frozen=True)
class PreprocessParams:
    gaussian_ksize: int = 3
    clahe_clip_limit: float = 2.0
    clahe_tile_grid: int = 8
    sauvola_window: int = 25
    sauvola_k: float = 0.2
    morph_kernel: int = 2

    @classmethod
    def from_config(cls, cfg: Dict) -> "PreprocessParams":
        p = cfg.get("preprocess", {})
        return cls(
            gaussian_ksize=p.get("gaussian_ksize", 3),
            clahe_clip_limit=p.get("clahe", {}).get("clip_limit", 2.0),
            clahe_tile_grid=p.get("clahe", {}).get("tile_grid", 8),
            sauvola_window=p.get("sauvola", {}).get("window_size", 25),
            sauvola_k=p.get("sauvola", {}).get("k", 0.2),
            morph_kernel=p.get("morph_kernel", 2),
        )


# ── 단위 연산 ────────────────────────────────────────────────

def to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    if image.shape[2] == 1:
        return image[:, :, 0]
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def denoise(gray: np.ndarray, ksize: int = 3) -> np.ndarray:
    return cv2.GaussianBlur(gray, (ksize, ksize), 0)


def clahe(gray: np.ndarray, clip_limit: float = 2.0, tile_grid: int = 8) -> np.ndarray:
    """국소 히스토그램 평활화. 조명이 고르지 않은 고문헌에서 대비를 국소적으로 올린다."""
    op = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid, tile_grid))
    return op.apply(gray)


def sauvola(gray: np.ndarray, window: int = 25, k: float = 0.2) -> np.ndarray:
    """Sauvola 이진화. 임계값 T = m·(1 + k·(s/R − 1)) 을 창마다 계산한다 (m 평균, s 표준편차).

    결과: 글자 0(검정), 배경 255(흰색).
    """
    from skimage.filters import threshold_sauvola

    thresh = threshold_sauvola(gray, window_size=window, k=k)
    return ((gray > thresh).astype(np.uint8)) * 255


def morph_clean(binary: np.ndarray, ksize: int = 2) -> np.ndarray:
    """열림(작은 점 잡음 제거) 후 닫힘(획 안의 작은 구멍 메움)."""
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (ksize, ksize))
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    return cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)


# ── 경로 ─────────────────────────────────────────────────────

def apply_path(image: np.ndarray, path_id: str,
               params: PreprocessParams = PreprocessParams()) -> np.ndarray:
    """전처리 경로를 적용한다. 출력은 입력과 같은 크기의 uint8 그레이 영상 (H, W).

    학습 데이터 생성과 추론에서 반드시 같은 path_id 로 이 함수를 호출해야 한다.
    """
    if path_id not in PATH_IDS:
        raise ValueError(f"알 수 없는 경로: {path_id} (가능: {PATH_IDS})")

    out = denoise(to_gray(image), params.gaussian_ksize)               # P0
    if path_id in ("P1", "P2"):
        out = clahe(out, params.clahe_clip_limit, params.clahe_tile_grid)  # P1
    if path_id == "P2":
        out = sauvola(out, params.sauvola_window, params.sauvola_k)
        out = morph_clean(out, params.morph_kernel)                     # P2
    return out


def to_model_input(gray: np.ndarray) -> np.ndarray:
    """YOLO 는 3채널을 기대하므로 그레이를 같은 값 3채널로 복제한다."""
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


# ── RQ3: 경로 선택용 통계량 ──────────────────────────────────

def local_entropy(gray: np.ndarray, radius: int = 5, bins: int = 32) -> np.ndarray:
    """픽셀마다 (2r+1)×(2r+1) 정사각 창 안 밝기 분포의 섀넌 엔트로피(비트).

    밝기 0~255 를 bins 개 구간으로 양자화한 뒤, 구간별 지시 영상(해당 구간이면 1)을 상자 필터로
    더해 창 안 빈도 c_b 를 얻는다. 창이 영상 밖으로 나가는 가장자리에서는 영상 안 픽셀만 센다
    (BORDER_CONSTANT 0 + 실제 픽셀 수 n 으로 정규화).

        H(x) = -Σ_b p_b log2 p_b ,   p_b = c_b(x) / n(x)

    256 구간 대신 32 구간을 쓰는 이유: 창 안 표본이 (2·5+1)² = 121개뿐이라 256 구간이면 대부분의
    구간이 0~1회로 채워져 엔트로피가 log2(121)≈6.9 근처에서 포화한다. 32 구간이면 최댓값 5 비트로
    여유가 있고, 상자 필터 횟수도 8배 적다.

    시간 O(B·HW) — 상자 필터는 적분 영상 방식이라 창 크기와 무관. 메모리 O(HW) float32 배열 3~4개.
    """
    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError("local_entropy 는 uint8 그레이 영상만 받는다")
    k = 2 * radius + 1
    q = (gray.astype(np.uint16) * bins >> 8).astype(np.uint8)          # 0 … bins-1
    box = dict(ddepth=-1, ksize=(k, k), normalize=False, borderType=cv2.BORDER_CONSTANT)
    inv_n = 1.0 / cv2.boxFilter(np.ones(q.shape, np.float32), **box)
    h = np.zeros(q.shape, np.float32)
    for b in np.unique(q):                                              # 실제로 나온 구간만
        p = cv2.boxFilter((q == b).astype(np.float32), **box)
        np.multiply(p, inv_n, out=p)
        np.clip(p, 1e-12, 1.0, out=p)                                   # log2(0) 회피 + 부동소수 음수 제거
        h -= p * np.log2(p)                                             # p=1e-12 항은 약 4e-11 로 무시 가능
    return h


def image_stats(image: np.ndarray, downscale: float = 0.25,
                entropy_radius: int = 5, entropy_bins: int = 32) -> Dict[str, float]:
    """입력만으로 계산하는 열화 통계량 f = (σ, H̄, ρ). 정답을 참조하지 않는다.

    std          : 명암 표준편차 σ — 전역 대비. 작을수록 저대비.
    entropy      : 국소 엔트로피 평균 H̄ (비트, local_entropy) — 질감·잡음·번짐의 양.
    fg_ratio     : Otsu 임계값 기준 전경(어두운 픽셀) 비율 ρ — 먹 번짐이 크면 커진다.

    국소 엔트로피는 비용이 커서 축소 영상에서 계산한다. 축소 비율과 반경은
    결과 보고 시 함께 기록해야 한다 (재현성).

    주의: 일부 권(예: 한조삼성기봉, 1920×1080)은 펼친 양면을 검은 배경 위에서 캡처한
    이미지라 테두리의 검은 영역이 σ 와 ρ 를 크게 왜곡한다. 지면 영역만 잘라 넣거나,
    라벨 BBox 의 외접 영역(+여백)으로 범위를 제한한 뒤 계산하는 것을 권장한다.
    """
    gray = to_gray(image)
    std = float(gray.std())

    small = cv2.resize(gray, None, fx=downscale, fy=downscale, interpolation=cv2.INTER_AREA) \
        if downscale < 1 else gray
    ent = float(local_entropy(small, entropy_radius, entropy_bins).mean())

    otsu_t, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    fg_ratio = float((gray <= otsu_t).mean())

    return {"std": std, "entropy": ent, "fg_ratio": fg_ratio}
