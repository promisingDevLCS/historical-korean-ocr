from pathlib import Path

import cv2
import numpy as np
import pytest

from src.preprocess import (PATH_IDS, apply_path, estimate_skew, image_stats, local_entropy, rotate,
                            transform_boxes)


@pytest.fixture
def page():
    """흰 바탕에 세로 획(열) 몇 개를 그린 합성 쪽 이미지."""
    img = np.full((600, 400, 3), 235, np.uint8)
    for x in (60, 160, 260, 340):
        cv2.rectangle(img, (x, 50), (x + 30, 550), (40, 40, 40), -1)
    return img


@pytest.mark.parametrize("path_id", PATH_IDS)
def test_paths_preserve_size(page, path_id):
    out = apply_path(page, path_id)
    assert out.shape == page.shape[:2] and out.dtype == np.uint8


def test_p2_is_binary(page):
    assert set(np.unique(apply_path(page, "P2"))) <= {0, 255}


def test_unknown_path_rejected(page):
    with pytest.raises(ValueError):
        apply_path(page, "P9")


def test_stats_low_contrast_has_smaller_std(page):
    low = (page.astype(np.float32) * 0.2 + 150).astype(np.uint8)
    s_hi, s_lo = image_stats(page), image_stats(low)
    assert set(s_hi) == {"std", "entropy", "fg_ratio"}
    assert s_lo["std"] < s_hi["std"]
    assert 0 <= s_hi["fg_ratio"] <= 1


def test_deskew_recovers_rotation(page):
    gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    tilted, _ = rotate(gray, 5.0)
    angle = estimate_skew(tilted)
    assert angle is not None
    restored, _ = rotate(tilted, angle)
    residual = estimate_skew(restored)
    assert residual is not None and abs(residual) < 1.0


def test_transform_boxes_identity_and_center():
    boxes = np.array([[10, 20, 50, 80]], float)
    eye = np.array([[1, 0, 0], [0, 1, 0]], float)
    assert np.allclose(transform_boxes(boxes, eye), boxes)
    m = cv2.getRotationMatrix2D((100, 100), 7.0, 1.0)
    moved = transform_boxes(boxes, m)
    cx, cy = m @ np.array([30, 50, 1.0])
    assert np.isclose((moved[0, 0] + moved[0, 2]) / 2, cx)
    assert np.isclose((moved[0, 1] + moved[0, 3]) / 2, cy)


def _entropy_bruteforce(gray, r, bins):
    """정의 그대로 픽셀마다 창을 잘라 히스토그램을 세는 느린 기준 구현 (가장자리는 영상 안만)."""
    q = (gray.astype(np.uint16) * bins >> 8)
    h, w = q.shape
    out = np.zeros((h, w))
    for y in range(h):
        for x in range(w):
            win = q[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1].ravel()
            p = np.bincount(win, minlength=bins) / win.size
            p = p[p > 0]
            out[y, x] = -(p * np.log2(p)).sum()
    return out


def test_local_entropy_matches_definition():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (23, 31), dtype=np.uint8)
    img[:, :10] = 200                                   # 균일 영역 → 엔트로피 0 근처
    got = local_entropy(img, radius=3, bins=16)
    assert np.allclose(got, _entropy_bruteforce(img, 3, 16), atol=1e-4)
    assert got[11, 2] < 1e-4                            # 창 전체가 균일 영역


def test_image_stats_does_not_need_skimage_rank():
    """로컬 에서 차단된 scipy.spatial 을 불러오지 않아야 한다."""
    import subprocess
    import sys
    code = ("import sys, numpy as np; from src.preprocess import image_stats; "
            "image_stats(np.full((64, 64), 200, np.uint8)); "
            "print('scipy.spatial' in sys.modules, 'skimage.filters.rank' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         cwd=str(Path(__file__).resolve().parents[1]))
    assert out.returncode == 0, out.stderr
    assert out.stdout.split() == ["False", "False"]
