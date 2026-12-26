import numpy as np
import cv2
import torch

from src.recognize import STORE, center, crop_padded, int_box, jitter_batch, normalize, preprocess_crops


def _page(seed=0, h=400, w=300):
    rng = np.random.default_rng(seed)
    return cv2.GaussianBlur(rng.integers(0, 256, (h, w), dtype=np.uint8), (5, 5), 0)


def test_int_box_matches_inference_rule():
    assert int_box((10.9, 5.2, 20.7, 30.99), 100, 100) == (10, 5, 20, 30)
    assert int_box((-3.5, -1, 120, 50), 100, 100) == (0, 0, 100, 50)
    assert int_box((50.2, 10, 50.9, 20), 100, 100) is None          # 정수화 후 폭 0


def test_center_equals_inference_resize():
    """가운데 64×64 가 추론 입력(int 박스 → cv2.resize INTER_LINEAR)과 같다 (글자 크기 10~150px)."""
    g = _page()
    rng = np.random.default_rng(1)
    for _ in range(100):
        x1, y1 = rng.uniform(0, 140), rng.uniform(0, 240)
        w, h = rng.uniform(10, 150), rng.uniform(10, 150)
        b = (x1, y1, x1 + w, y1 + h)
        p = crop_padded(g, b)
        assert p.shape == (STORE, STORE) and p.dtype == np.uint8
        X1, Y1, X2, Y2 = int_box(b, 300, 400)
        ref = cv2.resize(g[Y1:Y2, X1:X2], (64, 64), interpolation=cv2.INTER_LINEAR).astype(float)
        d = np.abs(center(p).astype(float) - ref)
        assert d.mean() < 0.6                    # 보간 정밀도·가장자리 차이만
        k = int(np.ceil(32 / min(X2 - X1, Y2 - Y1))) + 1   # 확대 시 가장자리 고정(clamp) 영향 폭
        assert d[k:-k, k:-k].max() <= 2


def test_preprocess_of_center_matches_normalize():
    g = _page(2)
    p = crop_padded(g, (30, 40, 90, 120))
    a = preprocess_crops([center(p)])[0, 0].numpy()
    b = normalize(torch.from_numpy(center(p).astype(np.float32))).numpy()
    assert np.allclose(a, b, atol=1e-6)


def test_jitter_identity_is_center_and_shapes():
    g = _page(3)
    x = torch.from_numpy(np.stack([crop_padded(g, (10, 10, 80, 90)), crop_padded(g, (100, 50, 140, 70))])[:, None]
                         .astype(np.float32))
    y0 = jitter_batch(x, scale=0, shift_px=0, photo=0)
    assert y0.shape == (2, 1, 64, 64)
    assert (y0 - center(x)).abs().max() < 1e-2
    gen = torch.Generator().manual_seed(0)
    y = jitter_batch(x, generator=gen)
    assert y.shape == (2, 1, 64, 64) and y.min() >= 0 and y.max() <= 255
    assert (y - center(x)).abs().mean() > 0.1             # 실제로 흔들림
    y2 = jitter_batch(x, generator=torch.Generator().manual_seed(0))
    assert torch.equal(y, y2)                              # 같은 시드 → 같은 증강
