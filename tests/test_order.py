"""읽기 순서 모듈 (src/order) 점검 — 합성 세로쓰기 쪽."""
import numpy as np

from src.order import noise_filter_prev, order_by_lines, sort_columns_prev


def grid(cols=5, rows=6, cw=20, ch=20, gap=6, colgap=30, x0=10, y0=10, jitter=0.0, seed=0):
    """오른쪽 열부터 읽는 격자. 반환: 글자 박스(읽기 순서대로), 라인 박스(읽기 순서대로)."""
    rng = np.random.default_rng(seed)
    W = x0 * 2 + cols * cw + (cols - 1) * colgap
    chars, lines = [], []
    for c in range(cols):
        x = W - x0 - (c + 1) * cw - c * colgap
        for r in range(rows):
            y = y0 + r * (ch + gap)
            dx = rng.uniform(-jitter, jitter)
            chars.append([x + dx, y, x + dx + cw, y + ch])
        lines.append([x - 2, y0, x + cw + 2, y0 + rows * ch + (rows - 1) * gap])
    return np.array(chars, float), np.array(lines, float), W


def test_s0_orders_grid_and_is_permutation_invariant():
    chars, _, _ = grid(jitter=3)
    perm = np.random.default_rng(1).permutation(len(chars))
    order, cols = sort_columns_prev(chars[perm])
    assert [int(perm[i]) for i in order] == list(range(len(chars)))
    assert len(cols) == 5


def test_s0_merges_columns_when_too_close():
    # 열 간격이 글자 너비의 절반보다 좁으면 선행 규칙은 두 열을 하나로 합친다 (알려진 약점 재현)
    chars, _, _ = grid(cols=2, colgap=-12)
    _, cols = sort_columns_prev(chars)
    assert len(cols) == 1


def test_noise_filter_letterbox_vs_image():
    # 가로로 긴 쪽(2000×1000): letterbox 폭 = 원본 폭이라 두 기준이 같다. 세로로 긴 쪽은 letterbox 경계가 바깥으로 밀린다
    b = np.array([[1960, 100, 1990, 130], [100, 100, 130, 130]], float)
    assert noise_filter_prev(b, 2000, 1000, "letterbox").tolist() == [False, True]
    assert noise_filter_prev(b, 2000, 1000, "image").tolist() == [False, True]
    tall = np.array([[960, 100, 990, 130], [100, 100, 130, 130]], float)
    assert noise_filter_prev(tall, 1000, 2000, "image").tolist() == [False, True]
    assert noise_filter_prev(tall, 1000, 2000, "letterbox").tolist() == [True, True]


def test_noise_filter_drops_small_boxes():
    b = np.array([[0, 0, 30, 30]] * 9 + [[0, 0, 5, 5]], float)
    assert noise_filter_prev(b, 1000, 1000, "image").tolist() == [True] * 9 + [False]


def test_lines_order_grid():
    chars, lines, _ = grid(jitter=2)
    perm = np.random.default_rng(2).permutation(len(chars))
    lo = order_by_lines(chars[perm], lines[::-1])        # 라인 입력 순서와 무관해야 한다
    assert [int(perm[i]) for i in lo.order] == list(range(len(chars)))
    assert lo.n_orphan == 0


def test_lines_split_column_read_top_then_bottom():
    # 한 열이 두 라인으로 끊겨 탐지돼도 같은 띠로 묶여 위→아래로 읽는다 (오른쪽 열 전체 → 다음 열)
    chars, lines, _ = grid(cols=2, rows=6)
    l0 = lines[0]
    mid = (l0[1] + l0[3]) / 2
    split = np.array([[l0[0], l0[1], l0[2], mid - 1], [l0[0] + 1, mid + 1, l0[2] + 1, l0[3]], lines[1]])
    lo = order_by_lines(chars, split)
    assert lo.order == list(range(len(chars)))


def test_lines_orphans_kept_and_placed():
    chars, lines, _ = grid(cols=3, rows=4)
    lo = order_by_lines(chars, lines[1:])                # 오른쪽 열의 라인을 못 찾음 → 그 열 글자는 고아
    assert lo.n_orphan == 4 and sorted(lo.order) == list(range(len(chars)))
    assert lo.order == list(range(len(chars)))           # 고아도 같은 띠(위→아래)로 묶여 순서가 맞다


def test_lines_no_lines_falls_back():
    chars, _, _ = grid(cols=2, rows=3)
    lo = order_by_lines(chars, np.zeros((0, 4)))
    assert sorted(lo.order) == list(range(6)) and lo.n_orphan == 6
