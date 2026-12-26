"""파서 테스트 — 특히 읽기 순서 버그가 재발하지 않는지 확인한다."""
from pathlib import Path

import pytest

from src.data import (
    check_col_direction, col_direction_rho, col_stats, line_boxes, local_reversals, page_tokens,
    parse_page, reading_order, to_yolo_char_lines, to_yolo_line_lines,
)
from src.data.aihub_parser import CharBox, PageRecord


def test_reading_order_starts_from_rightmost_column(sample_json):
    rec = parse_page(sample_json)
    # col 0 (x=800, 가장 오른쪽) → col 1 → col 2, 각 열은 위에서 아래로
    assert page_tokens(rec) == ["흐", "니", "ᄀᆞ", "여", "ᄂᆞᆫ", "가", "나", "다", "라"]
    xs = [c.cx for c in reading_order(rec.chars)]
    assert xs[0] == max(xs)


def test_tokens_are_characters_not_codepoints(sample_json):
    """고어 음절은 코드포인트 여러 개지만 토큰 하나로 다뤄야 CER 이 글자 단위가 된다."""
    toks = page_tokens(parse_page(sample_json))
    assert len("ᄀᆞ") == 2 and "ᄀᆞ" in toks
    assert len(toks) == 9
    assert len("".join(toks)) > len(toks)        # 이어 붙이면 길이가 부풀어 오른다


def test_col_direction_check(sample_json):
    rec = parse_page(sample_json)
    assert check_col_direction(rec)
    assert col_direction_rho(rec) == -1.0
    flipped = PageRecord(**{**rec.__dict__, "chars": [
        type(c)(rec.width - c.x - c.w, c.y, c.w, c.h, c.col, c.row, c.text) for c in rec.chars]})
    assert not check_col_direction(flipped)
    assert col_direction_rho(flipped) == 1.0


def _page(cols_x, per_col=1):
    """col 순서대로 x 위치를 준 합성 쪽."""
    chars = [CharBox(x, 100 + r * 30, 20, 20, col, r, "가")
             for col, x in enumerate(cols_x) for r in range(per_col)]
    return PageRecord("t", 2000, 1000, "활자본", None, "t", chars)


def test_toh_side_by_side_is_irregular_but_not_violation():
    """한문 옆 한글 토를 좌우로 나란히 쓴 쪽 (예기문두언독 유형): 국소 역전은 있으나 규약은 지켜짐."""
    xs = [1441, 1422, 1441, 1422, 1400, 1378, 1400, 1378] + [1300 - 40 * i for i in range(20)]
    rec = _page(xs)
    assert local_reversals(rec) > 0
    assert check_col_direction(rec)
    assert col_stats(rec) == (1.0, 1.0)


def test_col_stats_dense_page(sample_json):
    median, short_ratio = col_stats(parse_page(sample_json))
    assert median == 3 and abs(short_ratio - 1 / 3) < 1e-9


def test_metadata_and_work_name(sample_json):
    rec = parse_page(sample_json)
    assert rec.doc_format == "필사본"
    assert rec.publication_name == "윤하정삼문취록68"
    assert rec.work_name == "윤하정삼문취록"


def test_line_boxes_merge_columns(sample_json):
    rec = parse_page(sample_json)
    lines = line_boxes(rec)
    assert [ln.col for ln in lines] == [0, 1, 2]
    first = lines[0]
    assert first.texts == ("흐", "니", "ᄀᆞ")
    assert (first.x1, first.y1, first.x2, first.y2) == (800, 100, 980, 100 + 2 * 250 + 220)
    assert len(to_yolo_line_lines(rec)) == 3


def test_yolo_labels_are_normalized(sample_json):
    rec = parse_page(sample_json)
    rows = to_yolo_char_lines(rec)
    assert len(rows) == 9
    for row in rows:
        cls, *vals = row.split()
        assert cls == "0" and all(0 < float(v) <= 1 for v in vals)


def test_yolo_rows_clip_instead_of_drop():
    """경계를 넘은 박스는 잘라서 살리고, 면적이 아주 작거나 완전히 밖인 박스만 버린다."""
    from src.data.aihub_parser import _yolo_rows
    st = {}
    rows = _yolo_rows([(-2, 10, 50, 60),        # 왼쪽 2px 초과 → clip
                       (10, 10, 13, 13),        # 3×3 = 9px² → tiny
                       (200, 10, 250, 60),      # 완전히 밖 → outside
                       (20, 20, 60, 90)],       # 정상
                      100, 100, 16, st)
    assert len(rows) == 2 and st == {"clipped": 1, "tiny": 1, "outside": 1}
    cx, cy, w, h = map(float, rows[0].split()[1:])
    assert cx == 0.25 and w == 0.5                # 0~50 으로 잘린 박스


def test_real_labels_col_direction(local_paths):
    """로컬 실제 라벨이 있으면 전체 쪽에 대해 읽기 순서 규약(ρ ≤ −0.8)을 확인한다."""
    label_dir = Path(local_paths["raw_labels"])
    if not label_dir.exists():
        pytest.skip("실제 라벨 폴더 없음")
    from src.data import iter_pages

    bad, n = [], 0
    for r in iter_pages(label_dir):
        n += 1
        if not check_col_direction(r):
            bad.append((r.stem, col_direction_rho(r)))
    assert n, "라벨 파일이 비어 있음"
    assert not bad, f"규약 위반 {len(bad)}쪽: {bad[:5]}"


def test_fill_ratio_separates_dense_and_toh_pages(sample_json):
    """한글 본문 열은 글자가 빽빽하고, 토만 라벨된 열은 듬성하다."""
    from src.data import col_fill_ratio

    assert col_fill_ratio(parse_page(sample_json)) > 0.8          # 220/250 간격
    sparse = PageRecord("t", 2000, 2000, "활자본", None, "t", [
        CharBox(1000 - 100 * col, y, 20, 20, col, r, "며")
        for col in range(5) for r, y in enumerate((100, 600, 1100))])
    assert col_fill_ratio(sparse) < 0.1


def test_column_gaps_detect_unlabeled_slot():
    """한글 열 중간에 라벨 없는 글자 한 칸이 비면 간격으로 잡힌다."""
    from src.data import column_gaps

    ys = [100, 130, 160, 220, 250]          # 160→220 사이에 한 칸(높이 20 + 여백)이 빔
    rec = PageRecord("t", 1000, 1000, "필사본", None, "t",
                     [CharBox(500, y, 20, 20, 0, r, "가") for r, y in enumerate(ys)])
    assert column_gaps(rec) == [(0, 180, 220)]
    assert column_gaps(parse_page_fixture()) == []


def parse_page_fixture():
    from pathlib import Path
    return parse_page(Path(__file__).parent / "fixtures" / "sample_page.json")


def test_bom_json_and_broken_file_are_handled(tmp_path, sample_json):
    """전체 데이터 대비: BOM 붙은 JSON 은 읽고, 깨진 JSON 은 기록 후 건너뛴다."""
    from src.data import iter_pages

    (tmp_path / "a.json").write_bytes(b"\xef\xbb\xbf" + sample_json.read_bytes())
    (tmp_path / "b.json").write_text("{ broken", encoding="utf-8")
    errors = []
    recs = list(iter_pages(tmp_path, errors=errors))
    assert len(recs) == 1 and len(errors) == 1 and errors[0][0].endswith("b.json")


def test_image_index_finds_nested_files(tmp_path, sample_json):
    from src.data import build_image_index, find_image

    nested = tmp_path / "원천데이터" / "필사본"
    nested.mkdir(parents=True)
    rec = parse_page(sample_json)
    (nested / f"{rec.stem}.png").write_bytes(b"x")
    idx = build_image_index(tmp_path)
    assert find_image(rec, tmp_path, index=idx) == nested / f"{rec.stem}.png"
