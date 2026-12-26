"""분할 스크립트 테스트 — 작품 단위 배정, 제외 규칙, 결정성, 임계값과 분할의 독립성."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("make_split", ROOT / "scripts" / "make_split.py")
ms = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ms)

CFG = {
    "seed": 42, "ratios": [0.7, 0.15, 0.15],
    "exclude_volume_patterns": ["신문"], "exclude_volumes": ["언해대학장구"],
    "toh_max_chars_per_col": 2, "rho_max": -0.8,
    "coverage_min": 0.6, "coverage_tiers": [0.6, 0.7, 0.8], "coverage_main": 0.7,
    "low_res_char_px": 12,
}


def _data():
    """필사본 작품 6개(고해상도 3, 저해상도 3) + 제외 대상 권들."""
    vols, pages = [], []

    def add(fmt, work, vol, n, eff, fill=0.95, cpc=20, rho="-1.0"):
        vols.append({"format": fmt, "volume": vol, "char_w_at_imgsz640_px": str(eff),
                     "col_fill_median": str(fill), "chars_per_col_median": str(cpc)})
        for i in range(n):
            pages.append({"stem": f"{vol}_{i:03d}", "json_file": f"{vol}_{i}.json", "format": fmt,
                          "work": work, "volume": vol, "rho": rho, "has_image": "1", "n_chars": "100"})

    add("필사본", "가전", "가전1", 50, 22); add("필사본", "가전", "가전2", 40, 22)
    add("필사본", "나록", "나록1", 30, 20); add("필사본", "다기", "다기1", 20, 21)
    add("필사본", "라전", "라전1", 45, 8); add("필사본", "마록", "마록1", 25, 7)
    add("필사본", "바기", "바기1", 15, 9)
    add("필사본", "사기", "사기1", 10, 20, fill=0.65)                  # 0.6 ≤ fill < 0.7
    add("활자본", "독립신문", "독립신문25호", 3, 10)                    # 신문 레이아웃
    add("활자본", "예기문두언독", "예기문두언독1", 5, 5, fill=0.39, cpc=1)  # 순수 현토
    add("목판본", "맹자언해", "맹자언해1", 5, 20, fill=0.57, cpc=8)      # 피복률 낮음
    add("목판본", "원각경언해", "원각경언해1", 4, 20, rho="-0.4")         # 규약 위반 쪽
    return pages, vols


def test_exclusion_reasons():
    rows, _ = ms.build_split(*_data(), CFG)
    why = {r["volume"]: r["exclude_reason"] for r in rows}
    assert why["독립신문25호"] == "layout_newspaper"
    assert why["예기문두언독1"] == "toh_only"
    assert why["맹자언해1"] == "low_coverage"
    assert why["원각경언해1"] == "order_violation"
    assert why["가전1"] == ""


def test_work_level_no_leakage_and_volumes_together():
    rows, _ = ms.build_split(*_data(), CFG)
    assert ms.check_leakage(rows) == []
    s = {r["volume"]: r["split"] for r in rows}
    assert s["가전1"] == s["가전2"]                     # 같은 작품의 두 권은 같은 분할


def test_each_stratum_has_val_and_test():
    rows, _ = ms.build_split(*_data(), CFG)
    for grp in ("high", "low"):
        splits = {r["split"] for r in rows if r["format"] == "필사본" and r["res_group"] == grp}
        assert {"train", "val", "test"} <= splits, (grp, splits)


def test_resolution_groups():
    rows, _ = ms.build_split(*_data(), CFG)
    g = {r["work"]: r["res_group"] for r in rows if r["split"] != "excluded"}
    assert g["가전"] == "high" and g["라전"] == "low"


def test_deterministic():
    a, _ = ms.build_split(*_data(), CFG)
    b, _ = ms.build_split(*_data(), CFG)
    assert [r["split"] for r in a] == [r["split"] for r in b]


def test_coverage_tier_is_filter_not_split():
    """임계값을 바꿔도 분할은 같아야 한다 (민감도 분석의 전제)."""
    rows, _ = ms.build_split(*_data(), CFG)
    other = dict(CFG, coverage_main=0.8)
    rows2, _ = ms.build_split(*_data(), other)
    assert [r["split"] for r in rows] == [r["split"] for r in rows2]
    sagi = [r for r in rows if r["volume"] == "사기1"]
    assert all(r["cov_0.6"] == 1 and r["cov_0.7"] == 0 and r["in_main"] == 0 for r in sagi)


@pytest.mark.parametrize("n", [1, 2])
def test_small_strata_do_not_crash(n):
    out = ms.assign_works({f"w{i}": 10 * (i + 1) for i in range(n)}, [0.7, 0.15, 0.15], 0)
    assert len(out) == n


def test_label_incomplete_works_excluded_all_volumes():
    """라벨 불완전 작품은 작품 이름으로 제외되며, 그 작품의 모든 권에 적용된다."""
    cfg = {**CFG, "exclude_works_label_incomplete": ["가전"]}
    rows, _ = ms.build_split(*_data(), cfg)
    why = {r["volume"]: r["exclude_reason"] for r in rows}
    assert why["가전1"] == why["가전2"] == "label_incomplete"
    assert why["나록1"] == ""
    assert ms.check_leakage(rows) == []
    # 설정에 키가 없어도(이전 설정 파일) 동작한다
    rows, _ = ms.build_split(*_data(), CFG)
    assert all(r["exclude_reason"] != "label_incomplete" for r in rows)
