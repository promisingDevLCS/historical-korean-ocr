"""작품 단위 데이터 분할 — check_labels.py 가 만든 page_manifest.csv / volumes.csv 를 읽어 split.csv 를 만든다.

설계 원칙
---------------------------------------------------------------
1. **분할 단위는 작품(work)** 이다. 같은 작품의 여러 권은 필체·판식을 공유할 가능성이 높아,
   권이나 쪽 단위로 나누면 평가 분할에 학습 분할과 같은 필체가 들어가 성능이 부풀려진다.
2. **층화(stratification)**: (문서 유형 × 해상도 그룹) 마다 따로 70/15/15 를 맞춘다.
   필사본은 고해상도 작품과 1920×1080 저해상도 작품이 섞여 있어, 층화하지 않으면
   평가 분할의 해상도 구성이 우연에 좌우되고 '흘림체 효과'와 '해상도 효과'가 섞인다.
3. **분할은 한 번만 고정**한다. 라벨 피복률(채움 비율) 임계값은 분할 *이후*의 필터로만 쓴다.
   그래야 임계값을 0.6 / 0.7 / 0.8 로 바꿔 민감도 분석을 해도 같은 작품이 같은 분할에 남고,
   결과 차이를 '임계값' 하나로 설명할 수 있다.
4. 결정적(deterministic): 같은 manifest·설정이면 어느 PC 에서 돌려도 같은 split.csv 가 나온다.

배정 알고리즘 (층마다)
  작품을 쪽 수 내림차순으로 정렬(동률은 seed 기반 해시로 고정)한 뒤, 하나씩
  '목표 쪽 수 − 현재 쪽 수' 가 가장 큰 분할에 넣는다 (탐욕적 bin packing).
  작품이 3개 이상인 층은 val·test 가 비지 않도록 보정한다.
  복잡도: 작품 수 W 에 대해 O(W log W). 쪽 단위 처리는 O(P).

사용
  python scripts/make_split.py                                   # reports/ 의 학습 서버 결과 사용
  python scripts/make_split.py --manifest outputs/check_labels/page_manifest.csv

결과: <out>/split.csv, <out>/split_summary.md   (기본 out = reports/split)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import CONFIG_DIR, PROJECT_ROOT, load_yaml  # noqa: E402

SPLITS = ("train", "val", "test")


# ─────────────────────────────────────────────────────────────
# 입력
# ─────────────────────────────────────────────────────────────

def read_csv(path: Path) -> List[Dict[str, str]]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _f(x: str, default: Optional[float] = None) -> Optional[float]:
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


# ─────────────────────────────────────────────────────────────
# 제외 판정
# ─────────────────────────────────────────────────────────────

def exclusion_reason(page: Dict[str, str], vol: Dict[str, str], cfg: Dict) -> str:
    """제외 사유. 빈 문자열이면 분할에 포함. 먼저 걸리는 사유 하나만 기록한다."""
    name = page["volume"]
    if any(pat in name for pat in cfg["exclude_volume_patterns"]):
        return "layout_newspaper"
    if name in cfg["exclude_volumes"]:
        return "layout_volume"
    # 라벨 없는 한자가 많아 피복률(col_fill)로는 잡히지 않는 작품 — 근거: reports/diag/prev_unk_works.csv
    if page.get("work") in cfg.get("exclude_works_label_incomplete", []):
        return "label_incomplete"
    cpc = _f(vol.get("chars_per_col_median"))
    if cpc is not None and cpc <= cfg["toh_max_chars_per_col"]:
        return "toh_only"
    fill = _f(vol.get("col_fill_median"))
    if fill is None or fill < cfg["coverage_min"]:
        return "low_coverage"
    rho = _f(page.get("rho"))
    if rho is not None and rho > cfg["rho_max"]:
        return "order_violation"
    if page.get("has_image") == "0":
        return "no_image"
    if (_f(page.get("n_chars"), 0) or 0) == 0:
        return "no_chars"
    return ""


# ─────────────────────────────────────────────────────────────
# 작품 배정
# ─────────────────────────────────────────────────────────────

def _tiebreak(seed: int, key: str) -> str:
    return hashlib.sha256(f"{seed}:{key}".encode("utf-8")).hexdigest()


def assign_works(work_pages: Dict[str, int], ratios: Sequence[float], seed: int) -> Dict[str, str]:
    """한 층(stratum) 안의 작품들을 train/val/test 에 배정한다."""
    total = sum(work_pages.values())
    target = {s: total * r for s, r in zip(SPLITS, ratios)}
    current = {s: 0 for s in SPLITS}
    order = sorted(work_pages, key=lambda w: (-work_pages[w], _tiebreak(seed, w)))
    out: Dict[str, str] = {}
    for w in order:
        best = max(SPLITS, key=lambda s: (target[s] - current[s], -SPLITS.index(s)))
        out[w] = best
        current[best] += work_pages[w]

    # 작품이 3개 이상이면 val·test 가 비지 않게 보정: train 의 가장 작은 작품을 옮긴다
    if len(order) >= 3:
        for s in ("val", "test"):
            if not any(v == s for v in out.values()):
                train_works = [w for w in order if out[w] == "train"]
                if len(train_works) > 1:
                    out[min(train_works, key=lambda w: (work_pages[w], _tiebreak(seed, w)))] = s
    return out


# ─────────────────────────────────────────────────────────────
# 메인
# ─────────────────────────────────────────────────────────────

def build_split(pages: List[Dict[str, str]], volumes: List[Dict[str, str]], cfg: Dict
                ) -> Tuple[List[Dict[str, str]], Dict]:
    vol_by_key = {(v["format"], v["volume"]): v for v in volumes}

    # 1) 제외 판정과 해상도 정보
    rows = []
    for p in pages:
        vol = vol_by_key.get((p["format"], p["volume"]), {})
        eff = _f(vol.get("char_w_at_imgsz640_px"))
        rows.append({
            "stem": p["stem"], "json_file": p["json_file"], "format": p["format"],
            "work": p["work"], "volume": p["volume"], "n_chars": p.get("n_chars", ""),
            "vol_fill": vol.get("col_fill_median", ""), "char_w_640": "" if eff is None else eff,
            "difficulty": p.get("difficulty", ""),
            "exclude_reason": exclusion_reason(p, vol, cfg),
        })

    # 2) 작품별 해상도 그룹: 포함된 쪽들의 실효 글자 폭 중앙값
    work_eff = defaultdict(list)
    work_pages = defaultdict(int)
    for r in rows:
        if r["exclude_reason"]:
            continue
        key = (r["format"], r["work"])
        work_pages[key] += 1
        if r["char_w_640"] != "":
            work_eff[key].append(r["char_w_640"])
    work_group = {k: ("low" if work_eff[k] and statistics.median(work_eff[k]) < cfg["low_res_char_px"]
                      else "high") for k in work_pages}

    # 3) 층마다 작품 배정
    strata = defaultdict(dict)
    for (fmt, work), n in work_pages.items():
        strata[(fmt, work_group[(fmt, work)])][work] = n
    work_split = {}
    for (fmt, grp), wp in strata.items():
        for work, s in assign_works(wp, cfg["ratios"], cfg["seed"]).items():
            work_split[(fmt, work)] = s

    # 4) 쪽에 분할·계층 표시
    tiers = cfg["coverage_tiers"]
    for r in rows:
        key = (r["format"], r["work"])
        r["res_group"] = work_group.get(key, "")
        r["split"] = "excluded" if r["exclude_reason"] else work_split[key]
        fill = _f(r["vol_fill"])
        for t in tiers:
            r[f"cov_{t:.1f}"] = int(not r["exclude_reason"] and fill is not None and fill >= t)
        r["in_main"] = int(not r["exclude_reason"] and fill is not None and fill >= cfg["coverage_main"])

    meta = {"strata": {f"{f}/{g}": len(w) for (f, g), w in strata.items()}}
    return rows, meta


def check_leakage(rows: List[Dict[str, str]]) -> List[str]:
    """같은 작품·권이 두 분할에 걸치면 문제 목록을 돌려준다 (비어 있어야 정상)."""
    problems = []
    for unit in ("work", "volume"):
        seen = defaultdict(set)
        for r in rows:
            if r["split"] != "excluded":
                seen[(r["format"], r[unit])].add(r["split"])
        problems += [f"{unit} {k} → {sorted(v)}" for k, v in seen.items() if len(v) > 1]
    return problems


def write_summary(rows: List[Dict[str, str]], cfg: Dict, path: Path, src: Path) -> str:
    L = ["# 데이터 분할 요약", "", f"- 입력: `{src}`", f"- 설정: `configs/base.yaml` 의 `split` "
         f"(seed {cfg['seed']}, 비율 {cfg['ratios']}, 분할 단위 = 작품, 층 = 유형 × 해상도)", ""]

    reasons = Counter((r["format"], r["exclude_reason"]) for r in rows if r["exclude_reason"])
    L += ["## 제외", "", "| 유형 | 사유 | 쪽 |", "|---|---|---:|"]
    for (fmt, why), n in sorted(reasons.items()):
        L.append(f"| {fmt} | {why} | {n:,} |")
    L.append(f"| 합계 | | {sum(reasons.values()):,} / {len(rows):,} |")

    L += ["", "## 분할 구성 (채움 비율 ≥ {:.1f}, 분할 전체)".format(cfg["coverage_min"]), "",
          "| 유형 | 해상도 | 분할 | 쪽 | 작품 | 글자 |", "|---|---|---|---:|---:|---:|"]
    agg = defaultdict(lambda: [0, set(), 0])
    for r in rows:
        if r["split"] == "excluded":
            continue
        a = agg[(r["format"], r["res_group"], r["split"])]
        a[0] += 1
        a[1].add(r["work"])
        a[2] += int(_f(r["n_chars"], 0) or 0)
    for (fmt, grp, s), (n, ws, c) in sorted(agg.items(), key=lambda x: (x[0][0], x[0][1], SPLITS.index(x[0][2]))):
        L.append(f"| {fmt} | {grp} | {s} | {n:,} | {len(ws)} | {c:,} |")

    L += ["", "## 채움 비율 계층별 쪽 수 (민감도 분석용, 분할은 동일)", "",
          "| 유형 | 분할 | " + " | ".join(f"≥{t:.1f}" for t in cfg["coverage_tiers"]) + " |",
          "|---|---|" + "---:|" * len(cfg["coverage_tiers"])]
    tier_cnt = defaultdict(lambda: defaultdict(int))
    for r in rows:
        if r["split"] == "excluded":
            continue
        for t in cfg["coverage_tiers"]:
            tier_cnt[(r["format"], r["split"])][t] += r[f"cov_{t:.1f}"]
    for (fmt, s), d in sorted(tier_cnt.items(), key=lambda x: (x[0][0], SPLITS.index(x[0][1]))):
        L.append(f"| {fmt} | {s} | " + " | ".join(f"{d[t]:,}" for t in cfg["coverage_tiers"]) + " |")

    L += ["", "## 분할별 작품 목록", ""]
    works = defaultdict(lambda: defaultdict(int))
    for r in rows:
        if r["split"] != "excluded":
            works[(r["format"], r["split"])][f"{r['work']}({r['res_group']})"] += 1
    for (fmt, s), d in sorted(works.items(), key=lambda x: (x[0][0], SPLITS.index(x[0][1]))):
        items = ", ".join(f"{w} {n}" for w, n in sorted(d.items(), key=lambda x: -x[1]))
        L.append(f"- **{fmt} / {s}** ({len(d)}작품): {items}")

    leaks = check_leakage(rows)
    L += ["", "## 누수 검사", "", "- 작품·권이 두 분할에 걸친 경우: " + ("없음 ✓" if not leaks else f"{len(leaks)}건")]
    L += [f"  - {x}" for x in leaks[:20]]
    text = "\n".join(L) + "\n"
    path.write_text(text, encoding="utf-8")
    return text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(PROJECT_ROOT / "reports" / "page_manifest.csv"))
    ap.add_argument("--volumes", default=None, help="기본: manifest 와 같은 폴더의 volumes.csv")
    ap.add_argument("--out", default=str(PROJECT_ROOT / "reports" / "split"))
    args = ap.parse_args()

    cfg = load_yaml(CONFIG_DIR / "base.yaml")["split"]
    manifest = Path(args.manifest)
    volumes = Path(args.volumes) if args.volumes else manifest.parent / "volumes.csv"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows, _ = build_split(read_csv(manifest), read_csv(volumes), cfg)
    leaks = check_leakage(rows)
    if leaks:
        sys.exit("분할 누수 발견:\n" + "\n".join(leaks[:20]))

    cols = ["stem", "json_file", "format", "work", "volume", "res_group", "split", "exclude_reason",
            "vol_fill", *[f"cov_{t:.1f}" for t in cfg["coverage_tiers"]], "in_main",
            "char_w_640", "n_chars", "difficulty"]
    with open(out / "split.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(write_summary(rows, cfg, out / "split_summary.md", manifest))
    print(f"저장: {out}")


if __name__ == "__main__":
    main()
