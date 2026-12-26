"""라벨 데이터 점검 — 학습 서버 전체 데이터에서 먼저 실행할 스크립트.

확인하는 것
  1. 문서 유형별 쪽 수·글자 수 (AI Hub 공개 수치와 대조)
  2. 유형별 작품·권 목록 (작품 단위 분할 설계용; 이름 휴리스틱이 맞는지 눈으로 확인)
  3. 읽기 순서 규약 위반: 'col 이 커질수록 왼쪽 열' 이 쪽 전체 경향(스피어만 ρ ≤ −0.8)으로
     성립하지 않는 쪽. 0 이어야 정상이다. (선행 프로젝트 정렬 버그 재발 방지)
  4. 레이아웃 불규칙: 인접 col 의 좌우 순서가 국소적으로 역전된 쪽 (토를 좌우로 나란히
     쓴 경우, 한 열을 두 col 로 나눈 경우 등). 오류가 아니라 정보다.
  5. 권별 해상도·글자 폭·실효 글자 폭(YOLO 입력 기준)과 col 세로 채움 비율.
     채움 비율이 낮은 권(< 0.6)은 '한문 본문 + 한글 토만 라벨' 일 가능성이 높아
     라인 단위 탐지(RQ1)에서 'col = 물리적 라인' 가정이 성립하지 않는다.
     (로컬 표본: 한글 본문 권 0.83~1.00, 현토 권 0.29~0.36 으로 뚜렷이 갈림)
  6. 열 내부 큰 간격: 한글 열 안에 라벨 없는 글자(주로 한자 인명·용어)가 끼어 있는 신호.
     라인 BBox 는 간격을 건너 병합되므로 탐지에는 영향이 작지만, 라인 내부 분할·인식 평가에서
     무시 영역으로 처리해야 한다. 이 데이터셋은 한자에 라벨을 달지 않는다 (로컬 표본 0자).
  7. (선택) 라벨은 있는데 이미지가 없는 쪽

  쪽마다 위 지표를 page_manifest.csv 한 파일로 남긴다. 데이터 분할·필터링은 이 파일을 읽어서
  하며, 학습할 때마다 JSON 을 다시 순회하지 않는다.

사용
  python scripts/check_labels.py                                   # OCR_ENV(기본 local)
  python scripts/check_labels.py --env server
  python scripts/check_labels.py --images "C:/.../data/raw/images"  # 폴더 경로를 준다

결과: outputs/check_labels/summary.md, page_manifest.csv, works.csv, volumes.csv,
      order_violations.csv, layout_irregular.csv, missing_images.csv
비용: 라벨 파일 수 P, 쪽당 글자 n 에 대해 O(P·n log n) (열 정렬 포함).
"""
from __future__ import annotations

import argparse
import csv
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import PROJECT_ROOT, load_config  # noqa: E402
from src.data import (  # noqa: E402
    build_image_index, col_direction_rho, col_fill_ratio, col_stats, column_gaps, find_image, iter_pages,
    load_rename_map,
    local_reversals,
)

RHO_MAX = -0.8              # 이보다 크면 규약 위반
FILL_MIN = 0.6              # col 세로 채움 비율 중앙값이 이보다 작으면 '토 전용 라벨 의심'


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default=None)
    ap.add_argument("--labels", default=None)
    ap.add_argument("--images", default=None, help="이미지 '폴더' 경로. 주면 이미지 존재 여부도 검사")
    ap.add_argument("--out", default=None)
    ap.add_argument("--imgsz", type=int, default=640, help="실효 글자 폭 계산에 쓸 YOLO 입력 크기")
    args = ap.parse_args()

    cfg = load_config(args.env)
    paths = cfg["paths"]
    label_dir = args.labels or paths["raw_labels"]
    image_dir = args.images
    if image_dir and not Path(image_dir).is_dir():
        sys.exit(f"--images 에는 이미지 폴더 경로를 주세요 (받은 값: {image_dir})")
    rename_map = load_rename_map(paths["rename_map"]) if (image_dir and paths.get("rename_map")) else None
    out_dir = Path(args.out) if args.out else PROJECT_ROOT / paths["outputs"] / "check_labels"
    out_dir.mkdir(parents=True, exist_ok=True)

    pages = defaultdict(int)
    chars = defaultdict(int)
    works = defaultdict(lambda: defaultdict(lambda: [0, 0]))   # fmt → work → [쪽, 글자]
    volumes = defaultdict(set)                                  # (fmt, work) → 권 이름
    vol_pages = Counter()                                       # (fmt, 권) → 쪽 수
    vol_sizes = defaultdict(Counter)                            # (fmt, 권) → 해상도 빈도
    vol_charw = defaultdict(list)                               # (fmt, 권) → 쪽별 글자 폭 중앙값
    vol_colmed = defaultdict(list)                              # (fmt, 권) → 쪽별 col 당 글자 수 중앙값
    vol_fill = defaultdict(list)                                # (fmt, 권) → 쪽별 col 채움 비율
    vol_irregular = Counter()                                   # (fmt, 권) → 불규칙 쪽 수
    vol_gapcols = Counter()                                     # (fmt, 권) → 간격 있는 col 수
    vol_cols = Counter()                                        # (fmt, 권) → 전체 col 수
    order_viol, irregular, missing, manifest = [], [], [], []
    parse_errors = []
    difficulties = []                                          # manifest 와 같은 순서
    image_index = None
    if image_dir:
        print("이미지 색인 생성 중...")
        image_index = build_image_index(image_dir)
        print(f"  이미지 {len(image_index):,}개")

    for i, rec in enumerate(iter_pages(label_dir, errors=parse_errors), 1):
        fmt, vol = rec.doc_format, rec.publication_name
        pages[fmt] += 1
        chars[fmt] += len(rec.chars)
        works[fmt][rec.work_name][0] += 1
        works[fmt][rec.work_name][1] += len(rec.chars)
        volumes[(fmt, rec.work_name)].add(vol)
        vol_pages[(fmt, vol)] += 1
        vol_sizes[(fmt, vol)][(rec.width, rec.height)] += 1
        fill = col_fill_ratio(rec)
        gaps = column_gaps(rec)
        n_cols = len({c.col for c in rec.chars})
        gap_cols = len({g[0] for g in gaps})
        if rec.chars:
            vol_charw[(fmt, vol)].append(statistics.median(c.w for c in rec.chars))
            vol_colmed[(fmt, vol)].append(col_stats(rec)[0])
            if fill is not None:
                vol_fill[(fmt, vol)].append(fill)
        vol_cols[(fmt, vol)] += n_cols
        vol_gapcols[(fmt, vol)] += gap_cols

        rho = col_direction_rho(rec)
        if rho is not None and rho > RHO_MAX:
            order_viol.append((rec.json_path, rec.stem, round(rho, 3)))
        n_rev = local_reversals(rec)
        if n_rev:
            irregular.append((rec.json_path, rec.stem, n_rev))
            vol_irregular[(fmt, vol)] += 1

        has_image = None
        if image_dir:
            has_image = find_image(rec, image_dir, rename_map, index=image_index) is not None
            if not has_image:
                missing.append((rec.json_path, rec.stem))

        toh_only = fill is not None and fill < FILL_MIN      # 쪽 단위 판정 (참고용)
        difficulties.append(str(rec.meta.get("Publication_difficulty", "")))
        manifest.append([
            rec.stem, Path(rec.json_path).name, fmt, rec.work_name, vol, rec.width, rec.height,
            len(rec.chars), n_cols, "" if fill is None else round(fill, 3),
            "" if rho is None else round(rho, 3), n_rev, len(gaps), gap_cols,
            int(toh_only), int(gap_cols > 0), "" if has_image is None else int(has_image),
            int((rho is None or rho <= RHO_MAX) and has_image is not False),   # [17] 권 판정 후 갱신
        ])
        if i % 2000 == 0:
            print(f"  {i:,}쪽 처리...")

    # ── summary.md ──────────────────────────────────────────
    total_p, total_c = sum(pages.values()), sum(chars.values())
    lines = ["# 라벨 점검 결과", "", f"- 라벨 경로: `{label_dir}`", f"- 라벨 파일 수: {total_p:,}",
             f"- 읽기 실패 JSON: {len(parse_errors):,}  (parse_errors.csv)",
             "", "| 유형 | 쪽 수 | 글자 수 | 글자 비율 | 작품 수 | 권 수 |", "|---|---:|---:|---:|---:|---:|"]
    for fmt in sorted(pages):
        n_vol = sum(len(volumes[(fmt, w)]) for w in works[fmt])
        lines.append(f"| {fmt} | {pages[fmt]:,} | {chars[fmt]:,} | "
                     f"{chars[fmt] / max(total_c, 1):.1%} | {len(works[fmt])} | {n_vol} |")
    lines.append(f"| 합계 | {total_p:,} | {total_c:,} | 100% | | |")

    sparse = [(f, v) for (f, v), fills in vol_fill.items()
              if fills and statistics.median(fills) < FILL_MIN]
    # [수정 2026-10-11] 현토 판정은 '권' 단위로 한다. 쪽 단위로만 판정하면 토를 촘촘히 단 쪽
    # (예기문두언독 10쪽, 채움 0.62~0.76)이 기준을 넘어 RQ1 에 섞여 들어왔다.
    # 라벨 정책은 권(문헌)마다 정해지므로, 권 중앙값으로 판정해 권 전체를 같이 제외한다.
    sparse_vols = {v for _, v in sparse}
    for row in manifest:
        row.append(int(row[4] in sparse_vols))                 # [18] vol_toh_only
        if row[18]:
            row[17] = 0
    for row, diff in zip(manifest, difficulties):
        row.append(diff)                                       # [19] difficulty (Publication_difficulty)
    lines += [
        "",
        f"- 읽기 순서 규약 위반 쪽 (ρ > {RHO_MAX}): {len(order_viol):,}  ← 0 이어야 정상 (order_violations.csv)",
        f"- 레이아웃 불규칙 쪽 (국소 역전 ≥ 1): {len(irregular):,}  ← 정보용 (layout_irregular.csv)",
        f"- 열 내부 큰 간격이 있는 쪽 (라벨 없는 글자 의심): {sum(r[15] for r in manifest):,}  "
        f"← 인식 평가 시 무시 영역 처리 대상",
        f"- RQ1 사용 가능 쪽 (rq1_eligible, 현토 권 전체 제외): {sum(r[17] for r in manifest):,} / {total_p:,}"
        f"  (page_manifest.csv)",
        f"- 토 전용 라벨 의심 권 (col 세로 채움 비율 중앙값 < {FILL_MIN}): "
        + (", ".join(f"{v}({f})" for f, v in sorted(sparse)) if sparse else "없음"),
    ]
    if image_dir:
        lines.append(f"- 이미지 없는 라벨: {len(missing):,}")

    elig = defaultdict(lambda: [0, set(), 0])                  # fmt → [쪽, 작품, 간격 있는 쪽]
    for row in manifest:
        if row[17]:
            e = elig[row[2]]
            e[0] += 1
            e[1].add(row[3])
            e[2] += row[15]
    lines += ["", "## RQ1 사용 가능 데이터 구성", "",
              "| 유형 | 쪽 수 | 작품 수 | 열 내부 간격 있는 쪽 |", "|---|---:|---:|---:|"]
    for fmt in sorted(elig):
        n, ws, g = elig[fmt]
        lines.append(f"| {fmt} | {n:,} | {len(ws)} | {g:,} |")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ── works.csv ───────────────────────────────────────────
    with open(out_dir / "works.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["format", "work", "volumes", "pages", "chars"])
        for fmt in sorted(works):
            for work, (p, c) in sorted(works[fmt].items()):
                w.writerow([fmt, work, " | ".join(sorted(volumes[(fmt, work)])), p, c])

    # ── volumes.csv ─────────────────────────────────────────
    with open(out_dir / "volumes.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["format", "volume", "pages", "main_resolution", "char_w_median_px",
                    f"char_w_at_imgsz{args.imgsz}_px", "chars_per_col_median",
                    "col_fill_median", "irregular_pages", "gap_col_ratio", "sparse_toh_suspect"])
        for (fmt, vol), sizes in sorted(vol_sizes.items()):
            (vw, vh), _ = sizes.most_common(1)[0]
            cw = statistics.median(vol_charw[(fmt, vol)]) if vol_charw[(fmt, vol)] else 0
            cm = statistics.median(vol_colmed[(fmt, vol)]) if vol_colmed[(fmt, vol)] else 0
            fm = statistics.median(vol_fill[(fmt, vol)]) if vol_fill[(fmt, vol)] else 0
            w.writerow([fmt, vol, vol_pages[(fmt, vol)], f"{vw}x{vh}", round(cw, 1),
                        round(cw * args.imgsz / max(vw, vh, 1), 1), cm, round(fm, 2),
                        vol_irregular[(fmt, vol)],
                        round(vol_gapcols[(fmt, vol)] / max(vol_cols[(fmt, vol)], 1), 3),
                        int(fm < FILL_MIN)])

    # ── page_manifest.csv: 쪽 단위 지표 (분할·필터링의 단일 근거) ──
    with open(out_dir / "page_manifest.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["stem", "json_file", "format", "work", "volume", "width", "height",
                    "n_chars", "n_cols", "col_fill", "rho", "local_reversals", "n_gaps",
                    "gap_cols", "toh_only", "has_inline_gap", "has_image", "rq1_eligible",
                    "vol_toh_only", "difficulty"])
        w.writerows(manifest)

    # ── 상세 목록 ───────────────────────────────────────────
    for name, header, rows in (("order_violations.csv", ["json_path", "stem", "rho"], order_viol),
                               ("layout_irregular.csv", ["json_path", "stem", "local_reversals"], irregular),
                               ("missing_images.csv", ["json_path", "stem"], missing),
                               ("parse_errors.csv", ["json_path", "error"], parse_errors)):
        with open(out_dir / name, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)

    print("\n".join(lines))
    print(f"\n저장: {out_dir}")


if __name__ == "__main__":
    main()
