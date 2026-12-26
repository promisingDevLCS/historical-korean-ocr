"""RQ2 CRNN 학습용 라인 크롭 데이터셋 — split-v1 정답 라인(같은 col 글자들의 외접 박스, 위→아래 토큰)을 원본 해상도에서 자른다.

라인 정의: src/data/aihub_parser.line_boxes (라인 탐지기 line_640 의 학습 라벨과 같은 정의).
크롭: src/recognize/crnn.line_crop (폭 48, 비율 유지, 둘레 8px 문맥, 높이 최대 1920) — 추론(eval_rq2)과 같은 함수.
이미지: data/yolo/char/images/<분할> 을 컬러로 읽어 BGR2GRAY (cnn_v1·eval_e2e 와 같은 원본 그레이, 블러 없음).
어휘: cnn_v1 과 같은 label_map (기본 data/crops/meta) — 두 인식기의 출력 공간을 같게 해 비교를 공정하게 한다. 밖의 글자는 <UNK>.
쪽 표본: build_crop_dataset 과 같은 규칙(분할별 seed 42 + 순번). 기본 train 40% (디스크), val 20% (= cnn_v1 의 val 표본과 같은 쪽).
출력 (data/ 커밋 제외)
  data/lines/<분할>/x.bin   : (Σ 높이, 64) uint8 원시 배열 (np.memmap 으로 읽음; 라인마다 연속 구간)
  data/lines/<분할>/index.npy : (N, 3) int64 = 시작 행, 행 수, 쪽 번호
  data/lines/<분할>/y_flat.npy, y_off.npy : 라벨 id 를 이어 붙인 배열과 라인별 시작 위치 (N+1)
  data/lines/<분할>/pages.csv, data/lines/manifest.json, reports/lines/summary.md·manifest.json
실행: python scripts/build_line_dataset.py --dry-run → python scripts/build_line_dataset.py
복잡도: 크롭 O(Σ 라인 화소). 쓰기는 순차 추가(append)라 메모리는 작업자당 쪽 1장.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.common import PROJECT_ROOT, load_config  # noqa: E402
from src.data import line_boxes, parse_page  # noqa: E402
from src.recognize.crnn import MARGIN, MAX_H, WIDTH  # noqa: E402

SW = WIDTH + 2 * MARGIN


def _work(task):
    import cv2
    from src.common import imread
    from src.recognize.crnn import line_crop
    cv2.setNumThreads(1)
    ip, boxes, lw, lh = task
    img = imread(ip)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    ih, iw = gray.shape[:2]
    sx, sy = lw / iw, lh / ih
    out = []
    for x1, y1, x2, y2 in boxes:
        out.append(line_crop(gray, (x1 / sx, y1 / sy, x2 / sx, y2 / sy)))
    return out


def main() -> None:
    from build_crop_dataset import find_image, git_info, sha1
    from src.common import safe_console
    from src.recognize import LabelMap
    safe_console()
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default=None)
    ap.add_argument("--split", default=str(PROJECT_ROOT / "reports" / "split" / "split.csv"))
    ap.add_argument("--subsets", nargs="+", default=["train", "val"], choices=("train", "val", "test"))
    ap.add_argument("--data-root", default=str(PROJECT_ROOT / "data" / "yolo"))
    ap.add_argument("--raw-labels", default=None)
    ap.add_argument("--label-meta", default=str(PROJECT_ROOT / "data" / "crops" / "meta"))
    ap.add_argument("--out", default=str(PROJECT_ROOT / "data" / "lines"))
    ap.add_argument("--reports", default=str(PROJECT_ROOT / "reports" / "lines"))
    ap.add_argument("--frac-train", type=float, default=0.4)
    ap.add_argument("--frac-val", type=float, default=0.2)
    ap.add_argument("--frac-test", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 2)))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.env)
    seed = cfg["project"]["seed"]
    labels = LabelMap.load(args.label_meta)
    raw_labels = args.raw_labels or cfg["paths"]["raw_labels"]
    out, rep = Path(args.out), Path(args.reports)
    t0 = time.time()
    with open(args.split, encoding="utf-8-sig") as f:
        allrows = list(csv.DictReader(f))
    by_split = {s: sorted([r for r in allrows if r["split"] == s], key=lambda r: r["json_file"]) for s in ("train", "val", "test")}
    if args.limit:
        by_split = {s: rs[:args.limit] for s, rs in by_split.items()}
    jidx = {}
    for root, _, files in os.walk(raw_labels):
        for fn in files:
            if fn.lower().endswith(".json"):
                jidx[fn] = os.path.join(root, fn)
    if not any(r["json_file"] in jidx for s in args.subsets for r in by_split[s]):
        sys.exit('[중단] 라벨 JSON 을 찾지 못했습니다. configs/paths_local.yaml 의 경로를 확인하세요')

    fracs = {"train": args.frac_train, "val": args.frac_val, "test": args.frac_test}
    stats = {}
    for k, s in enumerate(("train", "val", "test")):
        if s not in args.subsets:
            continue
        rs = by_split[s]
        rng = np.random.default_rng(seed + k)                       # build_crop_dataset 과 같은 표본 규칙
        m = len(rs) if fracs[s] >= 1 else int(round(fracs[s] * len(rs)))
        idx = np.sort(rng.choice(len(rs), size=m, replace=False)) if m < len(rs) else np.arange(len(rs))
        pages = []
        for i in idx:
            r = rs[i]
            jp = jidx.get(r["json_file"])
            if jp is None:
                continue
            rec = parse_page(jp)
            lns = line_boxes(rec)
            if not lns:
                continue
            pages.append({"row": r, "rec": rec, "lines": lns})
        n_lines = sum(len(p["lines"]) for p in pages)
        n_tok = sum(len(ln.texts) for p in pages for ln in p["lines"])
        est_rows = sum((min(MAX_H, round((ln.y2 - ln.y1) * WIDTH / max(1.0, ln.x2 - ln.x1))) + 2 * MARGIN)
                       for p in pages for ln in p["lines"])
        stats[s] = {"pages_total": len(rs), "pages": len(pages), "frac": fracs[s], "lines": n_lines, "tokens": n_tok,
                    "works": len({p["row"]["work"] for p in pages}), "disk_gb_est": est_rows * SW / 1e9,
                    "unk_rate": float(np.mean([labels.encode(t) == 0 for p in pages for ln in p["lines"] for t in ln.texts]))
                    if n_tok else 0.0}
        print(f"  {s}: 쪽 {len(pages):,}/{len(rs):,} ({fracs[s]}), 라인 {n_lines:,}, 글자 {n_tok:,}, 작품 {stats[s]['works']}, "
              f"<UNK> {stats[s]['unk_rate']:.4f}, 디스크 약 {stats[s]['disk_gb_est']:.1f}GB (라벨 좌표 기준 추정)")
        if args.dry_run:
            continue
        d = out / s
        d.mkdir(parents=True, exist_ok=True)
        img_dir = Path(args.data_root) / "char" / "images" / s
        tasks, keep = [], []
        for j, p in enumerate(pages):
            ip = find_image(img_dir, Path(p["row"]["json_file"]).stem)
            if ip is None:
                continue
            tasks.append((str(ip), [(ln.x1, ln.y1, ln.x2, ln.y2) for ln in p["lines"]], p["rec"].width, p["rec"].height))
            keep.append(j)
        index, yflat, yoff, row0, fail, squeezed = [], [], [0], 0, 0, 0
        t1 = time.time()
        with open(d / "x.bin", "wb") as fb, Pool(args.workers) as pool:
            for q, crops in enumerate(pool.imap(_work, tasks, chunksize=2)):
                p = pages[keep[q]]
                for ln, c in zip(p["lines"], crops):
                    if c is None:
                        fail += 1
                        continue
                    squeezed += int(c.shape[0] - 2 * MARGIN >= MAX_H)
                    fb.write(np.ascontiguousarray(c).tobytes())
                    index.append((row0, c.shape[0], q))
                    row0 += c.shape[0]
                    yflat += [labels.encode(t) for t in ln.texts]
                    yoff.append(len(yflat))
                if (q + 1) % 500 == 0 or q + 1 == len(tasks):
                    print(f"  {s} {q + 1}/{len(tasks)}쪽 ({time.time() - t1:.0f}s)", flush=True)
        np.save(d / "index.npy", np.array(index, np.int64).reshape(-1, 3))
        np.save(d / "y_flat.npy", np.array(yflat, np.int32))
        np.save(d / "y_off.npy", np.array(yoff, np.int64))
        with open(d / "pages.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["page_idx", "json_file", "stem", "work", "format", "res_group", "in_main", "n_lines"])
            for q, j in enumerate(keep):
                r = pages[j]["row"]
                w.writerow([q, r["json_file"], r["stem"], r["work"], r["format"], r["res_group"], r["in_main"],
                            len(pages[j]["lines"])])
        stats[s].update(rows=row0, stored_lines=len(index), crop_fail=fail, squeezed=squeezed,
                        disk_gb=row0 * SW / 1e9, seconds=round(time.time() - t1))
        print(f"  {s}: 저장 라인 {len(index):,}, 실패 {fail}, 높이 압축 {squeezed}, {row0 * SW / 1e9:.2f}GB")
    if args.dry_run:
        print("--dry-run: 여기서 멈춥니다")
        return
    manifest = {"argv": sys.argv, "seed": seed, "width": WIDTH, "margin": MARGIN, "max_h": MAX_H, "store_width": SW,
                "n_classes": len(labels), "label_meta": args.label_meta,
                "label_map_sha1": sha1(Path(args.label_meta) / "label_map.json"), "subsets": stats,
                "split_sha1": sha1(args.split), "git": git_info(), "elapsed_s": round(time.time() - t0)}
    for p in (out, rep):
        p.mkdir(parents=True, exist_ok=True)
        (p / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    L = ["# CRNN 라인 데이터셋 (build_line_dataset.py)", "",
         f"- 정답 라인(col 외접 박스), 폭 {WIDTH}px 비율 유지 + 둘레 {MARGIN}px, 높이 최대 {MAX_H}, 원본 그레이, 어휘 {len(labels):,} (cnn_v1 과 같음)", "",
         "| 분할 | 쪽 (표본/전체) | 작품 | 라인 | 글자 | <UNK> | 실패 | 높이 압축 | 디스크 |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for s, st in stats.items():
        L.append(f"| {s} | {st['pages']:,}/{st['pages_total']:,} ({st['frac']}) | {st['works']} | {st.get('stored_lines', 0):,} | "
                 f"{st['tokens']:,} | {st['unk_rate']:.4f} | {st.get('crop_fail', '')} | {st.get('squeezed', '')} | {st.get('disk_gb', 0):.1f}GB |")
    (rep / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
