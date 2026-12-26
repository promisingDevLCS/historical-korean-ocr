"""RQ2 E2E 평가 — 글자 방식(글자 탐지 + CNN) vs 라인 방식(라인 탐지 + CRNN+CTC), 같은 쪽에서 짝지어 비교.

조건 (쪽마다, 모두 같은 탐지 캐시 outputs/e2e/cache/<분할>)
  C_S0 : 글자 탐지 char_640 + cnn_v1, 순서 S0 (RQ1 기준선; test 의 e2e_test_cnn_v1 S0 와 같아야 함)
  C_A  : 같은 글자 + 안 A 순서
  L    : 라인 탐지 line_640 → 띠 규칙 순서(order_lines_only, 안 A 와 같은 규칙) → 라인마다 CRNN → evaluate_page_lines
  LG   : 정답 라인 박스 + 정답 순서 → CRNN (라인 탐지·순서 오류를 뺀 '인식만' 상한)
지표: page CER (주), 라인 매칭 CER(L·LG: 예측 라인과 정답 라인을 IoU 0.5 로 짝지은 라인별 CER — 글자 방식의 line CER 과 정의가 다름,
  표에 따로 적음). 짝 차이는 작품 군집 부트스트랩.
RQ2 주 비교 = C_S0 − L (양수 = 라인 방식이 오류가 적음), 보조 = C_A − L (같은 라인 순서 규칙 아래 인식 방식만 다름), L − LG.
쪽: val = 인식기 조기 종료 쪽(data/crops/val/pages.csv — data/lines/val 과 같은 쪽) 제외 후 25% 표본(seed 42, rq3_gate 와 같은 쪽),
    test = 전체 (모델 확정 후 1회).
실행: python scripts/eval_rq2.py --subset val [--limit 20] → python scripts/eval_rq2.py --subset test
출력: reports/rq2/<이름>/{per_page.csv, summary.md, run_meta.json}
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.common import PROJECT_ROOT, load_config  # noqa: E402
from src.data import line_boxes, parse_page  # noqa: E402
from src.evaluate import (PredChar, PredLine, bootstrap_ratio, evaluate_page, evaluate_page_lines,  # noqa: E402
                          greedy_match, iou_matrix, paired_diff)
from src.order import order_by_lines, order_lines_only, sort_columns_prev  # noqa: E402

CONDS = ("C_S0", "C_A", "L", "LG")
KEYS = ("page_errors", "page_sub", "page_del", "page_ins", "line_errors")


def summarize(rows, args, meta):
    L = [f"# RQ2 E2E: 글자 방식 vs 라인 방식(CRNN+CTC) — {args.subset}", "",
         f"- 쪽 {len(rows)} / 작품 {len({r['work'] for r in rows})}; CNN `{meta['cnn']}` (sha1 {meta['cnn_sha1'][:10]}), "
         f"CRNN `{meta['crnn']}` (sha1 {meta['crnn_sha1'][:10]})",
         "- C_S0/C_A = 글자 탐지 + CNN (순서 S0 / 안 A), L = 라인 탐지 + 띠 순서 + CRNN, LG = 정답 라인·정답 순서 + CRNN (인식만)",
         f"- 무시 영역 끔, CI = 작품 군집 부트스트랩 B={args.B}", ""]
    groups = [("주: in_main=1", [r for r in rows if str(r["in_main"]) == "1"]), ("전체", rows)]
    groups += [(f"유형 {f}", [r for r in rows if r["format"] == f and str(r["in_main"]) == "1"]) for f in sorted({r["format"] for r in rows})]
    groups += [(f"해상도 {g}", [r for r in rows if r["res_group"] == g and str(r["in_main"]) == "1"])
               for g in sorted({r["res_group"] for r in rows})]
    L += ["## page CER [작품 CI]", "", "| 부분집합 | 쪽 | 작품 | " + " | ".join(CONDS) + " |", "|---|---:|---:|" + "---|" * len(CONDS)]
    for gname, rs in groups:
        if not rs:
            continue
        n, g = [r["n_ref"] for r in rs], [r["work"] for r in rs]
        cis = [bootstrap_ratio([r[f"{c}_page_errors"] for r in rs], n, groups=g, B=args.B) for c in CONDS]
        L.append(f"| {gname} | {len(rs)} | {len(set(g))} | " + " | ".join(f"{ci.point:.4f} [{ci.lo:.4f}, {ci.hi:.4f}]" for ci in cis) + " |")
    L += ["", "## 짝 차이 (page CER; 양수 = 뒤 조건이 오류가 적음)", "",
          "| 부분집합 | C_S0 − L (RQ2 주) | C_A − L (같은 순서 규칙) | L − LG (라인 탐지·순서 몫) |", "|---|---|---|---|"]
    for gname, rs in groups:
        if not rs:
            continue
        n, g = [r["n_ref"] for r in rs], [r["work"] for r in rs]
        cells = []
        for a, b in (("C_S0", "L"), ("C_A", "L"), ("L", "LG")):
            ci, p = paired_diff([r[f"{a}_page_errors"] for r in rs], [r[f"{b}_page_errors"] for r in rs], n, groups=g, B=args.B)
            cells.append(f"{ci.point:+.4f} [{ci.lo:+.4f}, {ci.hi:+.4f}] P(≤0)≈{p:.3f}")
        L.append(f"| {gname} | " + " | ".join(cells) + " |")
    main = groups[0][1] or rows
    n = sum(r["n_ref"] for r in main)
    L += ["", "## 오류 분해 (주 부분집합, page; 치환/삭제/삽입) 와 라인 단위 CER", "",
          "| 조건 | 치환 | 삭제 | 삽입 | line CER* |", "|---|---:|---:|---:|---:|"]
    for c in CONDS:
        L.append(f"| {c} | " + " | ".join(f"{sum(r[f'{c}_page_{k}'] for r in main) / n:.4f}" for k in ("sub", "del", "ins")) +
                 f" | {sum(r[f'{c}_line_errors'] for r in main) / n:.4f} |")
    L += ["", "*line CER: C_* 는 예측 글자를 정답 라인에 배정한 라인별 CER(evaluate_page), L·LG 는 예측 라인-정답 라인 IoU 매칭 CER",
          "(evaluate_page_lines; 매칭 안 된 정답 라인은 전부 삭제). 정의가 달라 C 와 L 사이 직접 비교는 page CER 로만 한다.",
          f"- 라인 탐지: 정답 라인 재현율(IoU 0.5) {sum(r['lineDet_tp'] for r in rows) / max(1, sum(r['n_gt_lines'] for r in rows)):.4f}"]
    return "\n".join(L)


def main() -> None:
    import cv2
    import torch
    from eval_e2e import detect_cached, find_image, git_info, recognize_cnn, sha1
    from lm_rescore import label_index
    from src.common import imread, resolve_device, safe_console
    from src.recognize import LabelMap, load_cnn
    from src.recognize.crnn import CRNN, recognize_lines
    safe_console()
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default=None)
    ap.add_argument("--subset", default="val", choices=("val", "test"))
    ap.add_argument("--split", default=str(PROJECT_ROOT / "reports" / "split" / "split.csv"))
    ap.add_argument("--raw-labels", default=None)
    ap.add_argument("--data-root", default=str(PROJECT_ROOT / "data" / "yolo"))
    ap.add_argument("--cnn", default=str(PROJECT_ROOT / "outputs" / "recognizer" / "cnn_v1" / "best_model.pt"))
    ap.add_argument("--cnn-meta", default=str(PROJECT_ROOT / "outputs" / "recognizer" / "cnn_v1" / "meta"))
    ap.add_argument("--crnn-dir", default=str(PROJECT_ROOT / "outputs" / "recognizer" / "crnn_v1"))
    ap.add_argument("--det-cache", default=None)
    ap.add_argument("--exclude-pages", default=str(PROJECT_ROOT / "data" / "crops" / "val" / "pages.csv"))
    ap.add_argument("--frac", type=float, default=0.25)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--device", default=None)
    ap.add_argument("--name", default=None)
    ap.add_argument("--reports-root", default=str(PROJECT_ROOT / "reports" / "rq2"))
    ap.add_argument("--char-weights", default=str(PROJECT_ROOT / "runs" / "char" / "char_640" / "weights" / "best.pt"))
    ap.add_argument("--line-weights", default=str(PROJECT_ROOT / "runs" / "line" / "line_640" / "weights" / "best.pt"))
    args = ap.parse_args()

    cfg = load_config(args.env)
    seed = cfg["project"]["seed"]
    device = args.device or resolve_device(cfg["project"].get("device", "auto"))
    labels = LabelMap.load(args.cnn_meta)
    crnn_dir = Path(args.crnn_dir)
    lm2 = LabelMap.load(crnn_dir / "meta")
    if lm2.char2id != labels.char2id:
        sys.exit("[중단] CNN 과 CRNN 의 어휘가 다릅니다")
    cnn = load_cnn(args.cnn, len(labels), device=device)
    conf = json.loads((crnn_dir / "crnn_config.json").read_text(encoding="utf-8"))
    crnn = CRNN(conf["num_classes"], conf["width_mult"], conf["hidden"]).to(device)
    crnn.load_state_dict(torch.load(str(crnn_dir / "best_model.pt"), map_location=device, weights_only=True))
    crnn.eval()

    with open(args.split, encoding="utf-8-sig") as f:
        rows = sorted([r for r in csv.DictReader(f) if r["split"] == args.subset], key=lambda r: r["json_file"])
    if args.subset == "val":
        excl = set()
        if Path(args.exclude_pages).exists():
            with open(args.exclude_pages, encoding="utf-8-sig") as f:
                excl = {r["json_file"] for r in csv.DictReader(f)}
        rows = [r for r in rows if r["json_file"] not in excl]
        m = int(round(args.frac * len(rows)))
        if m < len(rows):
            rows = [rows[i] for i in np.sort(np.random.default_rng(seed).choice(len(rows), m, replace=False))]
    if args.limit:
        rows = rows[:args.limit]
    jidx = label_index(args.raw_labels or cfg["paths"]["raw_labels"])
    if sum(r["json_file"] in jidx for r in rows) == 0:
        sys.exit('[중단] 라벨 JSON 을 찾지 못했습니다. configs/paths_local.yaml 의 경로를 확인하세요')
    print(f"{args.subset} {len(rows)}쪽 / 장치 {device}")
    img_dir = Path(args.data_root) / "char" / "images" / args.subset
    dcache = Path(args.det_cache or PROJECT_ROOT / "outputs" / "e2e" / "cache" / args.subset)
    cdet = ldet = None
    out_rows, t0 = [], time.time()
    for k, r in enumerate(rows, 1):
        name = Path(r["json_file"]).stem
        jp = jidx.get(r["json_file"])
        if jp is None:
            continue
        rec = parse_page(jp)
        if not rec.chars:
            continue
        ip = find_image(img_dir, name)
        dp = dcache / f"{name}.npz"
        if not dp.exists() and cdet is None:
            from src.detect import YOLODetector
            dc, dl = cfg["detector"]["char"], cfg["detector"]["line"]
            cdet = YOLODetector(args.char_weights, device=device, imgsz=dc["imgsz"], conf=dc["conf"], iou=dc["iou"], max_det=dc["max_det"])
            ldet = YOLODetector(args.line_weights, device=device, imgsz=dl["imgsz"], conf=dl["conf"], iou=dl["iou"], max_det=dl["max_det"])
        img = imread(ip)
        det = detect_cached(dp, img, cdet, ldet)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        ih, iw = gray.shape[:2]
        sc = np.array([rec.width / iw, rec.height / ih] * 2)
        cbi = np.asarray(det["char"], float).reshape(-1, 4)
        lbi = np.asarray(det["line"], float).reshape(-1, 4)
        cb, lb = cbi * sc, lbi * sc
        row = {"name": name, "stem": r["stem"], "work": r["work"], "format": r["format"], "res_group": r["res_group"],
               "in_main": r["in_main"], "n_ref": len(rec.chars), "n_pred": len(cb), "n_pred_lines": len(lb)}
        texts = recognize_cnn(cnn, labels, gray, cbi, device) if len(cbi) else []
        for c, order in (("C_S0", sort_columns_prev(cb)[0] if len(cb) else []), ("C_A", order_by_lines(cb, lb).order)):
            m = evaluate_page(rec, [PredChar(*cb[i], texts[i]) for i in order], iou_thr=args.iou, use_ignore=False)
            for key in KEYS:
                row[f"{c}_{key}"] = m[key]
        lo = order_lines_only(lb) if len(lb) else []
        ids = recognize_lines(crnn, gray, [lbi[i] for i in lo], device) if lo else []
        preds = [PredLine(*lb[i], tuple(labels.decode(t) for t in s)) for i, s in zip(lo, ids)]
        m = evaluate_page_lines(rec, preds)
        for key in KEYS:
            row[f"L_{key}"] = m[key]
        gls = line_boxes(rec)
        gbi = [(g.x1 / sc[0], g.y1 / sc[1], g.x2 / sc[0], g.y2 / sc[1]) for g in gls]
        ids = recognize_lines(crnn, gray, gbi, device) if gls else []
        m = evaluate_page_lines(rec, [PredLine(g.x1, g.y1, g.x2, g.y2, tuple(labels.decode(t) for t in s)) for g, s in zip(gls, ids)])
        for key in KEYS:
            row[f"LG_{key}"] = m[key]
        row["n_gt_lines"] = len(gls)
        row["lineDet_tp"] = (len(greedy_match(iou_matrix(lb, np.array([(g.x1, g.y1, g.x2, g.y2) for g in gls], float)), 0.5))
                             if len(lb) and gls else 0)
        out_rows.append(row)
        if k % 100 == 0 or k == len(rows):
            nn = sum(x["n_ref"] for x in out_rows)
            print(f"  {k}/{len(rows)}쪽 ({time.time() - t0:.0f}s) " +
                  " ".join(f"{c} {sum(x[f'{c}_page_errors'] for x in out_rows) / nn:.4f}" for c in CONDS), flush=True)
    if not out_rows:
        sys.exit("[중단] 평가한 쪽이 없습니다")
    out = Path(args.reports_root) / (args.name or f"rq2_{args.subset}")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "per_page.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    meta = {"argv": sys.argv, "subset": args.subset, "n_pages": len(out_rows), "cnn": args.cnn, "cnn_sha1": sha1(args.cnn),
            "crnn": str(crnn_dir / "best_model.pt"), "crnn_sha1": sha1(crnn_dir / "best_model.pt"), "crnn_config": conf,
            "split_sha1": sha1(args.split), "git": git_info(), "elapsed_s": round(time.time() - t0)}
    (out / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    text = summarize(out_rows, args, meta)
    (out / "summary.md").write_text(text + "\n", encoding="utf-8")
    print("\n" + text + f"\n\n저장: {out}")


if __name__ == "__main__":
    main()
