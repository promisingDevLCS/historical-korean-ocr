"""RQ1 End-to-End 평가 — 같은 글자 탐지·같은 인식 결과에 '읽기 순서 방식'만 바꿔 비교한다 (split-v1).

파이프라인 (쪽마다)
  1. 글자 탐지: char_640 을 원본 쪽 이미지에 적용 (data/yolo/char/images/<분할>, 학습 때와 같은 입력)
  2. 라인 탐지: line_640 (안 A 용)
  3. 읽기 순서 (조건)
       S0   기준선: 선행 열 클러스터링 정렬 (노이즈 필터 끔) — RQ1 주 비교의 기준
       S0F  선행 그대로: 노이즈 필터(작은 박스·오른쪽 5% 제거, 640 패딩 좌표 기준) + 열 클러스터링
       A    안 A: 예측 라인에 글자 배정 → 라인 오른쪽→왼쪽(띠 단위), 라인 안 위→아래
       AG   안 A 상한: 라인 박스로 정답 라인을 쓴 것 (라인 탐지 오류를 뺀 정렬 성능)
  4. 인식 (조건)
       oracle  매칭(IoU ≥ 0.5)된 예측에는 정답 글자, 아닌 예측(오탐)에는 <UNK>.
               → 인식기와 무관하게 '탐지 + 정렬' 만 평가. **RQ1 주 지표.**
       cnn     원본 해상도 그레이 크롭 → CNN (--cnn, --label-meta). 지정하지 않으면 건너뛴다.
               주의: 선행 CNN 은 split-v1 이전의 무작위 분할로 학습 → test 쪽을 학습에 봤을 수 있다(누수).
               split-v1 train 으로 다시 학습한 모델이 나오기 전까지 cnn 결과는 참고용.
지표 (src/evaluate/page.py, 무시 영역 끔 = 논문 계획 주 비교 규칙)
  page CER(쪽 토큰열), line CER(라인 사이 순서 무시), page−line ≈ 라인 간 순서 오류 몫, τ, 글자 탐지 TP/FP/FN.
신뢰구간: 작품 단위 군집 부트스트랩, 짝 차이는 같은 재표본 (src/evaluate/bootstrap.py).
주 결과 = in_main=1 (라벨 피복률 ≥ 0.7) 부분집합, 전체 test 도 함께 보고.

실행 (저장소 루트)
  python scripts/eval_e2e.py --limit 20                       # 먼저 20쪽으로 동작 확인
  python scripts/eval_e2e.py                                  # test 전체 (oracle 만)
  python scripts/eval_e2e.py --cnn <best_model.pt> --label-meta <label_map.json 폴더>   # cnn 까지
출력: reports/e2e/<--name>/per_page.csv, summary.md, run_meta.json,
     outputs/e2e/cache/<분할>/<이름>.npz (탐지 결과 캐시 — 정렬·인식만 바꿔 다시 돌릴 때 탐지를 건너뜀, 커밋 제외)
비용: 쪽마다 탐지 2회(GPU 수십 ms) + 평가 (조건 수 × O(nm) 편집 거리). test 4,582쪽 기준 수십 분 (추정, 검증 필요).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import PROJECT_ROOT, imread, load_config  # noqa: E402
from src.data import line_boxes, parse_page, reading_order  # noqa: E402
from src.evaluate import (UNK, PredChar, bootstrap_ratio, evaluate_page, greedy_match,  # noqa: E402
                          iou_matrix, paired_diff)
from src.order import noise_filter_prev, order_by_lines, sort_columns_prev  # noqa: E402

ORDERS = ("S0", "S0F", "A", "AG")
KEYS = ("page_errors", "page_n_ref", "page_sub", "page_del", "page_ins", "line_errors", "line_n_ref",
        "tau", "tau_n", "char_tp", "char_fp", "char_fn")


def sha1(p) -> str:
    p = Path(p)
    return hashlib.sha1(p.read_bytes()).hexdigest() if p.exists() else ""


def git_info() -> dict:
    def run(*cmd):
        try:
            return subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception:
            return ""
    status = run("git", "status", "--porcelain")
    return {"commit": run("git", "rev-parse", "HEAD"), "dirty": bool(status),
            "dirty_files": status.splitlines()[:50]}


def find_image(img_dir: Path, name: str) -> Path:
    for ext in (".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG"):
        p = img_dir / (name + ext)
        if p.exists():
            return p
    raise FileNotFoundError(f"이미지 없음: {img_dir / name}.*")


def detect_cached(cache: Path, img, cdet, ldet) -> Dict[str, np.ndarray]:
    if cache.exists():
        z = np.load(cache)
        return {k: z[k] for k in z.files}
    c = cdet.predict(img)
    lns = ldet.predict(img)
    out = {"char": np.array([d.xyxy for d in c], float).reshape(-1, 4),
           "char_conf": np.array([d.conf for d in c], float),
           "line": np.array([d.xyxy for d in lns], float).reshape(-1, 4),
           "line_conf": np.array([d.conf for d in lns], float),
           "img_hw": np.array(img.shape[:2])}
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **out)
    return out


def recognize_cnn(model, labels, gray, boxes_img, device) -> List[str]:
    from src.recognize import predict
    H, W = gray.shape[:2]
    crops, idx = [], []
    for i, (x1, y1, x2, y2) in enumerate(boxes_img):
        x1, y1 = max(0, int(x1)), max(0, int(y1))          # 선행 크롭 규칙: int 절사 후 경계 클립
        x2, y2 = min(W, int(x2)), min(H, int(y2))
        if x2 > x1 and y2 > y1:
            crops.append(gray[y1:y2, x1:x2])
            idx.append(i)
    texts = [UNK] * len(boxes_img)                          # 빈 크롭은 <UNK> (선행은 건너뜀 — 차이는 극소)
    if crops:
        ids, _ = predict(model, crops, device=device)
        for i, k in zip(idx, ids):
            texts[i] = labels.decode(int(k))
    return texts


def summarize(rows: List[dict], recogs: List[str], args, meta: dict) -> str:
    L = ["# RQ1 End-to-End 평가 (eval_e2e.py)", "",
         f"- 분할: {args.subset} (split-v1), 쪽 {len(rows)} / 작품 {len({r['work'] for r in rows})}",
         f"- 글자 탐지 `{meta['char_weights']}` (sha1 {meta['char_sha1'][:10]}), 라인 탐지 `{meta['line_weights']}`"
         f" (sha1 {meta['line_sha1'][:10]})",
         f"- 인식: {', '.join(recogs)}" + (f" / CNN `{meta.get('cnn')}` (sha1 {meta.get('cnn_sha1', '')[:10]})"
                                          if "cnn" in recogs else ""),
         f"- 매칭 IoU {args.iou}, 무시 영역 끔, CI = 작품 단위 부트스트랩 B={args.B} (seed 42)",
         "- 조건: S0 열 클러스터링(필터 끔, 기준) / S0F 선행 그대로(필터 켬) / A 예측 라인 기반 / AG 정답 라인 기반(상한)", ""]
    groups = [("주 결과: in_main=1", [r for r in rows if str(r["in_main"]) == "1"]), ("test 전체", rows)]
    groups += [(f"유형 {f}", [r for r in rows if r["format"] == f and str(r["in_main"]) == "1"])
               for f in sorted({r["format"] for r in rows})]
    groups += [(f"해상도 {g}", [r for r in rows if r["res_group"] == g and str(r["in_main"]) == "1"])
               for g in sorted({r["res_group"] for r in rows})]
    for rec in recogs:
        L += [f"## 인식 = {rec}", "",
              "| 부분집합 | 쪽 | 작품 | 조건 | page CER [작품 CI] | line CER | page−line | τ 평균 | 글자 재현율 |",
              "|---|---:|---:|---|---|---:|---:|---:|---:|"]
        for gname, rs in groups:
            if not rs:
                continue
            nref = [r["n_ref"] for r in rs]
            for o in ORDERS:
                k = f"{o}_{rec}_"
                ci = bootstrap_ratio([r[k + "page_errors"] for r in rs], nref, groups=[r["work"] for r in rs], B=args.B)
                line = sum(r[k + "line_errors"] for r in rs) / sum(nref)
                taus = [r[k + "tau"] for r in rs if r[k + "tau"] not in ("", None) and not np.isnan(float(r[k + "tau"]))]
                rec_ = sum(r[k + "char_tp"] for r in rs) / sum(nref)
                L.append(f"| {gname} | {len(rs)} | {ci.n_units} | {o} | {ci.point:.4f} [{ci.lo:.4f}, {ci.hi:.4f}] "
                         f"| {line:.4f} | {ci.point - line:+.4f} | {np.mean([float(t) for t in taus]):.4f} | {rec_:.4f} |")
        L += ["", f"### 짝 차이 (page CER, 인식 = {rec}; 양수 = 뒤 조건이 오류가 적음)", "",
              "| 부분집합 | S0 − A (RQ1) | A − AG (라인 탐지 오류 몫) | S0F − S0 (노이즈 필터 몫) |", "|---|---|---|---|"]
        for gname, rs in groups:
            if not rs:
                continue
            nref, g = [r["n_ref"] for r in rs], [r["work"] for r in rs]
            cells = []
            for a, b in (("S0", "A"), ("A", "AG"), ("S0F", "S0")):
                ci, p = paired_diff([r[f"{a}_{rec}_page_errors"] for r in rs], [r[f"{b}_{rec}_page_errors"] for r in rs],
                                    nref, groups=g, B=args.B)
                cells.append(f"{ci.point:+.4f} [{ci.lo:+.4f}, {ci.hi:+.4f}] P(≤0)≈{p:.3f}")
            L.append(f"| {gname} | " + " | ".join(cells) + " |")
        L.append("")
    tot = lambda k: sum(r[k] for r in rows)  # noqa: E731
    L += ["## 라인 탐지 (안 A)", "",
          f"- 정답 라인 재현율(IoU 0.5) {tot('lineDet_tp') / max(1, tot('n_gt_lines')):.4f}, "
          f"예측 라인 {tot('n_pred_lines'):,} / 정답 라인 {tot('n_gt_lines'):,}",
          f"- 라인에 배정되지 못한 예측 글자(고아) 비율 {tot('A_orphans') / max(1, tot('n_pred')):.4f}", "",
          "해석 메모: page−line 은 라인 사이 순서 오류의 근사 몫이다. S0 와 A 의 page CER 차이가 작고 page−line 도",
          "둘 다 작으면, 이 데이터에서 읽기 순서는 E2E 오류의 주된 원인이 아니라는 뜻이다 (선행 진단과 같은 방향)."]
    return "\n".join(L)


def main() -> None:
    from src.common import safe_console
    safe_console()
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default=None)
    ap.add_argument("--split", default=str(PROJECT_ROOT / "reports" / "split" / "split.csv"))
    ap.add_argument("--subset", default="test", choices=("test", "val"))
    ap.add_argument("--data-root", default=str(PROJECT_ROOT / "data" / "yolo"))
    ap.add_argument("--char-weights", default=str(PROJECT_ROOT / "runs" / "char" / "char_640" / "weights" / "best.pt"))
    ap.add_argument("--line-weights", default=str(PROJECT_ROOT / "runs" / "line" / "line_640" / "weights" / "best.pt"))
    ap.add_argument("--cnn", default=None, help="CNN state_dict (.pt). 없으면 oracle 인식만")
    ap.add_argument("--label-meta", default=None, help="label_map.json 이 있는 폴더 (--cnn 과 함께)")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--name", default=None, help="출력 폴더 이름 (기본: e2e_<분할>)")
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.env)
    paths, dc, dl = cfg["paths"], cfg["detector"]["char"], cfg["detector"]["line"]
    for p in (args.char_weights, args.line_weights):
        if not Path(p).exists():
            sys.exit(f"[중단] 가중치 없음: {p}")
    img_dir = Path(args.data_root) / "char" / "images" / args.subset
    if not img_dir.exists():
        sys.exit(f"[중단] 이미지 폴더 없음: {img_dir}")
    out = PROJECT_ROOT / "reports" / "e2e" / (args.name or f"e2e_{args.subset}")
    cache_dir = PROJECT_ROOT / "outputs" / "e2e" / "cache" / args.subset

    with open(args.split, encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == args.subset]
    rows.sort(key=lambda r: r["json_file"])
    if args.limit:
        rows = rows[:args.limit]

    print("라벨 파일 색인 중...")
    jidx = {}
    for root, _, files in os.walk(paths["raw_labels"]):
        for fn in files:
            if fn.lower().endswith(".json"):
                jidx[fn] = os.path.join(root, fn)
    n_found = sum(r["json_file"] in jidx for r in rows)
    print(f"  환경 {cfg['env']} / raw_labels = {paths['raw_labels']} / 라벨 {len(jidx):,}개 중 대상 {n_found}/{len(rows)}쪽 찾음")
    if n_found == 0:
        sys.exit("[중단] 대상 쪽의 라벨 JSON 을 하나도 찾지 못했습니다. configs/paths_local.yaml 의 경로를 확인하세요.")

    from src.common import resolve_device
    from src.detect import YOLODetector
    device = resolve_device(cfg["project"].get("device", "auto"))
    cdet = YOLODetector(args.char_weights, device=device, imgsz=dc["imgsz"], conf=dc["conf"], iou=dc["iou"],
                        max_det=dc["max_det"])
    ldet = YOLODetector(args.line_weights, device=device, imgsz=dl["imgsz"], conf=dl["conf"], iou=dl["iou"],
                        max_det=dl["max_det"])
    recogs = ["oracle"]
    model = labels = None
    if args.cnn:
        from src.recognize import LabelMap, load_cnn
        if not args.label_meta:
            sys.exit("[중단] --cnn 에는 --label-meta 가 필요합니다")
        labels = LabelMap.load(args.label_meta)
        model = load_cnn(args.cnn, len(labels), device=device)
        recogs.append("cnn")
    print(f"평가 {len(rows)}쪽 / 장치 {device} / 인식 {recogs}")

    out_rows, missing, t0 = [], [], time.time()
    for k, r in enumerate(rows, 1):
        name = Path(r["json_file"]).stem
        jp = jidx.get(r["json_file"])
        if jp is None:
            missing.append(name)
            continue
        rec = parse_page(jp)
        if not rec.chars:
            continue
        img = imread(find_image(img_dir, name))
        ih, iw = img.shape[:2]
        sx, sy = rec.width / iw, rec.height / ih            # 이미지 → 라벨 좌표 (link 모드면 1.0)
        cache = cache_dir / f"{name}.npz"
        if args.no_cache and cache.exists():
            cache.unlink()
        det = detect_cached(cache, img, cdet, ldet)
        scale = np.array([sx, sy, sx, sy])
        cb = det["char"] * scale
        lb = det["line"] * scale

        gt = reading_order(rec.chars)
        gt_boxes = np.array([c.xyxy for c in gt], float)
        pairs = dict(greedy_match(iou_matrix(cb, gt_boxes), args.iou)) if len(cb) else {}
        texts = {"oracle": [gt[pairs[i]].text if i in pairs else UNK for i in range(len(cb))]}
        if model is not None:
            import cv2
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
            texts["cnn"] = recognize_cnn(model, labels, gray, det["char"], device)

        keepF = noise_filter_prev(cb, rec.width, rec.height, frame="letterbox", imgsz=dc["imgsz"])
        idxF = np.nonzero(keepF)[0]
        gl = np.array([(l.x1, l.y1, l.x2, l.y2) for l in line_boxes(rec)], float).reshape(-1, 4)
        loA = order_by_lines(cb, lb)
        loG = order_by_lines(cb, gl)
        orders = {"S0": sort_columns_prev(cb)[0],
                  "S0F": [int(idxF[i]) for i in sort_columns_prev(cb[idxF])[0]],
                  "A": loA.order, "AG": loG.order}

        row = {"name": name, "stem": r["stem"], "work": r["work"], "format": r["format"],
               "res_group": r["res_group"], "in_main": r["in_main"], "char_w_640": r["char_w_640"],
               "n_ref": len(gt), "n_pred": len(cb), "n_pred_lines": len(lb), "n_gt_lines": len(gl),
               "A_orphans": loA.n_orphan, "AG_orphans": loG.n_orphan, "S0F_dropped": int((~keepF).sum())}
        lp = greedy_match(iou_matrix(lb, gl), 0.5) if len(lb) and len(gl) else []
        row["lineDet_tp"] = len(lp)
        for o, order in orders.items():
            for rc in recogs:
                preds = [PredChar(*cb[i], texts[rc][i]) for i in order]
                m = evaluate_page(rec, preds, iou_thr=args.iou, use_ignore=False)
                for key in KEYS:
                    v = m[key]
                    row[f"{o}_{rc}_{key}"] = "" if v is None else v
        out_rows.append(row)
        if k % 200 == 0 or k == len(rows):
            done = [x for x in out_rows]
            n = sum(x["n_ref"] for x in done)
            msg = " ".join(f"{o} {sum(x[f'{o}_oracle_page_errors'] for x in done) / n:.4f}" for o in ORDERS)
            print(f"  {k}/{len(rows)}쪽 ({time.time() - t0:.0f}s) oracle page CER: {msg}", flush=True)

    if not out_rows:
        sys.exit("[중단] 평가한 쪽이 없습니다 (raw_labels 경로·분할 확인)")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "per_page.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    meta = {"argv": sys.argv, "subset": args.subset, "n_pages": len(out_rows), "missing_labels": missing[:50],
            "n_missing": len(missing), "char_weights": args.char_weights, "char_sha1": sha1(args.char_weights),
            "line_weights": args.line_weights, "line_sha1": sha1(args.line_weights),
            "detector_cfg": {"char": dc, "line": dl}, "iou": args.iou, "recogs": recogs,
            "split_sha1": sha1(args.split), "git": git_info(), "elapsed_s": round(time.time() - t0)}
    if model is not None:
        meta.update(cnn=args.cnn, cnn_sha1=sha1(args.cnn), label_meta=args.label_meta)
    (out / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    text = summarize(out_rows, recogs, args, meta)
    (out / "summary.md").write_text(text, encoding="utf-8")
    print("\n" + text + f"\n\n저장: {out}" + (f"\n라벨 없는 쪽 {len(missing)}" if missing else ""))


if __name__ == "__main__":
    main()
