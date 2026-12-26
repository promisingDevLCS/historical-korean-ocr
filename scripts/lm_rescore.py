"""기여 보강 실험 A — 글자 3-gram 언어 모델로 CNN 상위 K 후보를 재채점하고, 읽기 순서(S0 / A / O)별 이득을 비교한다.

질문: 문맥 보정의 이득이 읽기 순서의 정확도에 따라 달라지는가? (RQ1 의 확장: 순서는 CER 정렬뿐 아니라 문맥 보정의 전제)
  S0 = 선행 열 클러스터링, A = 라인 기반(안 A), O = 정답 순서(예측 글자를 매칭된 정답 순번으로 정렬, 미매칭 예측은 가장 가까운
  정답 글자 바로 뒤) — O 는 '순서 오류가 없을 때' 의 상한 조건.
절차 (데이터 누수 방지)
  1) fit : train 분할 쪽의 정답 토큰(읽기 순서)만으로 KN 3-gram 학습. 어휘는 cnn_v1 의 label_map (밖의 글자는 <UNK>).
           val 정답 토큰 퍼플렉서티를 기록.
  2) run --subset val : λ 후보마다 val 표본(인식기 조기 종료 쪽 제외 후 25%, seed 42 — rq3_gate 와 같은 쪽)에서 재채점,
           주 부분집합(in_main=1)·S0 순서의 page CER 이 가장 낮은 λ* 를 reports/lm/<name>/selected.json 에 기록.
  3) run --subset test : val 에서 고른 λ* 만으로 1회 (명령줄로 λ 를 줄 수 없음). λ=0 (보정 없음) 과 짝 비교.
  λ = 0 의 S0·A 결과는 eval_e2e(e2e_test_cnn_v1) 와 같아야 한다 (요약에 재현 확인 출력).
출력: outputs/lm/kn3.pkl (모델), outputs/lm/cache/<분할>/<이름>.npz (CNN 상위 K, 재실행 시 재사용),
      reports/lm/fit_summary.md, reports/lm/<이름>/{per_page.csv, summary.md, run_meta.json, selected.json}

실행 (학습 서버)
  python scripts/lm_rescore.py fit
  python scripts/lm_rescore.py run --subset val --limit 20         # 동작 확인
  python scripts/lm_rescore.py run --subset val                    # λ 선택
  python scripts/lm_rescore.py run --subset test                   # 최종 1회
비용(추정, 검증 필요): CNN 추론은 eval_e2e 와 같은 수준, 재채점은 글자당 B·K 회 확률 계산(메모) — test 3개 순서 × 2 조건에서 수 분.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.common import PROJECT_ROOT, load_config  # noqa: E402
from src.data import parse_page, reading_order  # noqa: E402
from src.evaluate import UNK, PredChar, bootstrap_ratio, evaluate_page, greedy_match, iou_matrix, paired_diff  # noqa: E402
from src.order import order_by_lines, sort_columns_prev  # noqa: E402

ORDERS = ("S0", "A", "O")
KEYS = ("page_errors", "page_sub", "page_del", "page_ins")
DEFAULT_LAMS = (0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5)


def order_oracle(cb: np.ndarray, gtb: np.ndarray, iou: float = 0.5) -> list:
    """정답 순서 O: 매칭된 예측은 정답 순번, 미매칭 예측은 중심이 가장 가까운 정답 글자 순번 + 0.5 (같으면 y 순)."""
    if len(cb) == 0:
        return []
    if len(gtb) == 0:
        return sort_columns_prev(cb)[0]
    pairs = dict(greedy_match(iou_matrix(cb, gtb), iou))
    pc = np.stack([(cb[:, 0] + cb[:, 2]) / 2, (cb[:, 1] + cb[:, 3]) / 2], 1)
    gc = np.stack([(gtb[:, 0] + gtb[:, 2]) / 2, (gtb[:, 1] + gtb[:, 3]) / 2], 1)
    key = []
    for i in range(len(cb)):
        if i in pairs:
            key.append((float(pairs[i]), pc[i, 1]))
        else:
            j = int(np.argmin(((gc - pc[i]) ** 2).sum(1)))
            key.append((j + 0.5, pc[i, 1]))
    return sorted(range(len(cb)), key=lambda i: key[i])


def label_index(raw_labels: str) -> dict:
    jidx = {}
    for root, _, files in os.walk(raw_labels):
        for fn in files:
            if fn.lower().endswith(".json"):
                jidx[fn] = os.path.join(root, fn)
    return jidx


def cmd_fit(args, cfg):
    from eval_e2e import git_info, sha1
    from src.recognize import KNTrigramLM, LabelMap
    labels = LabelMap.load(args.label_meta)
    jidx = label_index(args.raw_labels or cfg["paths"]["raw_labels"])
    with open(args.split, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    def seqs(split):
        for r in rows:
            if r["split"] == split and r["json_file"] in jidx:
                rec = parse_page(jidx[r["json_file"]])
                yield [c.text if c.text in labels.char2id else UNK for c in reading_order(rec.chars)]

    if not any(r["json_file"] in jidx for r in rows if r["split"] == "train"):
        sys.exit('[중단] train 라벨 JSON 을 찾지 못했습니다. configs/paths_local.yaml 의 경로를 확인하세요')
    t0 = time.time()
    lm = KNTrigramLM().fit(seqs("train"))
    ppl_val, n_val = lm.perplexity(seqs("val"))
    lm.save(args.lm)
    info = {"argv": sys.argv, "n_trigrams": len(lm.c3), "vocab": len(lm.vocab), "train_tokens": sum(lm.c3.values()),
            "val_perplexity": ppl_val, "val_tokens": n_val, "D": lm.D, "eps": lm.eps, "label_meta": args.label_meta,
            "label_map_sha1": sha1(Path(args.label_meta) / "label_map.json"), "lm_sha1": sha1(args.lm),
            "split_sha1": sha1(args.split), "git": git_info(), "elapsed_s": round(time.time() - t0)}
    rep = Path(args.reports)
    rep.mkdir(parents=True, exist_ok=True)
    (rep / "fit_meta.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    text = (f"# 글자 3-gram 언어 모델 (KN, D={lm.D})\n\n- train 정답 토큰 {info['train_tokens']:,}, 서로 다른 3-gram {info['n_trigrams']:,}, "
            f"어휘 {info['vocab']:,}\n- val 정답 토큰 {n_val:,} 퍼플렉서티 **{ppl_val:.2f}** (어휘 {len(labels):,} 기준 균등 분포라면 {len(labels)})\n")
    (rep / "fit_summary.md").write_text(text, encoding="utf-8")
    print(text + f"\n저장: {args.lm}")


def cnn_topk(model, labels, gray, boxes_img, device, K):
    """eval_e2e.recognize_cnn 과 같은 크롭 규칙, 상위 K (id, log p)."""
    from src.recognize import int_box, predict
    H, W = gray.shape[:2]
    crops, idx = [], []
    for i, b in enumerate(boxes_img):
        ib = int_box(b, W, H)
        if ib:
            x1, y1, x2, y2 = ib
            crops.append(gray[y1:y2, x1:x2])
            idx.append(i)
    ids = np.zeros((len(boxes_img), K), np.int32)            # 0 = <UNK>
    lp = np.full((len(boxes_img), K), -1e9, np.float32)
    lp[:, 0] = 0.0                                           # 빈 크롭: <UNK> 하나 (확률 1)
    if crops:
        _, probs = predict(model, crops, device=device)
        top = np.argsort(-probs, axis=1)[:, :K]
        for j, i in enumerate(idx):
            ids[i] = top[j]
            lp[i] = np.log(np.maximum(probs[j, top[j]], 1e-12))
    return ids, lp


def summarize(rows, lams, args, meta):
    L = [f"# 언어 모델 재채점 ({args.subset})", "",
         f"- 쪽 {len(rows)} / 작품 {len({r['work'] for r in rows})}, 인식기 `{meta['cnn']}` (sha1 {meta['cnn_sha1'][:10]}), "
         f"상위 K={args.K}, 빔 {args.beam}, λ {list(lams)}",
         f"- 언어 모델 `{meta['lm']}` (sha1 {meta['lm_sha1'][:10]}), 매칭 IoU {args.iou}, 무시 영역 끔, CI = 작품 군집 부트스트랩 B={args.B}", ""]
    groups = [("주: in_main=1", [r for r in rows if str(r["in_main"]) == "1"]), ("전체", rows)]
    groups += [(f"유형 {f}", [r for r in rows if r["format"] == f and str(r["in_main"]) == "1"])
               for f in sorted({r["format"] for r in rows})]
    main = groups[0][1] or rows
    n = sum(r["n_ref"] for r in main)
    L += ["## page CER (주 부분집합)", "", "| λ | " + " | ".join(ORDERS) + " |", "|---:|" + "---:|" * len(ORDERS)]
    for lam in lams:
        L.append(f"| {lam:g} | " + " | ".join(f"{sum(r[f'{o}_{lam:g}_page_errors'] for r in main) / n:.4f}" for o in ORDERS) + " |")
    best = min(lams, key=lambda l: sum(r[f"S0_{l:g}_page_errors"] for r in main))
    lam1 = max(lams) if args.subset == "test" else best          # test: λ*(val 에서 고른 값), λ*=0 이면 이득 0
    if args.subset == "val":
        L += ["", f"**선택 λ\\* = {best:g}** (주 부분집합·S0 순서 page CER 최소) → test 에서 이 값만 사용"]
    L += ["", f"## 보정 이득 (λ=0 − λ={lam1:g}, 양수 = 언어 모델이 오류를 줄임) [작품 CI]", "",
          "| 부분집합 | 쪽 | " + " | ".join(f"{o} 이득" for o in ORDERS) + " | O−S0 이득 차 | S0−A 이득 차 |",
          "|---|---:|" + "---|" * (len(ORDERS) + 2)]
    for gname, rs in groups:
        if not rs:
            continue
        nr, g = [r["n_ref"] for r in rs], [r["work"] for r in rs]
        cells = []
        gain = {}
        for o in ORDERS:
            a = [r[f"{o}_0_page_errors"] for r in rs]
            b = [r[f"{o}_{lam1:g}_page_errors"] for r in rs]
            ci, _ = paired_diff(a, b, nr, groups=g, B=args.B)
            gain[o] = [x - y for x, y in zip(a, b)]
            cells.append(f"{ci.point:+.4f} [{ci.lo:+.4f}, {ci.hi:+.4f}]")
        for x, y in (("O", "S0"), ("S0", "A")):
            ci, _ = paired_diff(gain[x], gain[y], nr, groups=g, B=args.B)
            cells.append(f"{ci.point:+.4f} [{ci.lo:+.4f}, {ci.hi:+.4f}]")
        L.append(f"| {gname} | {len(rs)} | " + " | ".join(cells) + " |")
    ci0 = {o: bootstrap_ratio([r[f"{o}_0_page_errors"] for r in main], [r["n_ref"] for r in main],
                              groups=[r["work"] for r in main], B=args.B) for o in ("S0", "A")}
    L += ["", f"- 재현 확인 (λ=0, 주 부분집합): S0 {ci0['S0'].point:.4f} / A {ci0['A'].point:.4f} — "
          "test 라면 eval_e2e e2e_test_cnn_v1 의 S0 0.1715 / A 0.1771 과 같아야 함",
          "- 이득 차 O−S0 > 0 이면 '정답 순서에서 문맥 보정이 더 큰 이득' (순서 오류가 문맥 보정을 깎음)."]
    return "\n".join(L), best


def cmd_run(args, cfg):
    import cv2
    from eval_e2e import detect_cached, find_image, git_info, sha1
    from src.common import imread, resolve_device
    from src.recognize import KNTrigramLM, LabelMap, load_cnn

    out = Path(args.reports) / (args.name or f"lm_{args.subset}")
    if args.subset == "test":
        sel = Path(args.reports) / "lm_val" / "selected.json"
        if not sel.exists():
            sys.exit(f"[중단] {sel} 없음 — 먼저 run --subset val 로 λ 를 고르세요 (test 에서 λ 를 고르지 않음)")
        lam_star = float(json.loads(sel.read_text(encoding="utf-8"))["lambda"])
        lams = (0.0, lam_star) if lam_star > 0 else (0.0,)
    else:
        lams = tuple(float(x) for x in args.lams.split(",")) if args.lams else DEFAULT_LAMS
        if 0.0 not in lams:
            lams = (0.0,) + lams
    device = args.device or resolve_device(cfg["project"].get("device", "auto"))
    labels = LabelMap.load(args.label_meta)
    model = load_cnn(args.cnn, len(labels), device=device)
    lm = KNTrigramLM.load(args.lm)
    seed = cfg["project"]["seed"]

    with open(args.split, encoding="utf-8-sig") as f:
        rows = sorted([r for r in csv.DictReader(f) if r["split"] == args.subset], key=lambda r: r["json_file"])
    if args.subset == "val":
        excl = set()
        if Path(args.exclude_pages).exists():
            with open(args.exclude_pages, encoding="utf-8-sig") as f:
                excl = {r["json_file"] for r in csv.DictReader(f)}
        else:
            print(f"  [경고] 조기 종료 쪽 목록 없음: {args.exclude_pages}")
        rows = [r for r in rows if r["json_file"] not in excl]
        rng = np.random.default_rng(seed)
        m = int(round(args.frac * len(rows)))
        if m < len(rows):
            rows = [rows[i] for i in np.sort(rng.choice(len(rows), m, replace=False))]
    if args.limit:
        rows = rows[:args.limit]
    jidx = label_index(args.raw_labels or cfg["paths"]["raw_labels"])
    if sum(r["json_file"] in jidx for r in rows) == 0:
        sys.exit('[중단] 라벨 JSON 을 찾지 못했습니다. configs/paths_local.yaml 의 경로를 확인하세요')
    print(f"{args.subset} {len(rows)}쪽 / λ {list(lams)} / 장치 {device}")

    img_dir = Path(args.data_root) / "char" / "images" / args.subset
    dcache = Path(args.det_cache or PROJECT_ROOT / "outputs" / "e2e" / "cache" / args.subset)
    kcache = Path(args.topk_cache or PROJECT_ROOT / "outputs" / "lm" / "cache" / args.subset)
    kcache.mkdir(parents=True, exist_ok=True)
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
            cdet = YOLODetector(args.char_weights, device=device, imgsz=dc["imgsz"], conf=dc["conf"], iou=dc["iou"],
                                max_det=dc["max_det"])
            ldet = YOLODetector(args.line_weights, device=device, imgsz=dl["imgsz"], conf=dl["conf"], iou=dl["iou"],
                                max_det=dl["max_det"])
        img = None
        if not dp.exists():
            img = imread(ip)
        det = detect_cached(dp, img, cdet, ldet)
        kp = kcache / f"{name}.npz"
        if kp.exists():
            z = np.load(kp)
            ids, lp = z["ids"], z["lp"]
        else:
            img = img if img is not None else imread(ip)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
            ids, lp = cnn_topk(model, labels, gray, det["char"], device, args.K)
            np.savez_compressed(kp, ids=ids, lp=lp)
        ih, iw = (int(v) for v in det["img_hw"])
        cb = np.asarray(det["char"], float).reshape(-1, 4) * np.array([rec.width / iw, rec.height / ih] * 2)
        lb = np.asarray(det["line"], float).reshape(-1, 4) * np.array([rec.width / iw, rec.height / ih] * 2)
        gtb = np.array([c.xyxy for c in reading_order(rec.chars)], float).reshape(-1, 4)
        orders = {"S0": sort_columns_prev(cb)[0] if len(cb) else [], "A": order_by_lines(cb, lb).order,
                  "O": order_oracle(cb, gtb, args.iou)}
        cand = [[(labels.decode(int(ids[i, j])), float(lp[i, j])) for j in range(ids.shape[1]) if lp[i, j] > -1e8]
                for i in range(len(cb))]
        row = {"name": name, "stem": r["stem"], "work": r["work"], "format": r["format"], "res_group": r["res_group"],
               "in_main": r["in_main"], "n_ref": len(rec.chars), "n_pred": len(cb)}
        for o, order in orders.items():
            for lam in lams:
                toks = beam(cand, order, lm, lam, args.beam)
                m = evaluate_page(rec, [PredChar(*cb[i], t) for i, t in zip(order, toks)], iou_thr=args.iou,
                                  use_ignore=False)
                for key in KEYS:
                    row[f"{o}_{lam:g}_{key}"] = m[key]
        out_rows.append(row)
        if k % 200 == 0 or k == len(rows):
            nn = sum(x["n_ref"] for x in out_rows)
            msg = " ".join(f"{o}@{lam:g} {sum(x[f'{o}_{lam:g}_page_errors'] for x in out_rows) / nn:.4f}"
                           for o in ORDERS for lam in sorted({lams[0], lams[-1]}))
            print(f"  {k}/{len(rows)}쪽 ({time.time() - t0:.0f}s) {msg}", flush=True)
    if not out_rows:
        sys.exit("[중단] 평가한 쪽이 없습니다")

    out.mkdir(parents=True, exist_ok=True)
    with open(out / "per_page.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    meta = {"argv": sys.argv, "subset": args.subset, "n_pages": len(out_rows), "lams": list(lams), "K": args.K,
            "beam": args.beam, "cnn": args.cnn, "cnn_sha1": sha1(args.cnn), "lm": args.lm, "lm_sha1": sha1(args.lm),
            "split_sha1": sha1(args.split), "git": git_info(), "elapsed_s": round(time.time() - t0)}
    (out / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    text, best = summarize(out_rows, lams, args, meta)
    if args.subset == "val" and not args.limit:
        (out / "selected.json").write_text(json.dumps({"lambda": best, "criterion": "val in_main=1, S0 order, page CER",
                                                       "lams": list(lams)}, indent=2), encoding="utf-8")
    elif args.subset == "val":
        print("  (--limit 실행이라 selected.json 은 쓰지 않음)")
    (out / "summary.md").write_text(text + "\n", encoding="utf-8")
    print("\n" + text + f"\n\n저장: {out}")


def beam(cand, order, lm, lam, width):
    from src.recognize import beam_rescore
    return beam_rescore([cand[i] for i in order], lm, lam, width)


def main() -> None:
    from src.common import safe_console
    safe_console()
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("fit", "run"))
    ap.add_argument("--env", default=None)
    ap.add_argument("--split", default=str(PROJECT_ROOT / "reports" / "split" / "split.csv"))
    ap.add_argument("--raw-labels", default=None)
    ap.add_argument("--data-root", default=str(PROJECT_ROOT / "data" / "yolo"))
    ap.add_argument("--label-meta", default=str(PROJECT_ROOT / "outputs" / "recognizer" / "cnn_v1" / "meta"))
    ap.add_argument("--cnn", default=str(PROJECT_ROOT / "outputs" / "recognizer" / "cnn_v1" / "best_model.pt"))
    ap.add_argument("--lm", default=str(PROJECT_ROOT / "outputs" / "lm" / "kn3.pkl"))
    ap.add_argument("--reports", default=str(PROJECT_ROOT / "reports" / "lm"))
    ap.add_argument("--subset", default="val", choices=("val", "test"))
    ap.add_argument("--lams", default=None, help="val 에서만: 쉼표로 λ 후보 (기본 0,0.1,0.2,0.3,0.5,0.7,1,1.5)")
    ap.add_argument("--K", type=int, default=5)
    ap.add_argument("--beam", type=int, default=8)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--frac", type=float, default=0.25)
    ap.add_argument("--exclude-pages", default=str(PROJECT_ROOT / "data" / "crops" / "val" / "pages.csv"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--name", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--det-cache", default=None)
    ap.add_argument("--topk-cache", default=None)
    ap.add_argument("--char-weights", default=str(PROJECT_ROOT / "runs" / "char" / "char_640" / "weights" / "best.pt"))
    ap.add_argument("--line-weights", default=str(PROJECT_ROOT / "runs" / "line" / "line_640" / "weights" / "best.pt"))
    args = ap.parse_args()
    if args.subset == "test" and args.lams:
        sys.exit("[중단] test 에서는 --lams 를 줄 수 없습니다 (val 에서 고른 λ 만 사용)")
    cfg = load_config(args.env)
    (cmd_fit if args.cmd == "fit" else cmd_run)(args, cfg)


if __name__ == "__main__":
    main()
