"""학습·추론 불일치 진단 — 1단계 파이프라인의 CER 을 요인별로 분해한다 (실험 1·2).

같은 탐지기·분류기를 두고 평가 방식과 추론 입력만 한 가지씩 바꿔 쪽별 오류 수를 잰다.

  D1C1m300_orig : 원래 추론(최대 탐지 300) + 원래 평가(정답 열 순서가 뒤집힌 채점)
  perf_orig     : 완벽한 인식기 + 원래 평가 → 채점 오류만으로 생기는 CER
  D1C1m300      : 정답 순서만 고친 평가
  D1C1          : 최대 탐지 300 → 1,000
  D1C3          : 글자 크롭을 원본 해상도에서 수행
  D1C2          : 추론에만 있던 이진화 제거
  D2C2          : 탐지 입력도 원본 영상으로 변경

실행에는 1단계 모델 가중치와 AI Hub 원본 데이터가 필요하다 (--prev 로 폴더 지정).
  python scripts/diagnose_train_infer_gap.py check     --prev <1단계 폴더>
  python scripts/diagnose_train_infer_gap.py run       --prev <1단계 폴더>
  python scripts/diagnose_train_infer_gap.py summarize
쪽별 결과를 추린 파일이 results/pages_train_infer_gap.csv 이고, 표는 reproduce_results.py 로 다시 계산한다.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluate import bootstrap_ratio, edit_counts, greedy_match, iou_matrix, kendall_tau, paired_diff  # noqa: E402

CONF, IOU_NMS, MATCH_THR = 0.3, 0.45, 0.3   # 1단계 진단 코드 와 같음 (예비 실험 yolo.yaml nms, 매칭 IoU 0.3)
UNK = "<UNK>"
DEFAULT_PREV = "../stage1"
OUT_DEFAULT = ROOT / "reports" / "diag" / "prev_b"
torch = None   # load_models() 에서 채운다 (check·summarize·테스트는 torch 없이 돈다)


# ── 1단계 추론 코드 재현 ──────────────
def preprocess_prev(bgr):
    from skimage.filters import threshold_sauvola
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    th = threshold_sauvola(gray, window_size=25, k=0.2)
    binary = (gray > th).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    binary = cv2.morphologyEx(cv2.morphologyEx(binary, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
    M, angle = None, None
    coords = np.column_stack(np.where(binary < 128))
    if len(coords) >= 100:
        angle = cv2.minAreaRect(coords)[-1]
        angle = -(90 + angle) if angle < -45 else -angle
        if abs(angle) <= 10:
            h, w = binary.shape
            M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
            binary = cv2.warpAffine(binary, M, (w, h), flags=cv2.INTER_CUBIC,
                                    borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    h, w = binary.shape
    s = min(640 / w, 640 / h)
    nw, nh = int(w * s), int(h * s)
    top, left = (640 - nh) // 2, (640 - nw) // 2
    small = cv2.resize(binary, (nw, nh), interpolation=cv2.INTER_LINEAR)
    small = cv2.copyMakeBorder(small, top, 640 - nh - top, left, 640 - nw - left,
                               cv2.BORDER_CONSTANT, value=255)
    return binary, cv2.cvtColor(small, cv2.COLOR_GRAY2RGB), dict(s=s, top=top, left=left, M=M, angle=angle)


def boxes640_to_orig(b, p):
    """640 좌표 → deskew 된 원해상도 좌표 → (deskew 역변환) 원본 좌표. 회전 시 네 꼭짓점의 외접 사각형."""
    d = np.stack([(b[:, 0] - p["left"]) / p["s"], (b[:, 1] - p["top"]) / p["s"],
                  (b[:, 2] - p["left"]) / p["s"], (b[:, 3] - p["top"]) / p["s"]], 1)
    if p["M"] is None or len(b) == 0:
        return d, d
    Minv = cv2.invertAffineTransform(p["M"])
    cs = np.stack([d[:, [0, 1]], d[:, [2, 1]], d[:, [0, 3]], d[:, [2, 3]]], 1)   # n×4×2
    o = cs @ Minv[:, :2].T + Minv[:, 2]
    return d, np.concatenate([o.min(1), o.max(1)], 1)


def filter_noise(dets, w):
    if not dets:
        return dets
    avg = sum((d["b"][2] - d["b"][0]) * (d["b"][3] - d["b"][1]) for d in dets) / len(dets)
    return [d for d in dets if (d["b"][2] - d["b"][0]) * (d["b"][3] - d["b"][1]) >= avg * 0.2
            and not d["b"][0] > w * 0.95]


def sort_prev(dets, img_w):
    """pipeline._sort_by_reading_order 그대로 (노이즈 필터 포함). dets: [{'b':[x1,y1,x2,y2], ...}]"""
    dets = filter_noise(dets, img_w)
    if not dets:
        return dets
    for d in dets:
        d["cx"] = (d["b"][0] + d["b"][2]) / 2
        d["cy"] = (d["b"][1] + d["b"][3]) / 2
        d["bw"] = d["b"][2] - d["b"][0]
    thr = sum(d["bw"] for d in dets) / len(dets) * 0.5
    cols = []
    for d in sorted(dets, key=lambda d: -d["cx"]):
        for col in cols:
            if abs(d["cx"] - sum(e["cx"] for e in col) / len(col)) < thr:
                col.append(d)
                break
        else:
            cols.append([d])
    for col in cols:
        col.sort(key=lambda d: d["cy"])
    cols.sort(key=lambda col: -sum(d["cx"] for d in col) / len(col))
    return [d for col in cols for d in col]


def crops_to_tensor(gray, boxes):
    """선행 _classify_crop: int 절사 → 경계 클립 → A.Resize(64,64)(INTER_LINEAR) → (x/255-0.5)/0.5"""
    H, W = gray.shape[:2]
    out, keep = [], []
    for i, b in enumerate(boxes):
        x1, y1, x2, y2 = [int(v) for v in b]
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
        c = gray[y1:y2, x1:x2]
        if c.size == 0:
            continue
        out.append(cv2.resize(c, (64, 64), interpolation=cv2.INTER_LINEAR))
        keep.append(i)
    if not out:
        return torch.zeros((0, 1, 64, 64)), keep
    x = torch.from_numpy(np.stack(out)).float().div(255).sub(0.5).div(0.5).unsqueeze(1)
    return x, keep


def bag_match(ref, hyp):
    return sum((Counter(ref) & Counter(t for t in hyp if t != UNK)).values())


def stratum(ncol):
    return "a_<=12" if ncol <= 12 else "b_13-30" if ncol <= 30 else "c_31-60" if ncol <= 60 else "d_>60"


def build_cnn(n):
    import torch.nn as nn

    class CNN(nn.Module):   # cnn_classifier.CNNClassifier 와 같은 구조 (dropout 은 eval 에서 무관)
        def __init__(self, n):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(True), nn.MaxPool2d(2, 2),
                nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True), nn.MaxPool2d(2, 2),
                nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(True), nn.AdaptiveAvgPool2d((4, 4)))
            self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(2048, 512), nn.ReLU(True),
                                            nn.Dropout(0.3), nn.Linear(512, n))

        def forward(self, x):
            return self.classifier(self.features(x))

    return CNN(n)


# ── 평가 ────────────────────────────────────────────────────────────────────────────
def legacy_counts(ref_tokens, hyp_tokens):
    """예비 실험 evaluate.compute_cer: 코드포인트 문자열, 예측 <UNK> 삭제 후 편집 거리 → (오류 수, 정답 코드포인트 수).

    1단계 진단 코드.legacy_cer_counts 와 같은 정의. editdistance 가 없으면 같은 단위 비용 편집 거리를
    src.evaluate.edit_counts 로 계산한다 (코드포인트 하나를 토큰 하나로 넘긴다).
    """
    r = "".join(ref_tokens)
    h = "".join(t for t in hyp_tokens if t != UNK)
    try:
        import editdistance
        return int(editdistance.eval(h, r)), len(r)
    except ImportError:
        return edit_counts(list(r), list(h)).errors, len(r)


def work_of(volume: str) -> str:
    """작품 = 권 이름 끝의 숫자만 뗀 문자열 (src/data/aihub_parser.py PageRecord.work_name 과 같은 규칙)."""
    return re.sub(r"\d+$", "", volume or "").strip()


def gt_of(rec):
    anns = [a for a in rec["Text_Coord"] if a.get("annotate")]
    ok = sorted(anns, key=lambda a: (a["Bbox"][4], a["Bbox"][5]))          # 본 연구: (col, row), col 0 = 오른쪽 끝
    rev = sorted(anns, key=lambda a: (-a["Bbox"][4], a["Bbox"][5]))        # 예비 실험 평가 코드: (−col, row)
    tok = [a["annotate"] for a in ok]
    box = np.array([[a["Bbox"][0], a["Bbox"][1], a["Bbox"][0] + a["Bbox"][2], a["Bbox"][1] + a["Bbox"][3]]
                    for a in ok], float).reshape(-1, 4)
    return tok, [a["annotate"] for a in rev], box, len({a["Bbox"][4] for a in ok})


def process_page(stem, rec, bgr, detect, classify, max_det=1000, orig_max_det=300, meta=None):
    """한 쪽의 모든 조건. detect(img, max_det) → (xyxy n×4, conf n), classify(img, boxes) → [글자 | None].

    본문은 1단계 진단 코드.main 의 쪽 처리와 같고, 원래 평가 방식·최대 탐지 300 조건을 더했다.
    """
    gt_tok, gt_rev, gt_box, ncol = gt_of(rec)
    if not gt_tok:
        return None
    H, W = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    bin_full, rgb640, p = preprocess_prev(bgr)
    bin640 = cv2.cvtColor(rgb640, cv2.COLOR_RGB2GRAY)
    gt_w640 = float(np.median(gt_box[:, 2] - gt_box[:, 0])) * min(640 / W, 640 / H)
    volume = rec.get("Publication_name") or ""

    b640, c640 = detect(rgb640, max_det)
    bdesk, bD1 = boxes640_to_orig(b640, p)
    bD2, _ = detect(bgr, max_det)

    row = dict(stem=stem, ncol=ncol, stratum=stratum(ncol), n_gt=len(gt_tok), n_gt_cp=len("".join(gt_tok)), W=W, H=H,
               fmt=rec.get("Publication_format"), volume=volume, work=work_of(volume),
               deskew_angle=p["angle"], deskew_applied=p["M"] is not None, gt_charw640=round(gt_w640, 2),
               res_group="low" if gt_w640 < 12 else "high")
    row.update(meta or {})

    # 완벽한 인식기 + 원래 평가 (정답 글자를 올바른 순서로 내도 생기는 오류)
    row["perf_orig_err"], row["perf_orig_n"] = legacy_counts(gt_rev, gt_tok)
    e = edit_counts(gt_rev, gt_tok)
    row["perf_orig_tok_err"], row["perf_orig_tok_n"] = e.errors, e.n_ref

    chars_c1 = None
    for dname, sort_boxes, sort_w, orig_boxes in (("D1", b640, 640, bD1), ("D2", bD2, W, bD2)):
        pairs = greedy_match(iou_matrix(orig_boxes, gt_box), MATCH_THR)
        p2g = dict(pairs)
        row[f"{dname}_n_pred"] = len(orig_boxes)
        row[f"{dname}_n_match"] = len(pairs)
        dets = [dict(b=list(sort_boxes[i]), i=i) for i in range(len(sort_boxes))]
        order = [d["i"] for d in sort_prev(dets, sort_w)]
        row[f"{dname}_n_after_filter"] = len(order)
        # 정렬의 몫: 인식 오류를 정답 글자로 지운 뒤 정렬만 평가 (1단계 진단 코드 실험 ②)
        seq_g = [p2g[i] for i in order if i in p2g]
        ea = edit_counts([gt_tok[g] for g in sorted(seq_g)], [gt_tok[g] for g in seq_g])
        row[f"{dname}_ex2a_err"], row[f"{dname}_ex2a_n"] = ea.errors, ea.n_ref
        row[f"{dname}_ex2a_tau"] = kendall_tau(seq_g)
        eb = edit_counts(gt_tok, [gt_tok[p2g[i]] if i in p2g else UNK for i in order])
        row[f"{dname}_ex2b_err"], row[f"{dname}_ex2b_n"] = eb.errors, eb.n_ref
        # 크롭 소스별 분류 (실험 ③)
        srcs = {"C1": (bin640, b640), "C3": (bin_full, bdesk), "C2": (gray, bD1)} if dname == "D1" \
            else {"C2": (gray, bD2)}
        for cname, (img, cb) in srcs.items():
            chars = classify(img, cb)
            if dname == "D1" and cname == "C1":
                chars_c1 = chars
            hyp = [chars[i] for i in order if chars[i] is not None]
            e = edit_counts(gt_tok, hyp)
            le, ln = legacy_counts(gt_tok, hyp)
            key = f"{dname}{cname}"
            row[f"{key}_err"], row[f"{key}_n"] = e.errors, e.n_ref
            row[f"{key}_sub"], row[f"{key}_del"], row[f"{key}_ins"] = e.sub, e.dele, e.ins
            row[f"{key}_legacy_err"], row[f"{key}_legacy_n"] = le, ln
            row[f"{key}_bag"] = bag_match(gt_tok, hyp)
            row[f"{key}_n_hyp"] = len(hyp)
            row[f"{key}_unk"] = sum(t == UNK for t in hyp)
            mc = [(chars[i], gt_tok[g]) for i, g in pairs if chars[i] is not None]
            row[f"{key}_acc_matched"] = sum(a == b for a, b in mc)
            row[f"{key}_n_matched"] = len(mc)
            if key == "D1C1":   # 원래 평가 방식, 최대 탐지 1,000
                row["D1C1_orig_err"], row["D1C1_orig_n"] = legacy_counts(gt_rev, hyp)

    # 원래 추론: 쪽당 최대 탐지 orig_max_det — 신뢰도 상위 orig_max_det 개 (NMS 뒤 자르기와 같음)
    top = np.argsort(-np.asarray(c640, float), kind="stable")[:orig_max_det]
    dets = [dict(b=list(b640[i]), i=int(i)) for i in top]
    order300 = [d["i"] for d in sort_prev(dets, 640)]
    hyp300 = [chars_c1[i] for i in order300 if chars_c1[i] is not None]
    row["D1_n_pred_m300"] = len(top)
    row["D1C1m300_orig_err"], row["D1C1m300_orig_n"] = legacy_counts(gt_rev, hyp300)
    e = edit_counts(gt_rev, hyp300)
    row["D1C1m300_orig_tok_err"], row["D1C1m300_orig_tok_n"] = e.errors, e.n_ref
    row["D1C1m300_leg_err"], row["D1C1m300_leg_n"] = legacy_counts(gt_tok, hyp300)
    e = edit_counts(gt_tok, hyp300)
    row["D1C1m300_err"], row["D1C1m300_n"] = e.errors, e.n_ref
    return row


# ── 입력 찾기 ───────────────────────────────────────────────────────────────────────
def index_files(dirs, exts):
    """stem → 경로 (하위 폴더까지). 앞의 폴더가 우선."""
    out = {}
    for d in dirs:
        d = Path(d)
        if not d.is_dir():
            continue
        for root, _, files in os.walk(d):
            for f in files:
                stem, ext = os.path.splitext(f)
                if ext.lower() in exts and stem not in out:
                    out[stem] = Path(root) / f
    return out


def lookup(index, page):
    """쪽 목록 한 행 → 파일 경로. 예비 실험 이름(crop_stem, img_XXXXX)을 먼저, 없으면 AI Hub 원래 이름(stem)."""
    for key in (page.get("crop_stem"), page.get("stem")):
        if key and key in index:
            return index[key]
    return None


def read_pages(path):
    with open(path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    return sorted(rows, key=lambda r: r["crop_stem"])


def resolve(args):
    prev = Path(args.prev)
    return dict(
        yolo=Path(args.yolo or prev / "checkpoints/detector/yolo/yolov8n/train/weights/best.pt"),
        cnn=Path(args.cnn or prev / "checkpoints/classifier/cnn/best_model.pt"),
        label_map=Path(args.label_map or prev / "data/meta/label_map.json"),
        images=[Path(p) for p in (args.images or [prev / "data/processed/test/images", prev / "data/raw/images"])],
        labels=Path(args.labels or prev / "data/raw/labels"),
    )


def sha1(path, n=None):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n] if n else h.hexdigest()


def git_head():
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=10)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, timeout=10)
        return out.stdout.strip(), bool(dirty.stdout.strip())
    except Exception:
        return None, None


# ── 명령 ────────────────────────────────────────────────────────────────────────────
def cmd_check(args):
    P = resolve(args)
    env = os.environ.get("OCR_ENV")
    print(f"OCR_ENV={env}  --prev={args.prev}")
    ok = True
    for k in ("yolo", "cnn", "label_map", "labels"):
        e = P[k].exists()
        ok &= e
        print(f"  {k:9s} {'있음' if e else '없음':3s} {P[k]}")
    pages = read_pages(args.pages)
    print(f"쪽 목록: {args.pages} → {len(pages)}쪽 (판 B test 는 3,933쪽)")
    imgs = index_files(P["images"], {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"})
    labs = index_files([P["labels"]], {".json"})
    found_img = [lookup(imgs, r) for r in pages]
    found_lab = [lookup(labs, r) for r in pages]
    stems = [r["crop_stem"] for r in pages]
    n_img, n_lab = sum(f is not None for f in found_img), sum(f is not None for f in found_lab)
    print(f"  이미지 찾음 {n_img}/{len(stems)}  (찾는 곳: {', '.join(str(p) for p in P['images'])})")
    print(f"  라벨 찾음   {n_lab}/{len(stems)}")
    src_dirs = Counter(str(f.parent) for f in found_img if f is not None)
    for d, c in src_dirs.most_common(3):
        print(f"    {c}쪽 ← {d}")
    if P["label_map"].exists():
        n_cls = len(json.load(open(P["label_map"], encoding="utf-8")))
        print(f"  label_map 항목 {n_cls} (판 B 는 2,456 — 다르면 판 B 가 아님){'' if n_cls == args.expect_classes else '  ← 확인 필요'}")
        ok &= n_cls == args.expect_classes
    for k in ("yolo", "cnn", "label_map"):
        if P[k].exists():
            print(f"  sha1 {k:9s} {sha1(P[k], 12)}")
    try:
        import torch as _t
        print(f"  torch {_t.__version__}, CUDA {'사용 가능 — ' + _t.cuda.get_device_name(0) if _t.cuda.is_available() else '없음 (CPU 로 돈다)'}")
        if P["cnn"].exists() and P["label_map"].exists():
            m = build_cnn(n_cls)
            m.load_state_dict(_t.load(P["cnn"], map_location="cpu", weights_only=False))
            print("  CNN 가중치 로드 성공 (구조 일치)")
    except Exception as ex:   # 점검 단계이므로 원인만 알린다
        ok = False
        print(f"  [문제] torch/CNN 점검 실패: {type(ex).__name__}: {ex}")
    try:
        import ultralytics
        print(f"  ultralytics {ultralytics.__version__}")
    except Exception as ex:
        ok = False
        print(f"  [문제] ultralytics 없음: {ex}")
    ok &= n_img == len(stems) and n_lab == len(stems)
    print("점검 결과:", "OK — run 으로 진행" if ok else "확인할 항목이 있음 (위의 '없음'·'확인 필요'·[문제])")


def load_models(args, P, n_threads):
    global torch
    import torch as _t
    from ultralytics import YOLO
    torch = _t
    torch.manual_seed(42)
    torch.set_num_threads(max(1, n_threads))
    device = args.device
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    det = YOLO(str(P["yolo"]))
    lm = json.load(open(P["label_map"], encoding="utf-8"))
    if len(lm) != args.expect_classes and not args.force:
        raise SystemExit(f"[중단] label_map 항목 {len(lm)} ≠ {args.expect_classes} — 판 B 가 아닐 수 있다 (--force 로 무시)")
    id2char = {v: k for k, v in lm.items()}
    model = build_cnn(len(lm))
    model.load_state_dict(torch.load(P["cnn"], map_location="cpu", weights_only=False))
    model.to(device).eval()

    def detect(img, max_det):
        r = det.predict(img, conf=CONF, iou=IOU_NMS, max_det=max_det, device=device, verbose=False)[0]
        return r.boxes.xyxy.cpu().numpy().astype(float), r.boxes.conf.cpu().numpy().astype(float)

    def classify(img, boxes):
        x, keep = crops_to_tensor(img, boxes)
        chars = [None] * len(boxes)
        with torch.no_grad():
            for s in range(0, len(x), 1024):
                pred = model(x[s:s + 1024].to(device)).argmax(1).cpu().tolist()
                for j, q in enumerate(pred):
                    chars[keep[s + j]] = id2char.get(q, UNK)
        return chars          # None = 빈 크롭 (예비 실험 파이프라인은 건너뜀)

    return detect, classify, device, len(lm)


def write_rows(path, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    for r in rows[1:]:
        for k in r:
            if k not in keys:
                keys.append(k)
    tmp = path.with_suffix(".tmp")
    # (11-05) Windows 에서 백신·색인·편집기가 파일을 잠깐 잡고 있으면 os.replace 가 PermissionError 로 실패한다
    # (학습 서버 에서 두 번 발생). 잠깐 기다렸다 다시 시도하고, 끝내 실패하면 그때만 오류를 낸다.
    for attempt in range(30):
        try:
            with open(tmp, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, fieldnames=keys)
                w.writeheader()
                w.writerows(rows)
            os.replace(tmp, path)
            return
        except PermissionError as ex:
            if attempt == 29:
                raise
            print(f"  [재시도] 저장 실패({ex.__class__.__name__}: {path.name}) — {attempt + 1}/30, 2초 뒤 다시", flush=True)
            time.sleep(2)


def run_pages(pages, P, out_csv, detect, classify, max_det, orig_max_det, log=print, save_every=25):
    """쪽 목록을 처리해 out_csv 에 쓴다 (이미 있는 쪽은 건너뛴다 = 이어 하기)."""
    rows, done = [], set()
    if out_csv.exists():
        with open(out_csv, encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        done = {r["stem"] for r in rows}
    imgs = index_files(P["images"], {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"})
    labs = index_files([P["labels"]], {".json"})
    todo = [r for r in pages if r["crop_stem"] not in done]
    skipped, t0 = [], time.time()
    for k, pr in enumerate(todo):
        stem = pr["crop_stem"]
        ip, lp = lookup(imgs, pr), lookup(labs, pr)
        if ip is None or lp is None:
            skipped.append((stem, "이미지 또는 라벨 없음"))
            continue
        try:
            rec = json.load(open(lp, encoding="utf-8"))
            bgr = cv2.imdecode(np.frombuffer(open(ip, "rb").read(), np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError("이미지 디코딩 실패")
            meta = dict(aihub_stem=pr.get("stem", ""), v1_split=pr.get("split", ""),
                        v1_exclude=pr.get("exclude_reason", ""))
            row = process_page(stem, rec, bgr, detect, classify, max_det, orig_max_det, meta)
        except Exception as ex:
            skipped.append((stem, f"{type(ex).__name__}: {ex}"))
            continue
        if row is None:
            skipped.append((stem, "라벨 글자 없음"))
            continue
        rows.append(row)
        el = time.time() - t0
        per = el / (k + 1)
        log(f"[{len(rows)}/{len(pages)}] {stem} ncol={row['ncol']} n_gt={row['n_gt']} "
            f"{per:.1f}초/쪽, 남은 약 {per * (len(todo) - k - 1) / 60:.0f}분")
        if len(rows) % save_every == 0:
            write_rows(out_csv, rows)
    write_rows(out_csv, rows)
    if skipped:
        sk = out_csv.with_name(out_csv.stem + "_skipped.csv")
        with open(sk, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["stem", "reason"])
            w.writerows(skipped)
        log(f"건너뛴 쪽 {len(skipped)} → {sk.name}")
    return rows, skipped


def cmd_run(args):
    P = resolve(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pages = read_pages(args.pages)
    k, n = (int(v) for v in args.shard.split("/"))
    if not (0 <= k < n):
        raise SystemExit("[중단] --shard 는 k/n (0 ≤ k < n)")
    others = [f.name for f in out.glob("per_page_s*of*.csv")
              if re.fullmatch(r"per_page_s\d+of\d+\.csv", f.name) and not f.name.endswith(f"of{n}.csv")]
    if n == 1 and others and not args.limit and not args.force:
        # (11-05) --shard 를 빠뜨리면 기본값 0/1 = 전체 3,933쪽을 처음부터 다시 돈다. 조각 파일이 이미 있으면 막는다.
        raise SystemExit(f"[중단] --shard 가 없다(기본 0/1 = 전체를 처음부터). 이미 조각 파일이 있다: {', '.join(sorted(others)[:4])} …\n"
                         "        이어서 하려면 --shard k/n 을 붙인다. 정말 전체를 새로 돌리려면 --force.")
    pages = [r for i, r in enumerate(pages) if i % n == k]
    if args.limit:
        pages = pages[:args.limit]
        out_csv = out / "per_page_trial.csv"
    else:
        out_csv = out / f"per_page_s{k}of{n}.csv"
    workers = args.workers or n          # 동시에 도는 창 수. 쪽을 /12 처럼 잘게 나눠도 창이 4개면 --workers 4 (11-05)
    n_threads = max(1, (os.cpu_count() or 4) // workers)
    cv2.setNumThreads(n_threads)
    detect, classify, device, n_cls = load_models(args, P, n_threads)
    print(f"판 B 재측정: {len(pages)}쪽 (조각 {k}/{n}{', 시험 ' + str(args.limit) + '쪽' if args.limit else ''}), "
          f"device={device}, 클래스 {n_cls}, max_det {args.max_det} (원래 추론 {args.orig_max_det}) → {out_csv}")
    t0 = time.time()
    rows, skipped = run_pages(pages, P, out_csv, detect, classify, args.max_det, args.orig_max_det)
    head, dirty = git_head()
    import ultralytics
    meta = dict(cmd="run", shard=args.shard, limit=args.limit, n_pages=len(rows), n_skipped=len(skipped),
                seconds=round(time.time() - t0, 1), device=device, git=head, git_dirty=dirty,
                prev=str(args.prev), yolo=str(P["yolo"]), cnn=str(P["cnn"]), label_map=str(P["label_map"]),
                sha1=dict(yolo=sha1(P["yolo"]), cnn=sha1(P["cnn"]), label_map=sha1(P["label_map"])), n_classes=n_cls,
                conf=CONF, nms_iou=IOU_NMS, match_iou=MATCH_THR, max_det=args.max_det, orig_max_det=args.orig_max_det,
                versions=dict(python=sys.version.split()[0], torch=torch.__version__, ultralytics=ultralytics.__version__,
                              opencv=cv2.__version__, numpy=np.__version__))
    try:
        import skimage
        meta["versions"]["scikit_image"] = skimage.__version__
    except Exception:
        pass
    with open(out_csv.with_name(out_csv.stem + "_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"저장: {out_csv} ({len(rows)}쪽, {meta['seconds'] / 60:.1f}분)")


# ── 요약 ────────────────────────────────────────────────────────────────────────────
METRICS = [   # (이름, 오류 열, 분모 열)
    ("원래 평가·원래 추론(최대 탐지 300) E2E CER [legacy]", "D1C1m300_orig_err", "D1C1m300_orig_n"),
    ("원래 평가·최대 탐지 1,000 E2E CER [legacy]", "D1C1_orig_err", "D1C1_orig_n"),
    ("원래 평가·원래 추론 E2E CER [토큰]", "D1C1m300_orig_tok_err", "D1C1m300_orig_tok_n"),
    ("완벽한 인식기 + 원래 평가 [legacy]", "perf_orig_err", "perf_orig_n"),
    ("완벽한 인식기 + 원래 평가 [토큰]", "perf_orig_tok_err", "perf_orig_tok_n"),
    ("정답 순서만 고침·최대 탐지 300 [legacy]", "D1C1m300_leg_err", "D1C1m300_leg_n"),
    ("정답 순서만 고침·최대 탐지 300 [토큰]", "D1C1m300_err", "D1C1m300_n"),
    ("고친 평가 E2E D1C1 (예비 실험 그대로) [토큰]", "D1C1_err", "D1C1_n"),
    ("① 크롭 원해상도 D1C3", "D1C3_err", "D1C3_n"),
    ("② 이진화 제거 D1C2", "D1C2_err", "D1C2_n"),
    ("③ 탐지 입력 원본 D2C2", "D2C2_err", "D2C2_n"),
    ("D1C1 [legacy, 고친 순서]", "D1C1_legacy_err", "D1C1_legacy_n"),
    ("정렬의 몫 D1 (ex2a)", "D1_ex2a_err", "D1_ex2a_n"),
    ("정렬의 몫 D2 (ex2a)", "D2_ex2a_err", "D2_ex2a_n"),
    ("인식 완벽 E2E D1 (ex2b)", "D1_ex2b_err", "D1_ex2b_n"),
    ("인식 완벽 E2E D2 (ex2b)", "D2_ex2b_err", "D2_ex2b_n"),
    ("매칭 글자 분류 정확도 D1C1", "D1C1_acc_matched", "D1C1_n_matched"),
    ("매칭 글자 분류 정확도 D1C3", "D1C3_acc_matched", "D1C3_n_matched"),
    ("매칭 글자 분류 정확도 D1C2", "D1C2_acc_matched", "D1C2_n_matched"),
    ("매칭 글자 분류 정확도 D2C2", "D2C2_acc_matched", "D2C2_n_matched"),
    ("탐지 재현율 D1 (IoU 0.3)", "D1_n_match", "n_gt"),
    ("탐지 재현율 D2 (IoU 0.3)", "D2_n_match", "n_gt"),
    ("예측/정답 개수 D1", "D1_n_pred", "n_gt"),
    ("예측/정답 개수 D2", "D2_n_pred", "n_gt"),
]
PAGE_MEAN = ["D1C1m300_orig", "perf_orig", "D1C1"]
DIFFS = [("D1C3", "D1C1", "① 크롭 해상도"), ("D1C2", "D1C3", "② 추론 전용 이진화"), ("D2C2", "D1C2", "③ 탐지 입력"),
         ("D2C2", "D1C1", "합계"), ("D1C1", "D1C1m300", "최대 탐지 300 → 1,000 (고친 평가)")]


def load_rows(out):
    files = sorted(f for f in Path(out).glob("per_page_s*of*.csv") if re.fullmatch(r"per_page_s\d+of\d+\.csv", f.name))
    seen, rows = set(), []
    for fp in files:
        with open(fp, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r["stem"] not in seen:
                    seen.add(r["stem"])
                    rows.append(r)
    return files, rows


def col(rows, k):
    return np.array([float(r[k]) for r in rows])


def groups_of(rows):
    g = [("전체", rows), ("split-v1 제외 규칙 통과 쪽", [r for r in rows if r.get("v1_split") != "excluded"])]
    for s in sorted({r["stratum"] for r in rows}):
        g.append((f"열 수 {s}", [r for r in rows if r["stratum"] == s]))
    for s in sorted({r["fmt"] for r in rows}):
        g.append((f"유형 {s}", [r for r in rows if r["fmt"] == s]))
    for s in ("low", "high"):
        g.append((f"해상도 {s}", [r for r in rows if r["res_group"] == s]))
    return [(name, rs) for name, rs in g if rs]


def summarize_rows(rows, B=2000):
    res = {"groups": {}, "diffs": {}}
    for gname, rs in groups_of(rows):
        works = [r["work"] for r in rs]
        info = dict(pages=len(rs), works=len(set(works)), chars=int(col(rs, "n_gt").sum()),
                    median_charw640=float(np.median(col(rs, "gt_charw640"))), metrics={}, page_mean={})
        for name, num, den in METRICS:
            a, d = col(rs, num), col(rs, den)
            if d.sum() == 0:
                continue
            ci = bootstrap_ratio(a, d, groups=works if len(set(works)) > 1 else None, B=B, seed=42)
            info["metrics"][name] = dict(col=num, point=ci.point, lo=ci.lo, hi=ci.hi, units=ci.n_units)
        for key in PAGE_MEAN:
            a, d = col(rs, f"{key}_err"), col(rs, f"{key}_n")
            m = d > 0
            info["page_mean"][key] = float(np.mean(a[m] / d[m])) if m.any() else None
        res["groups"][gname] = info
        dd = {}
        for a_, b_, label in DIFFS:
            na, nb, den = col(rs, f"{a_}_err"), col(rs, f"{b_}_err"), col(rs, f"{a_}_n")
            if den.sum() == 0:
                continue
            ci, p = paired_diff(na, nb, den, groups=works if len(set(works)) > 1 else None, B=B, seed=42)
            dd[label] = dict(a=a_, b=b_, point=ci.point, lo=ci.lo, hi=ci.hi, p_le0=p)
        res["diffs"][gname] = dd
    res["deskew_applied"] = int(sum(r["deskew_applied"] in ("True", "1", True) for r in rows))
    res["fmt_counts"] = dict(Counter(r["fmt"] for r in rows))
    return res


def format_summary(res, n_files, skipped):
    L = [f"판 B 재측정 요약 — 조각 {n_files}개, 쪽 {res['groups']['전체']['pages']}개, 건너뜀 {skipped}",
         "CER·정확도는 Σ/Σ (micro), [ ] = 작품 군집 부트스트랩 95% CI (B=2000, seed 42, 작품 = 권 이름 끝 숫자 뗀 것)", ""]
    for gname, g in res["groups"].items():
        L.append(f"■ {gname}: {g['pages']}쪽 · {g['works']}작품 · {g['chars']:,}자 · 640 실효 글자 폭 중앙값 {g['median_charw640']:.1f}px")
        for name, m in g["metrics"].items():
            L.append(f"   {name:<44s} {100 * m['point']:7.2f}%  [{100 * m['lo']:.2f}, {100 * m['hi']:.2f}]")
        pm = ", ".join(f"{k} {100 * v:.2f}%" for k, v in g["page_mean"].items() if v is not None)
        L.append(f"   (쪽 평균: {pm})")
        for label, d in res["diffs"][gname].items():
            L.append(f"   차이 {label:<28s} {d['a']} − {d['b']} = {100 * d['point']:+.2f}%p "
                     f"[{100 * d['lo']:+.2f}, {100 * d['hi']:+.2f}], P(≤0)={d['p_le0']:.3f}")
        L.append("")
    L.append(f"deskew 적용 {res['deskew_applied']}쪽, 유형 {res['fmt_counts']}")
    return "\n".join(L)


def cmd_status(args):
    """(11-05) 남은 쪽 점검: 전체 쪽 목록에서 per_page_s*of*.csv 어디에도 없는 쪽을 조각별로 센다 (모델·GPU 안 씀)."""
    pages = read_pages(args.pages)
    files, rows = load_rows(Path(args.out))
    done = {r["stem"] for r in rows}
    left = [i for i, r in enumerate(pages) if r["crop_stem"] not in done]
    print(f"전체 {len(pages)}쪽 / 끝남 {len(pages) - len(left)} / 남음 {len(left)}  (읽은 파일 {len(files)}개)")
    for n in (4, 12):
        cnt = Counter(i % n for i in left)
        print(f"  /{n} 조각별 남은 쪽: " + (", ".join(f"{k}/{n}={cnt[k]}" for k in sorted(cnt)) or "없음"))


def cmd_summarize(args):
    out = Path(args.out)
    files, rows = load_rows(out)
    if not rows:
        raise SystemExit(f"[중단] {out} 에 per_page_s*of*.csv 가 없다")
    skipped = 0
    for fp in out.glob("per_page_s*of*_skipped.csv"):
        with open(fp, encoding="utf-8-sig") as f:
            skipped += sum(1 for _ in csv.DictReader(f))
    write_rows(out / "per_page.csv", rows)
    res = summarize_rows(rows, B=args.B)
    res["files"] = [f.name for f in files]
    res["skipped"] = skipped
    with open(out / "summary.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    txt = format_summary(res, len(files), skipped)
    (out / "summary.txt").write_text(txt, encoding="utf-8")
    print(txt)
    print(f"\n저장: {out / 'per_page.csv'}, summary.txt, summary.json")


def main():
    try:
        from src.common import safe_console
        safe_console()
    except Exception:
        pass
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("check", "run", "summarize", "status"))
    ap.add_argument("--prev", default=DEFAULT_PREV, help="1단계 파이프라인 폴더, 읽기 전용")
    ap.add_argument("--yolo", default=None)
    ap.add_argument("--cnn", default=None)
    ap.add_argument("--label-map", default=None)
    ap.add_argument("--images", nargs="*", default=None, help="이미지 폴더(앞이 우선). 기본: data/processed/test/images, data/raw/images")
    ap.add_argument("--labels", default=None)
    ap.add_argument("--pages", default=str(ROOT / "reports" / "diag" / "prev_unk_pages.csv"))
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=0,
                    help="동시에 실행 중인 창 수 (CPU 스레드 = 코어 수 / workers). 0 = --shard 의 n (기존 동작)")
    ap.add_argument("--max-det", type=int, default=1000)
    ap.add_argument("--orig-max-det", type=int, default=300)
    ap.add_argument("--expect-classes", type=int, default=2456)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--B", type=int, default=2000)
    args = ap.parse_args()
    {"check": cmd_check, "run": cmd_run, "summarize": cmd_summarize, "status": cmd_status}[args.cmd](args)


if __name__ == "__main__":
    main()