"""인식기(CNN) 학습용 글자 크롭 데이터셋 — split-v1 의 정답 박스를 원본 해상도에서 자른다 (8장 3번, 10-26 결정 4).

왜 다시 만드는가
  선행 CNN 과 어휘는 쪽 무작위 분할·전체 어휘로 만들어져 split-v1 test 와 누수 가능 → E2E 의 실제 인식 수치로 쓸 수 없다.
  여기서는 train 분할 쪽만으로 어휘(LabelMap.build, min_count)를 만들고, train/val 크롭만 학습에 쓴다.

크롭 규칙 = 추론 규칙 (src/recognize/crops.py)
  이미지: data/yolo/char/images/<분할> (탐지기·eval_e2e 와 같은 파일, EXIF 적용본) → 컬러로 읽어 BGR2GRAY
  박스: 라벨 좌표 → 이미지 좌표 (라벨 크기/이미지 크기 비율), int 절사·클립, 64×64 쌍선형 + 둘레 4px 문맥 (72×72 저장)
  실험 ③ 근거: 원본 해상도·원본 그레이 크롭이 640 이진 크롭보다 분류 정확도가 크게 높았다 (0.283 → 0.719).

표본
  어휘는 train **전체** 쪽의 토큰으로 만든다 (표본 비율과 무관).
  크롭은 쪽 단위 무작위 표본 (--frac-train 기본 0.5, --frac-val 0.2, seed 42) — 디스크(72² B/자)와 시간 때문.
  train 전체는 약 510만 자 × 5,184 B ≈ 26GB → 기본값으로 약 13GB (먼저 --dry-run 으로 추정치 확인).
  test 는 기본으로 만들지 않는다. --subsets test 는 모델 확정 후 GT 박스 분류 정확도 보고용 (train_cnn --eval-only test).
  쓰는 순서는 무작위 순열 → 학습 때 연속 구간을 읽어도 섞인 표본이 된다 (train_cnn 의 청크 읽기).

출력 (data/ 는 커밋 제외)
  data/crops/meta/label_map.json, rare_chars.json, token_counts.json   (eval_e2e --label-meta 로 그대로 사용)
  data/crops/<분할>/x.npy (N,72,72) uint8 memmap, y.npy (N,) int32 (−1 = 크롭 실패), page.npy (N,) int32, pages.csv
  data/crops/manifest.json
  reports/crops/summary.md, manifest.json

실행 (저장소 루트)
  python scripts/build_crop_dataset.py --dry-run             # 쪽·글자 수, 디스크 추정만
  python scripts/build_crop_dataset.py --limit 30            # 분할당 30쪽으로 동작 확인 (--out data/crops_smoke 권장)
  python scripts/build_crop_dataset.py                       # 본 생성 (train 50%, val 20%)
  python scripts/build_crop_dataset.py --subsets test        # 모델 확정 후 test 크롭만 추가 (기존 train/val 기록은 유지)
  python scripts/build_crop_dataset.py --path P1 --frac-train 0.25   # RQ3: 경로 P1 로 전처리한 쪽에서 자름 → data/crops_P1

여러 번 실행할 때 (10-26 수정)
  - manifest·summary 는 덮어쓰지 않고 분할별 기록을 합친다 (이전: --subsets test 실행이 train/val 기록을 지움).
  - 어휘는 매번 train 토큰으로 다시 만들고, 이미 있는 meta/label_map.json 과 다르면 멈춘다 (학습된 모델과 어휘 불일치 방지).
RQ3 전처리 경로 (--path P0|P1|P2, src/preprocess/paths.apply_path)
  쪽 전체에 경로를 적용한 뒤 같은 규칙으로 자른다 (CLAHE·Sauvola 는 쪽 단위 연산이라 크롭 뒤 적용과 결과가 다름).
  학습·추론 전처리 일치 원칙: 경로별 인식기는 그 경로의 크롭으로만 학습하고, 추론(rq3_gate.py)도 같은 apply_path 를 쓴다.
  지정하지 않으면 원본 그레이(BGR2GRAY, 블러 없음) — cnn_v1 의 입력.
복잡도: JSON 파싱 O(쪽), 크롭 O(N·72²). 메모리: 박스 좌표 O(N) + 쪽 이미지 1장/작업자. 쓰기는 memmap (RAM 에 다 올리지 않음).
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
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import PROJECT_ROOT, load_config  # noqa: E402
from src.data import parse_page  # noqa: E402
from src.recognize import MARGIN, SIZE, STORE, LabelMap  # noqa: E402

IMG_EXTS = (".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG")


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
    return {"commit": run("git", "rev-parse", "HEAD"), "dirty": bool(status), "dirty_files": status.splitlines()[:50]}


def find_image(img_dir: Path, name: str):
    for ext in IMG_EXTS:
        p = img_dir / (name + ext)
        if p.exists():
            return p
    return None


def _crop_page(task):
    """작업자: (이미지 경로, 라벨 좌표 박스 (n,4), 라벨 폭, 라벨 높이) → (n,S,S) uint8, 성공 마스크 (n,)."""
    import cv2
    from src.common import imread
    from src.recognize import crop_padded
    cv2.setNumThreads(1)
    path, boxes, lw, lh, path_id, params = task
    n = len(boxes)
    out = np.full((n, STORE, STORE), 255, np.uint8)
    ok = np.zeros(n, bool)
    if path is None:
        return out, ok
    img = imread(path)
    if path_id:
        from src.preprocess import apply_path
        gray = apply_path(img, path_id, params)
    else:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    ih, iw = gray.shape[:2]
    sx, sy = lw / iw, lh / ih                                  # 이미지 → 라벨 (eval_e2e 와 같은 정의)
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        c = crop_padded(gray, (x1 / sx, y1 / sy, x2 / sx, y2 / sy), SIZE, MARGIN)
        if c is not None:
            out[i], ok[i] = c, True
    return out, ok


def merge_manifests(old_data: dict, old_rep: dict, stats: dict, new_run: dict):
    """기존 기록 + 이번 실행 → (분할별 기록, 실행 목록, note).

    10-29 수정: 이전에는 data/crops/manifest.json 만 읽어, data 쪽에 test 기록만 있으면(10-27 수동 병합은 reports 쪽에만 함)
    reports/crops/manifest.json 의 train/val 기록을 다시 지웠다. 이제 두 파일을 모두 읽어 합친다.
    분할 기록: reports → data → 이번 실행 순으로 덮어씀 (이번에 만든 분할만 갱신). 실행 목록: 중복 제거 후 순서 유지.
    """
    merged = dict(old_rep.get("subsets", {}))
    merged.update(old_data.get("subsets", {}))
    merged.update(stats)
    runs, seen = [], set()
    for old in (old_rep, old_data):
        rs = old.get("runs", [])
        if not rs and old:
            rs = [{"argv": old.get("argv"), "subsets": sorted(old.get("subsets", {})), "git": old.get("git"),
                   "elapsed_s": old.get("elapsed_s")}]
        for r in rs:
            k = json.dumps(r, sort_keys=True, ensure_ascii=False)
            if k not in seen:
                seen.add(k)
                runs.append(r)
    runs.append(new_run)
    return merged, runs, old_rep.get("note") or old_data.get("note")


def main() -> None:
    from src.common import safe_console
    safe_console()
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default=None)
    ap.add_argument("--split", default=str(PROJECT_ROOT / "reports" / "split" / "split.csv"))
    ap.add_argument("--subsets", nargs="+", default=["train", "val"], choices=("train", "val", "test"))
    ap.add_argument("--data-root", default=str(PROJECT_ROOT / "data" / "yolo"))
    ap.add_argument("--raw-labels", default=None, help="기본: config paths.raw_labels")
    ap.add_argument("--path", default=None, choices=("P0", "P1", "P2"), help="RQ3 전처리 경로 (기본: 원본 그레이)")
    ap.add_argument("--out", default=None, help="기본: data/crops (경로 지정 시 data/crops_<경로>)")
    ap.add_argument("--reports", default=None, help="기본: reports/crops (경로 지정 시 reports/crops_<경로>)")
    ap.add_argument("--force-vocab", action="store_true", help="기존 label_map 과 달라도 덮어씀 (기존 모델과 호환 깨짐)")
    ap.add_argument("--frac-train", type=float, default=0.5)
    ap.add_argument("--frac-val", type=float, default=0.2)
    ap.add_argument("--frac-test", type=float, default=1.0)
    ap.add_argument("--min-count", type=int, default=None, help="기본: config recognizer.min_count (50)")
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 2)))
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--limit", type=int, default=0, help="분할당 쪽 수 상한 (동작 확인용, 어휘도 이 쪽들로 만듦)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.env)
    seed = args.seed if args.seed is not None else cfg["project"]["seed"]
    min_count = args.min_count if args.min_count is not None else cfg["recognizer"]["min_count"]
    raw_labels = args.raw_labels or cfg["paths"]["raw_labels"]
    suffix = f"_{args.path}" if args.path else ""
    out = Path(args.out or PROJECT_ROOT / "data" / f"crops{suffix}")
    rep = Path(args.reports or PROJECT_ROOT / "reports" / f"crops{suffix}")
    from src.preprocess import PreprocessParams
    pparams = PreprocessParams.from_config(cfg)
    t0 = time.time()

    with open(args.split, encoding="utf-8-sig") as f:
        allrows = list(csv.DictReader(f))
    by_split = {s: sorted([r for r in allrows if r["split"] == s], key=lambda r: r["json_file"])
                for s in ("train", "val", "test")}
    if args.limit:
        by_split = {s: rs[:args.limit] for s, rs in by_split.items()}

    print("라벨 파일 색인 중...")
    jidx = {}
    for root, _, files in os.walk(raw_labels):
        for fn in files:
            if fn.lower().endswith(".json"):
                jidx[fn] = os.path.join(root, fn)
    n_found = sum(r["json_file"] in jidx for r in by_split["train"])
    print(f"  환경 {cfg['env']} / raw_labels = {raw_labels} / 라벨 {len(jidx):,}개, train 대상 {n_found}/{len(by_split['train'])}쪽 찾음")
    if n_found == 0:
        sys.exit("[중단] train 쪽의 라벨 JSON 을 하나도 찾지 못했습니다. configs/paths_local.yaml 의 경로를 확인하세요.")

    # 1) 쪽 표본 (분할마다 독립 시드) — 어휘는 표본과 무관하게 train 전체
    fracs = {"train": args.frac_train, "val": args.frac_val, "test": args.frac_test}
    chosen = {}
    for k, s in enumerate(("train", "val", "test")):
        rs = by_split[s]
        rng = np.random.default_rng(seed + k)
        m = len(rs) if fracs[s] >= 1 else int(round(fracs[s] * len(rs)))
        idx = np.sort(rng.choice(len(rs), size=m, replace=False)) if m < len(rs) else np.arange(len(rs))
        chosen[s] = {rs[i]["json_file"] for i in idx}

    # 2) JSON 파싱: train 전체(어휘) + 요청 분할의 표본 쪽(박스)
    pages = {s: [] for s in args.subsets}
    counter, missing_json = Counter(), []
    todo = [("train", r) for r in by_split["train"]]
    todo += [(s, r) for s in args.subsets if s != "train" for r in by_split[s] if r["json_file"] in chosen[s]]
    for k, (s, r) in enumerate(todo, 1):
        jp = jidx.get(r["json_file"])
        if jp is None:
            missing_json.append(r["json_file"])
            continue
        rec = parse_page(jp)
        toks = [c.text for c in rec.chars]
        if s == "train":
            counter.update(toks)
        if s in pages and r["json_file"] in chosen[s] and rec.chars:
            pages[s].append({"row": r, "boxes": np.array([c.xyxy for c in rec.chars], np.float32),
                             "toks": toks, "w": rec.width, "h": rec.height})
        if k % 2000 == 0:
            print(f"  JSON {k}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)

    labels = LabelMap.build(counter.elements(), min_count=min_count)
    n_tok = sum(counter.values())
    unk_tok = sum(n for ch, n in counter.items() if n < min_count)
    print(f"어휘: {len(labels):,} 클래스(<UNK> 포함), train 토큰 {n_tok:,}, 종류 {len(counter):,}, "
          f"희소(<{min_count}) {len(labels.rare_chars):,}종 = 토큰의 {unk_tok / max(1, n_tok):.4%}")

    stats = {}
    for s in args.subsets:
        N = sum(len(p["toks"]) for p in pages[s])
        ys = [labels.encode(t) for p in pages[s] for t in p["toks"]]
        oov = sum(1 for p in pages[s] for t in p["toks"] if t not in counter)
        stats[s] = {"pages_total": len(by_split[s]), "pages": len(pages[s]), "frac": fracs[s], "n": N,
                    "unk_rate": float(np.mean(np.array(ys) == 0)) if ys else 0.0,
                    "oov_rate_vs_train": oov / max(1, N), "works": len({p["row"]["work"] for p in pages[s]}),
                    "disk_gb": N * STORE * STORE / 1e9}
        print(f"  {s}: 쪽 {len(pages[s]):,}/{len(by_split[s]):,} (비율 {fracs[s]}), 글자 {N:,}, 작품 {stats[s]['works']}, "
              f"<UNK> 비율 {stats[s]['unk_rate']:.4f}, train 에 없는 글자 {stats[s]['oov_rate_vs_train']:.4f}, "
              f"디스크 약 {stats[s]['disk_gb']:.1f}GB")
    if missing_json:
        print(f"  라벨 없는 쪽 {len(missing_json)} (예: {missing_json[:3]})")
    if args.dry_run:
        print("--dry-run: 여기서 멈춥니다 (아무것도 쓰지 않음)")
        return

    old_lm = out / "meta" / "label_map.json"
    if old_lm.exists():
        with open(old_lm, encoding="utf-8") as f:
            same = json.load(f) == labels.char2id
        if not same and not args.force_vocab:
            sys.exit(f"[중단] 새 어휘가 기존 {old_lm} 와 다릅니다 (설정·분할·--limit 차이?). 이 폴더로 학습한 모델과 어긋나므로 멈춥니다.\n"
                     "  다른 --out 을 쓰거나, 의도한 것이면 --force-vocab")
        print(f"  어휘: 기존 label_map 과 {'같음' if same else '다름 (--force-vocab 로 덮어씀)'}")
    (out / "meta").mkdir(parents=True, exist_ok=True)
    labels.save(out / "meta")
    (out / "meta" / "token_counts.json").write_text(
        json.dumps(dict(sorted(counter.items(), key=lambda kv: -kv[1])), ensure_ascii=False, indent=0), encoding="utf-8")

    # 3) 크롭 → memmap (무작위 순열 위치에 기록)
    for k, s in enumerate(args.subsets):
        d = out / s
        d.mkdir(parents=True, exist_ok=True)
        N = stats[s]["n"]
        img_dir = Path(args.data_root) / "char" / "images" / s
        x = np.lib.format.open_memmap(d / "x.npy", mode="w+", dtype=np.uint8, shape=(N, STORE, STORE))
        y = np.full(N, -1, np.int32)
        pg = np.full(N, -1, np.int32)
        perm = np.random.default_rng(seed + 100 + k).permutation(N)
        tasks, offs, no_img = [], [], []
        o = 0
        for p in pages[s]:
            name = Path(p["row"]["json_file"]).stem
            ip = find_image(img_dir, name)
            if ip is None:
                no_img.append(name)
            tasks.append((str(ip) if ip else None, p["boxes"], p["w"], p["h"], args.path, pparams))
            offs.append(o)
            o += len(p["toks"])
        fail = 0
        t1 = time.time()
        with Pool(args.workers) as pool:
            for j, (crops, ok) in enumerate(pool.imap(_crop_page, tasks, chunksize=2)):
                p, o = pages[s][j], offs[j]
                pos = perm[o:o + len(crops)]
                x[pos] = crops
                y[pos] = np.where(ok, [labels.encode(t) for t in p["toks"]], -1)
                pg[pos] = j
                fail += int((~ok).sum())
                if (j + 1) % 500 == 0 or j + 1 == len(tasks):
                    print(f"  {s} {j + 1}/{len(tasks)}쪽 ({time.time() - t1:.0f}s)", flush=True)
        x.flush()
        del x
        np.save(d / "y.npy", y)
        np.save(d / "page.npy", pg)
        with open(d / "pages.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["page_idx", "json_file", "stem", "work", "format", "res_group", "in_main", "n_chars"])
            for j, p in enumerate(pages[s]):
                r = p["row"]
                w.writerow([j, r["json_file"], r["stem"], r["work"], r["format"], r["res_group"], r["in_main"],
                            len(p["toks"])])
        stats[s].update(crop_fail=fail, no_image_pages=len(no_img), no_image_examples=no_img[:10],
                        seconds=round(time.time() - t1))
        print(f"  {s}: 크롭 실패 {fail}, 이미지 없는 쪽 {len(no_img)}")

    rd = lambda p: json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}  # noqa: E731
    stats, runs, note = merge_manifests(rd(out / "manifest.json"), rd(rep / "manifest.json"), stats,
                                        {"argv": sys.argv, "subsets": list(stats), "git": git_info(),
                                         "elapsed_s": round(time.time() - t0), "time": time.strftime("%Y-%m-%d %H:%M:%S")})
    manifest = {"argv": sys.argv, "runs": runs, "env": cfg["env"], "seed": seed, "min_count": min_count,
                "path": args.path or "raw_gray", "preprocess_params": vars(pparams) if args.path else None,
                "size": SIZE,
                "margin": MARGIN, "store": STORE, "n_classes": len(labels), "n_rare_types": len(labels.rare_chars),
                "train_tokens": n_tok, "train_unk_token_rate": unk_tok / max(1, n_tok), "subsets": stats,
                "split_sha1": sha1(args.split), "label_map_sha1": sha1(out / "meta" / "label_map.json"),
                "data_root": args.data_root, "git": git_info(), "elapsed_s": round(time.time() - t0),
                "crop_rule": "color imread -> BGR2GRAY; label->image scale; int-truncate+clip; "
                             "warpAffine INTER_LINEAR equiv. cv2.resize to 64, +4px context (72x72)",
                **({"note": note} if note else {})}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    rep.mkdir(parents=True, exist_ok=True)
    (rep / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    L = ["# 인식기 크롭 데이터셋 (build_crop_dataset.py)", "",
         f"- 어휘: {len(labels):,} 클래스 (<UNK> 포함), train 전체 토큰 {n_tok:,}에서 min_count {min_count}, "
         f"희소 {len(labels.rare_chars):,}종 → 토큰의 {unk_tok / max(1, n_tok):.4%} 가 <UNK>",
         f"- 크롭: 원본 해상도, 전처리 {args.path or '원본 그레이 (블러 없음)'}, 64×64 + 둘레 {MARGIN}px "
         f"(저장 {STORE}×{STORE}), seed {seed}",
         f"- 실행 {len(runs)}회: " + "; ".join(f"{'+'.join(r['subsets'] or [])}" for r in runs), "",
         "| 분할 | 쪽 (표본/전체) | 작품 | 글자 | <UNK> 비율 | train 에 없는 글자 | 크롭 실패 | 디스크 |",
         "|---|---|---:|---:|---:|---:|---:|---:|"]
    for s, st in stats.items():
        L.append(f"| {s} | {st['pages']:,}/{st['pages_total']:,} ({st['frac']}) | {st['works']} | {st['n']:,} | "
                 f"{st['unk_rate']:.4f} | {st['oov_rate_vs_train']:.4f} | {st.get('crop_fail', '')} | {st['disk_gb']:.1f}GB |")
    (rep / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L) + f"\n\n저장: {out} / 요약: {rep} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
