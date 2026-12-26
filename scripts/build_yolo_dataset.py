"""split-v1 분할 표에서 YOLO 학습 데이터셋(글자 단위·라인 단위)을 만든다.

출력 구조 (ultralytics 규칙: 이미지 경로의 /images/ 를 /labels/ 로 바꾼 곳에서 라벨을 찾는다)
  data/yolo/{char,line}/images/{train,val,test}/img_00000.jpg
  data/yolo/{char,line}/labels/{train,val,test}/img_00000.txt
  data/yolo/{char,line}/data.yaml
  data/yolo/manifest.csv                       쪽별 원본 경로·크기·라벨 수 (재현 기록)
  reports/yolo_dataset_summary.md              분할별 개수와 점검 결과 

설계 결정
  1. 분할은 reports/split/split.csv(태그 split-v1)만 따른다. 여기서 다시 나누지 않는다 (누수 방지).
  2. 파일 이름은 json_file 의 이름(img_XXXXX, ASCII)을 쓴다. 원본 쪽 이름은 한글이라 일부 도구에서 깨진다.
  3. 이미지 배치 방식 (--mode)
       link   : 하드 링크. 추가 디스크 0. 같은 드라이브여야 한다 (실패하면 자동으로 copy).
       copy   : 원본 복사.
       resize : 긴 변을 --max-side 로 줄인 JPEG(품질 95). 학습 때 원본(최대 약 5,000px)을 매번
                디코딩하는 비용을 줄인다. imgsz 1280 실험까지 고려해 기본 2048px.
                라벨은 정규화 좌표라 크기를 바꿔도 그대로 맞다.
     라인 데이터셋의 이미지는 글자 데이터셋 이미지에 하드 링크로 연결해 한 번만 저장한다.
  4. 이미지 실제 크기를 라벨의 Image_width/height 와 비교한다 (헤더만 읽음). 비율이 같으면 정규화
     좌표가 그대로 맞으므로 통과, 비율이 다르면 그 쪽은 건너뛰고 기록한다. EXIF 회전 정보가 있는 이미지도 기록한다.
  5. 전처리 경로(P0~P2)는 여기서 적용하지 않는다 (원본 = 탐지기 입력). 학습과 추론에 같은 입력을 쓰도록
     data.yaml 의 'preprocess: raw' 로 남긴다. RQ3 의 경로별 데이터셋은 나중에 --mode resize 와 함께 만든다.

실행 (저장소 루트):
  python scripts/build_yolo_dataset.py --mode link             # 빠름, 추가 디스크 없음
  python scripts/build_yolo_dataset.py --mode resize --workers 8  # 학습 속도 우선 (디스크 약 10~20GB 예상, 검증 필요)
  python scripts/build_yolo_dataset.py --limit 30 --out data/yolo_try   # 시험용

비용: link 모드는 쪽마다 JSON 파싱 + 이미지 헤더 읽기 O(1) → 수 분. resize 모드는 쪽마다 디코딩·인코딩
(약 0.2~0.5초) → 작업자 수로 나눈 시간. 메모리는 작업자당 이미지 1장.
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import PROJECT_ROOT, imread, imwrite, load_config  # noqa: E402
from src.data import (build_image_index, find_image, line_boxes, load_rename_map, parse_page,  # noqa: E402
                      to_yolo_char_lines, to_yolo_line_lines)

TASKS = ("char", "line")
SPLITS = ("train", "val", "test")
EXIF_ORIENTATION = 0x0112


def image_header(path: Path):
    """(표시 너비, 표시 높이, EXIF 회전값) — 픽셀은 읽지 않는다.

    '표시' 크기 = EXIF 회전을 적용해 보이는 크기 (회전값 5~8 이면 가로·세로가 바뀐다).
    [10-15 확인] AI Hub 라벨은 EXIF 를 적용해 '보이는 대로'의 격자 기준이다 (img_35120, 회전값 3 을 육안 확인).
    """
    from PIL import Image

    with Image.open(path) as im:
        w, h = im.size
        try:
            orient = im.getexif().get(EXIF_ORIENTATION, 1)
        except Exception:
            orient = 1
    if orient in (5, 6, 7, 8):
        w, h = h, w
    return w, h, orient


def place_image(src: Path, dst: Path, mode: str, max_side: int, apply_exif: bool = False) -> str:
    """이미지를 배치하고 실제로 쓴 방식을 돌려준다 (link 실패 시 copy).

    apply_exif: EXIF 회전 정보가 있는 이미지. 라벨은 EXIF 를 적용해 '보이는 대로'의 격자 기준이므로
    (img_35120 육안 확인, 10-15), 회전을 픽셀에 실제로 적용한 뒤 EXIF 없는 PNG 로 저장한다.
    그러면 어떤 도구(OpenCV, ultralytics, PIL)로 읽어도 같은 픽셀 격자가 되어 라벨과 맞는다.
    [정정] 처음 버전은 반대로 '회전 전 격자 기준'이라고 가정해 회전 정보를 버렸다 (exif_stripped).
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    if apply_exif:
        import cv2
        import numpy as np
        from PIL import Image, ImageOps

        dst = dst.with_suffix(".png")
        for old in dst.parent.glob(dst.stem + ".*"):           # 이전 실행의 링크·PNG 제거
            old.unlink()
        with Image.open(src) as im:
            img = cv2.cvtColor(np.asarray(ImageOps.exif_transpose(im).convert("RGB")), cv2.COLOR_RGB2BGR)
        if mode == "resize":
            s = max_side / max(img.shape[:2])
            if s < 1:
                img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        ok, enc = cv2.imencode(".png", img)
        if not ok:
            raise IOError(f"인코딩 실패: {src}")
        enc.tofile(str(dst))
        return "exif_applied"
    if dst.exists():
        return "exists"
    if mode == "resize":
        import cv2

        img = imread(src)
        s = max_side / max(img.shape[:2])
        if s < 1:
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            raise IOError(f"인코딩 실패: {src}")
        enc.tofile(str(dst))
        return "resize"
    if mode == "link":
        try:
            os.link(src, dst)
            return "link"
        except OSError:
            pass
    shutil.copy2(src, dst)
    return "copy"


def plan_page(row: Dict[str, str], json_path: str, image_index, rename_map, image_dir: str,
              min_area: float, ratio_tol: float = 0.01) -> Dict[str, object]:
    """쪽 하나의 라벨과 점검 결과를 만든다 (이미지 배치 전 단계, 부작용 없음)."""
    rec = parse_page(json_path)
    out: Dict[str, object] = {"split": row["split"], "stem": row["stem"], "format": row["format"],
                              "work": row["work"], "name": Path(row["json_file"]).stem,
                              "label_w": rec.width, "label_h": rec.height, "status": "ok"}
    src = find_image(rec, image_dir, rename_map, index=image_index)
    if src is None:
        out["status"] = "no_image"
        return out
    w, h, orient = image_header(src)
    out.update(src=str(src), img_w=w, img_h=h, exif_orientation=orient)
    if (w, h) != (rec.width, rec.height):
        if abs(w / h - rec.width / rec.height) > ratio_tol * rec.width / rec.height:
            out["status"] = "size_mismatch"
            return out
        out["status"] = "scaled"          # 비율 같음 → 정규화 좌표 유효
    cs, ls = {}, {}
    char = to_yolo_char_lines(rec, min_area, cs)
    line = to_yolo_line_lines(rec, min_area, ls)
    out.update(n_char=len(char), n_line=len(line), labels={"char": char, "line": line},
               **{f"char_{k}": cs.get(k, 0) for k in ("clipped", "tiny", "outside")},
               **{f"line_{k}": ls.get(k, 0) for k in ("clipped", "tiny", "outside")})
    return out


def write_yaml(task_dir: Path, name: str, mode: str, max_side: int) -> None:
    import yaml

    content = {"path": str(task_dir.resolve()).replace("\\", "/"),
               "train": "images/train", "val": "images/val", "test": "images/test",
               "names": {0: name},
               # 아래는 ultralytics 가 무시하는 기록용 키
               "split_source": "reports/split/split.csv (tag split-v1)",
               "preprocess": "raw", "image_mode": mode, "max_side": max_side if mode == "resize" else None}
    with open(task_dir / "data.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(content, f, allow_unicode=True, sort_keys=False)


def build(rows: List[Dict[str, str]], json_index: Dict[str, str], image_index, rename_map, image_dir: str,
          out: Path, tasks=TASKS, mode: str = "link", max_side: int = 2048, min_area: float = 16,
          workers: int = 1, log_every: int = 1000) -> List[Dict[str, object]]:
    """쪽 목록 → YOLO 데이터셋. 반환: manifest 행 목록."""
    manifest: List[Dict[str, object]] = []
    t0 = time.time()

    def one(row):
        jp = json_index.get(row["json_file"])
        if jp is None:
            return {"split": row["split"], "stem": row["stem"], "status": "no_label"}
        m = plan_page(row, jp, image_index, rename_map, image_dir, min_area)
        if m["status"] not in ("ok", "scaled"):
            return m
        rot = m.get("exif_orientation", 1) not in (1, None)
        ext = ".png" if rot else (".jpg" if mode == "resize" else Path(m["src"]).suffix.lower())
        first = None
        for task in tasks:
            img_dst = out / task / "images" / row["split"] / f"{m['name']}{ext}"
            lab_dst = out / task / "labels" / row["split"] / f"{m['name']}.txt"
            if first is None:
                m["placed"] = place_image(Path(m["src"]), img_dst, mode, max_side, apply_exif=rot)
                first = img_dst
            else:
                if rot:
                    for old in img_dst.parent.glob(img_dst.stem + ".*"):
                        old.unlink()
                place_image(first, img_dst, "link", max_side)      # 두 번째 과제는 첫 이미지에 링크
            lab_dst.parent.mkdir(parents=True, exist_ok=True)
            lab_dst.write_text("\n".join(m["labels"][task]) + ("\n" if m["labels"][task] else ""),
                               encoding="utf-8")
        del m["labels"]
        return m

    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for k, m in enumerate(ex.map(one, rows), 1):
            manifest.append(m)
            if k % log_every == 0:
                print(f"  {k}/{len(rows)}쪽 ({time.time() - t0:.0f}s)")

    for task in tasks:
        (out / task).mkdir(parents=True, exist_ok=True)
        write_yaml(out / task, task, mode, max_side)
    return manifest


def check_dataset(out: Path, tasks=TASKS) -> List[str]:
    """이미지·라벨 짝, 분할 간 이름 중복, 좌표 범위를 점검한다. 문제 목록을 돌려준다."""
    problems = []
    for task in tasks:
        seen: Dict[str, str] = {}
        for split in SPLITS:
            idir, ldir = out / task / "images" / split, out / task / "labels" / split
            imgs = {p.stem for p in idir.glob("*")} if idir.exists() else set()
            labs = {p.stem for p in ldir.glob("*.txt")} if ldir.exists() else set()
            if imgs != labs:
                problems.append(f"{task}/{split}: 이미지 {len(imgs)} ≠ 라벨 {len(labs)}")
            for s in imgs:
                if s in seen:
                    problems.append(f"{task}: {s} 가 {seen[s]} 와 {split} 에 모두 있음 (누수)")
                seen[s] = split
            for p in list(ldir.glob("*.txt"))[:200] if ldir.exists() else []:   # 표본 좌표 점검
                for ln in p.read_text(encoding="utf-8").splitlines():
                    v = [float(x) for x in ln.split()[1:]]
                    if len(v) != 4 or not all(0 <= x <= 1 for x in v):
                        problems.append(f"{p}: 좌표 범위 밖 {ln}")
                        break
    return problems


def summarize(manifest, problems, args, elapsed) -> str:
    st = Counter(m["status"] for m in manifest)
    by = defaultdict(lambda: Counter())
    for m in manifest:
        if m["status"] in ("ok", "scaled"):
            c = by[(m["split"], m["format"])]
            c["pages"] += 1
            c["char"] += m["n_char"]
            c["line"] += m["n_line"]
            for k in ("char_clipped", "char_tiny", "char_outside", "line_clipped", "line_tiny", "line_outside"):
                c[k] += m[k]
    placed = Counter(m.get("placed") for m in manifest if m.get("placed"))
    exif = [f"{m['name']}({m['split']}, orientation={m['exif_orientation']})" for m in manifest
            if m.get("exif_orientation", 1) not in (1, None)]
    lines = ["# YOLO 데이터셋 생성 요약 (build_yolo_dataset.py)", "",
             f"- 분할 원본: `reports/split/split.csv` (split-v1), 대상 쪽 {len(manifest)}",
             f"- 이미지 배치: mode={args.mode}" + (f", max_side={args.max_side}" if args.mode == "resize" else "")
             + f" → {dict(placed)}",
             f"- 상태: {dict(st)}  (scaled = 이미지 크기가 라벨과 다르지만 비율이 같아 사용)",
             f"- EXIF 회전 정보가 있는 이미지: {len(exif)} {exif[:5]} → 회전을 적용한 PNG 로 저장 (exif_applied)",
             f"- 라벨: 이미지 경계를 넘은 박스는 잘라서 사용(clipped), 면적 {args.min_area}px² 미만(tiny)·완전히 밖(outside)만 제외",
             f"- 점검 문제: {len(problems)}" + ("" if not problems else " — " + "; ".join(problems[:5])),
             f"- 소요 시간 {elapsed:.0f}s", "",
             "| 분할 | 유형 | 쪽 | 글자 박스 | 라인 박스 | 글자 clip / tiny / outside | 라인 clip / tiny / outside |",
             "|---|---|---:|---:|---:|---|---|"]
    for (split, fmt), c in sorted(by.items(), key=lambda kv: (SPLITS.index(kv[0][0]), kv[0][1])):
        lines.append(f"| {split} | {fmt} | {c['pages']:,} | {c['char']:,} | {c['line']:,} | "
                     f"{c['char_clipped']:,} / {c['char_tiny']:,} / {c['char_outside']:,} | "
                     f"{c['line_clipped']:,} / {c['line_tiny']:,} / {c['line_outside']:,} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default=None)
    ap.add_argument("--split", default=str(PROJECT_ROOT / "reports" / "split" / "split.csv"))
    ap.add_argument("--out", default=str(PROJECT_ROOT / "data" / "yolo"))
    ap.add_argument("--tasks", nargs="+", default=list(TASKS), choices=TASKS)
    ap.add_argument("--mode", default="link", choices=("link", "copy", "resize"))
    ap.add_argument("--max-side", type=int, default=2048)
    ap.add_argument("--workers", type=int, default=1, help="resize 모드에서 4~8 권장")
    ap.add_argument("--limit", type=int, default=0, help="시험용: 분할마다 앞에서 N쪽")
    ap.add_argument("--clean", action="store_true", help="출력 폴더를 지우고 새로 만든다")
    ap.add_argument("--only", nargs="*", default=None,
                    help="이 이름(img_XXXXX)의 쪽만 다시 만든다. manifest·요약 파일은 건드리지 않는다")
    args = ap.parse_args()

    cfg = load_config(args.env)
    paths = cfg["paths"]
    args.min_area = cfg["data"]["min_box_area"]
    out = Path(args.out)
    if not out.is_absolute():
        out = PROJECT_ROOT / out
    if args.clean and out.exists():
        shutil.rmtree(out)

    with open(args.split, encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] in SPLITS]
    if args.only:
        rows = [r for r in rows if Path(r["json_file"]).stem in set(args.only)]
    if args.limit:
        per = defaultdict(list)
        for r in rows:
            per[r["split"]].append(r)
        rows = [r for s in SPLITS for r in per[s][:args.limit]]
    rows.sort(key=lambda r: (SPLITS.index(r["split"]), r["json_file"]))      # 결정적 처리 순서
    print(f"대상 {len(rows)}쪽 ({Counter(r['split'] for r in rows)})")

    print("라벨·이미지 색인 중...")
    json_index = {}
    for root, _, files in os.walk(paths["raw_labels"]):
        for fn in files:
            if fn.lower().endswith(".json"):
                json_index[fn] = os.path.join(root, fn)
    image_index = build_image_index(paths["raw_images"])
    rename_map = load_rename_map(paths["rename_map"]) if paths.get("rename_map") else None

    t0 = time.time()
    manifest = build(rows, json_index, image_index, rename_map, paths["raw_images"], out, args.tasks,
                     args.mode, args.max_side, args.min_area, args.workers)
    problems = check_dataset(out, args.tasks)
    if args.only:
        for m in manifest:
            print({k: m.get(k) for k in ("split", "name", "status", "placed", "img_w", "img_h", "label_w",
                                         "label_h", "exif_orientation", "n_char", "n_line")})
        print(f"점검 문제: {problems or '없음'}  (manifest·요약 파일은 갱신하지 않음)")
        return

    cols = ["split", "stem", "name", "format", "work", "status", "placed", "src", "img_w", "img_h",
            "label_w", "label_h", "exif_orientation", "n_char", "n_line", "char_clipped", "char_tiny",
            "char_outside", "line_clipped", "line_tiny", "line_outside"]
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(manifest)
    text = summarize(manifest, problems, args, time.time() - t0)
    rep = PROJECT_ROOT / "reports" / "yolo_dataset_summary.md"
    if not args.limit:
        rep.write_text(text, encoding="utf-8")
    print(text)
    print(f"\n데이터셋: {out}" + ("" if args.limit else f"\n요약: {rep}"))


if __name__ == "__main__":
    main()
