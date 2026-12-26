"""YOLO 탐지기 학습 (글자 단위 기준선 / 라인 단위 RQ1) — data/yolo/{char,line}/data.yaml 을 쓴다.

하이퍼파라미터 기본값은 configs/base.yaml 의 detector.{char,line}. 명령줄 인자가 있으면 그 값이 우선한다.
ultralytics 가 runs/{task}/{name}/args.yaml 에 모든 인자를 기록하고, 이 스크립트는 같은 폴더에
run_meta.json (git 커밋, 분할 태그, 데이터셋 요약 해시, 명령줄)을 추가로 남긴다 → 재현 기록.

데이터 증강에서 바꾼 기본값 (ultralytics 기본 → 본 연구)
  fliplr 0.5 → 0.0 : 좌우 반전은 글자 모양을 거울상으로 만들고, 세로쓰기의 '오른쪽 열부터' 배치도 뒤집는다.
                     실제 문헌에 없는 입력을 만들므로 끈다. (flipud 는 ultralytics 기본이 이미 0)
  그 밖의 증강(mosaic, scale, HSV 등)은 기본값을 유지하고 args.yaml 에 기록된다.
  mosaic 은 쪽 4장을 이어 붙이므로 경계에서 라인이 잘린 라벨이 생긴다 — 마지막 close_mosaic(기본 10) epoch 은 꺼진다.

실행 예 (저장소 루트)
  python scripts/train_yolo.py --task line --epochs 1 --batch -1 --fraction 0.05 --name trial   # 시험: 5%, AutoBatch
  python scripts/train_yolo.py --task line --epochs 3 --fraction 0.2 --lr0 0.01 --name pilot_lr01      # 학습률 비교
  python scripts/train_yolo.py --task line --name line_640                                        # 본 학습 (config 값)
  python scripts/train_yolo.py --task line --imgsz 1280 --name line_1280                          # 해상도 비교
  python scripts/train_yolo.py --task char --name char_640                                        # 글자 기준선
  python scripts/train_yolo.py --task line --dry-run                                              # 인자만 출력
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import PROJECT_ROOT, load_config, resolve_device, set_seed  # noqa: E402


def torch_info() -> dict:
    try:
        import torch
        return {"torch": torch.__version__, "cuda_build": torch.version.cuda, "cuda_available": torch.cuda.is_available(),
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    except ImportError:
        return {"torch": None}


def git_info() -> dict:
    def run(*cmd):
        try:
            return subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception:
            return ""
    return {"commit": run("git", "rev-parse", "HEAD"), "dirty": bool(run("git", "status", "--porcelain")),
            "split_tag_commit": run("git", "rev-list", "-n", "1", "split-v1")}


def file_sha1(p: Path) -> str:
    return hashlib.sha1(p.read_bytes()).hexdigest() if p.exists() else ""


def resolve_args(args, cfg) -> dict:
    d = dict(cfg["detector"][args.task])
    bz = cfg["detector"].get("batch_by_imgsz", {})
    imgsz = args.imgsz or d["imgsz"]
    batch = args.batch if args.batch is not None else bz.get(imgsz, d["batch"])
    return {
        "weights": args.weights or d["weights"], "imgsz": imgsz, "epochs": args.epochs or d["epochs"],
        "batch": batch, "lr0": args.lr0 if args.lr0 is not None else d["lr0"], "optimizer": d["optimizer"], "patience": d["patience"],
        "max_det": d["max_det"], "seed": cfg["project"]["seed"],
        "overrides": {"fliplr": 0.0, "fraction": args.fraction, "workers": args.workers,
                      "val": not args.no_val, "plots": True},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default=None)
    ap.add_argument("--task", required=True, choices=("char", "line"))
    ap.add_argument("--name", default=None)
    ap.add_argument("--data", default=None, help="기본: data/yolo/{task}/data.yaml")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--imgsz", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None, help="-1 = AutoBatch (GPU 메모리 약 60%)")
    ap.add_argument("--lr0", type=float, default=None, help="초기 학습률 (기본: config)")
    ap.add_argument("--fraction", type=float, default=1.0, help="학습 데이터 중 사용할 비율 (시험용)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-val", action="store_true", help="학습 중 검증 생략 (시험용)")
    ap.add_argument("--allow-cpu", action="store_true", help="GPU 가 없어도 CPU 로 학습 (기본은 중단)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.env)
    a = resolve_args(args, cfg)
    data = Path(args.data) if args.data else PROJECT_ROOT / "data" / "yolo" / args.task / "data.yaml"
    name = args.name or f"{args.task}_{a['imgsz']}"
    out_dir = PROJECT_ROOT / "runs" / args.task
    device = resolve_device(cfg["project"].get("device", "auto"))
    ti = torch_info()
    print(json.dumps({"data": str(data), "name": name, "device": device, **ti, **a}, ensure_ascii=False, indent=2))
    if args.dry_run:
        return
    # [10-15] 시험 학습이 GPU 없이 CPU 로 조용히 돌아간 일이 있었다 (CPU 빌드 torch → AutoBatch 도 기본값 16).
    # 실험 기록이 장비에 따라 달라지지 않도록, GPU 가 없으면 명시적으로 허락하지 않는 한 멈춘다.
    if device == "cpu" and not args.allow_cpu:
        sys.exit("[중단] GPU 를 찾지 못했습니다 (torch.cuda.is_available() = False).\n"
                 f"  설치된 torch: {ti.get('torch')} (CUDA 빌드: {ti.get('cuda_build')})\n"
                 "  CUDA 빌드 torch 를 설치하거나, CPU 로 돌리려면 --allow-cpu 를 붙이세요.")
    if not data.exists():
        sys.exit(f"[중단] 데이터셋 없음: {data}  →  python scripts/build_yolo_dataset.py 먼저 실행")

    set_seed(a["seed"])
    from src.detect import YOLODetector

    det = YOLODetector(a["weights"], imgsz=a["imgsz"], max_det=a["max_det"])
    t0 = time.time()
    best = det.train(str(data), str(out_dir), name, epochs=a["epochs"], batch=a["batch"], seed=a["seed"],
                     lr0=a["lr0"], optimizer=a["optimizer"], patience=a["patience"], **a["overrides"])
    meta = {"task": args.task, "name": name, "argv": sys.argv, "resolved": a, "data_yaml": str(data),
            "device": device, "torch": ti,
            "dataset_summary_sha1": file_sha1(PROJECT_ROOT / "reports" / "yolo_dataset_summary.md"),
            "split_csv_sha1": file_sha1(PROJECT_ROOT / "reports" / "split" / "split.csv"),
            "git": git_info(), "elapsed_s": round(time.time() - t0), "best": str(best)}
    (best.parent.parent / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n완료: {best}\n기록: {best.parent.parent / 'run_meta.json'}")


if __name__ == "__main__":
    main()
