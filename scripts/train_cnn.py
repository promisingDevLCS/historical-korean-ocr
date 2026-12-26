"""글자 분류 CNN 재학습 — split-v1 train 크롭으로 학습, val 로 조기 종료 (8장 3번, 10-26 결정 4).

구조: src/recognize/cnn_classifier.py (선행 구조 그대로, 입력 1×64×64). 바꾼 것은 어휘(train 만)와 학습 데이터(split-v1)뿐이다.
입력: scripts/build_crop_dataset.py 의 data/crops/{train,val}/x.npy (72×72, 무작위 순서로 저장)
학습
  - 증강 (GPU, src/recognize/crops.jitter_batch): 박스 흔들기(배율 ±8%, 이동 ±3px) + 명암(±15%). 반전 없음.
    이유: E2E 에서는 탐지 박스(IoU ≥ 0.5 수준으로 어긋남)를 자르므로 정답 박스에만 맞춘 분류기는 불리하다.
  - AdamW lr 1e-3, weight decay 1e-4, batch 512, 선형 워밍업(최대 500 step) 후 코사인 감소, 최대 15 epoch,
    val top-1 이 patience(3) epoch 동안 오르지 않으면 종료. AMP(fp16, CUDA 에서만). seed 42, cuDNN 결정적.
    (선행 학습 설정은 저장소에 남아 있지 않아 같게 맞출 수 없음 → 위 값을 고정하고 기록한다.)
  - 데이터 읽기: 저장 순서가 이미 무작위이므로 epoch 마다 '청크 순서'와 '청크 안 순서'만 섞고 연속 구간을 읽는다
    (memmap 무작위 접근 없이 순차 읽기 → 디스크 I/O 가 병목이 되지 않게). 다음 청크는 스레드로 미리 읽는다.
검증: 가운데 64×64 (= 추론 입력과 같은 자르기), top-1 / top-5 / <UNK> 정답 제외 정확도, 유형별 정확도.
출력
  outputs/recognizer/<name>/best_model.pt (state_dict — load_cnn·eval_e2e --cnn 으로 바로 읽힘), last_model.pt,
  outputs/recognizer/<name>/meta/ (label_map.json 복사 → eval_e2e --label-meta)
  reports/train/<name>/history.csv, run_meta.json, summary.md

실행 (학습 서버)
  python scripts/train_cnn.py --name smoke --epochs 1 --limit-train 50000      # 동작 확인
  python scripts/train_cnn.py --name cnn_v1                                     # 본 학습
  python scripts/train_cnn.py --name cnn_v1 --eval-only val                     # 저장된 best 로 다시 평가
  python scripts/train_cnn.py --name cnn_v1 --eval-only test                    # (모델 확정 후 1회) GT 박스 분류 정확도
  python scripts/train_cnn.py --name cnn_v1 --eval-only test --per-page         # (10-29) 같은 평가의 쪽별 분해 → posthoc §7 CI
  python scripts/eval_e2e.py --cnn outputs/recognizer/cnn_v1/best_model.pt --label-meta outputs/recognizer/cnn_v1/meta --name e2e_test_cnn
비용 (추정, 검증 필요): 64×64 한 장 순전파 약 0.04 GFLOP → 250만 장 × 3(순·역전파) ≈ 0.3 PFLOP/epoch, 4070 Ti 에서 수 분/epoch.
메모리: GPU 는 batch 512 × (1×72×72) 입력 + 모델 6~10MB 수준, RAM 은 청크 2개(기본 65,536 × 5,184 B ≈ 340MB 씩).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import PROJECT_ROOT, load_config, resolve_device, set_seed  # noqa: E402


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


def torch_info() -> dict:
    import torch
    return {"torch": torch.__version__, "cuda_build": torch.version.cuda, "cuda_available": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}


class Split:
    """data/crops/<분할> 을 memmap 으로 연다. 크롭 실패(y = −1)는 읽을 때 걸러낸다."""

    def __init__(self, d: Path, limit: int = 0):
        self.x = np.load(d / "x.npy", mmap_mode="r")
        self.y = np.load(d / "y.npy")
        self.page = np.load(d / "page.npy")
        self.n = len(self.y) if not limit else min(limit, len(self.y))
        fmt = {}
        pc = d / "pages.csv"
        if pc.exists():
            with open(pc, encoding="utf-8-sig") as f:
                fmt = {int(r["page_idx"]): r["format"] for r in csv.DictReader(f)}
        self.formats = sorted(set(fmt.values())) or ["?"]
        self.fmt_code = np.zeros(max(fmt, default=0) + 1, np.int64)      # 쪽 번호 → 유형 번호
        for k, v in fmt.items():
            self.fmt_code[k] = self.formats.index(v)

    def read(self, s: int, e: int):
        xs, ys = np.ascontiguousarray(self.x[s:e]), self.y[s:e]
        m = ys >= 0
        return xs[m], ys[m], self.page[s:e][m]


def chunks(n: int, size: int):
    return [(s, min(n, s + size)) for s in range(0, n, size)]


def train_batches(split: Split, chunk: int, batch: int, rng: np.random.Generator):
    """epoch 하나의 (x uint8 (B,S,S), y) 배치. 다음 청크는 스레드로 미리 읽는다 (numpy 복사는 GIL 을 놓음)."""
    cs = chunks(split.n, chunk)
    order = [cs[i] for i in rng.permutation(len(cs))]
    with ThreadPoolExecutor(1) as ex:
        fut = ex.submit(split.read, *order[0]) if order else None
        for k in range(len(order)):
            xs, ys, _ = fut.result()
            if k + 1 < len(order):
                fut = ex.submit(split.read, *order[k + 1])
            p = rng.permutation(len(ys))
            for b in range(0, len(p), batch):
                idx = p[b:b + batch]
                yield xs[idx], ys[idx]


def evaluate(model, split: Split, device: str, batch: int = 1024, chunk: int = 65536, amp: bool = False,
             per_page: bool = False) -> dict:
    """정답 박스 분류 정확도. per_page=True 면 쪽별 (글자 수, top-1 오류, 통일 규칙 오류) 배열도 돌려준다.

    통일 규칙 오류 = 정답이 <UNK> 이거나 top-1 ≠ 정답 (E2E·CRNN 평가와 같은 '예측 <UNK> 는 항상 오류' 규칙;
    top-1 지표는 정답 <UNK> 를 <UNK> 로 맞히면 정답으로 센다). 추가 비용 O(N) (bincount).
    """
    import torch
    import torch.nn.functional as F
    from src.recognize import center, normalize
    model.eval()
    n = c1 = c5 = n_known = c1_known = 0
    loss_sum = 0.0
    nf = len(split.formats)
    f_n, f_c = np.zeros(nf, np.int64), np.zeros(nf, np.int64)
    npg = int(split.page.max()) + 1 if len(split.page) else 0
    p_n, p_e1, p_eu = (np.zeros(npg, np.int64) for _ in range(3))
    with torch.no_grad():
        for s, e in chunks(split.n, chunk):
            xs, ys, pg = split.read(s, e)
            for b in range(0, len(ys), batch):
                xb = torch.from_numpy(center(xs[b:b + batch])).to(device).float().unsqueeze(1)
                yb = torch.from_numpy(ys[b:b + batch].astype(np.int64)).to(device)
                with autocast(amp):
                    logits = model(normalize(xb))
                logits = logits.float()
                loss_sum += F.cross_entropy(logits, yb, reduction="sum").item()
                k = min(5, logits.shape[1])
                top = logits.topk(k, dim=1).indices
                hit1 = (top[:, 0] == yb)
                hit5 = (top == yb[:, None]).any(1)
                known = yb != 0
                n += len(yb)
                c1 += hit1.sum().item()
                c5 += hit5.sum().item()
                n_known += known.sum().item()
                c1_known += (hit1 & known).sum().item()
                fc = split.fmt_code[np.clip(pg[b:b + batch], 0, len(split.fmt_code) - 1)]
                f_n += np.bincount(fc, minlength=nf)
                f_c += np.bincount(fc, weights=hit1.cpu().numpy(), minlength=nf).astype(np.int64)
                if per_page:
                    pb, h1, kn = pg[b:b + batch], hit1.cpu().numpy(), known.cpu().numpy()
                    p_n += np.bincount(pb, minlength=npg)
                    p_e1 += np.bincount(pb, weights=~h1, minlength=npg).astype(np.int64)
                    p_eu += np.bincount(pb, weights=~(h1 & kn), minlength=npg).astype(np.int64)
    return {"n": n, "loss": loss_sum / max(1, n), "top1": c1 / max(1, n), "top5": c5 / max(1, n),
            "top1_known": c1_known / max(1, n_known), "unk_label_rate": 1 - n_known / max(1, n),
            "by_format": {f: {"n": int(f_n[i]), "top1": float(f_c[i] / max(1, f_n[i]))}
                          for i, f in enumerate(split.formats) if f_n[i]},
            **({"per_page": {"n": p_n, "err_top1": p_e1, "err_unified": p_eu}} if per_page else {})}


def autocast(amp: bool):
    import torch
    return torch.autocast("cuda", dtype=torch.float16) if amp else torch.autocast("cpu", enabled=False)


def write_per_page(pp: dict, d: Path, rep: Path, subset: str, m: dict, w: Path) -> None:
    """쪽별 정답 박스 오류 → reports/train/<name>/eval_<분할>_per_page.csv (+ 같은 이름 .json 메타).

    같은 가중치·같은 크롭의 재평가라 모델 선택에 쓰이지 않는다(test 1회 원칙의 '선택' 에 해당하지 않음).
    기존 eval_<분할>.json 이 있으면 top-1 이 같은지 점검해 기록한다 (AMP·cuDNN 결정성 확인).
    """
    with open(d / "pages.csv", encoding="utf-8-sig") as f:
        pages = list(csv.DictReader(f))
    out = rep / f"eval_{subset}_per_page.csv"
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.writer(f)
        wr.writerow(["page_idx", "json_file", "stem", "work", "format", "res_group", "in_main", "n_chars_label",
                     "n", "err_top1", "err_unified"])
        for r in pages:
            q = int(r["page_idx"])
            n = int(pp["n"][q]) if q < len(pp["n"]) else 0
            wr.writerow([q, r["json_file"], r["stem"], r["work"], r["format"], r["res_group"], r["in_main"], r["n_chars"], n,
                         int(pp["err_top1"][q]) if n else 0, int(pp["err_unified"][q]) if n else 0])
    tot = {k: int(v.sum()) for k, v in pp.items()}
    chk = {"n": tot["n"], "top1_rerun": 1 - tot["err_top1"] / max(1, tot["n"]),
           "unified_err_rerun": tot["err_unified"] / max(1, tot["n"])}
    prev = rep / f"eval_{subset}.json"
    if prev.exists():
        pm = json.loads(prev.read_text(encoding="utf-8"))["metrics"]
        chk.update(top1_saved=pm["top1"], n_saved=pm["n"], top1_abs_diff=abs(pm["top1"] - chk["top1_rerun"]),
                   same=(pm["n"] == chk["n"] and abs(pm["top1"] - chk["top1_rerun"]) < 1e-6))
    meta = {"subset": subset, "weights": str(w), "weights_sha1": sha1(w), "check": chk, "metrics_rerun": m,
            "git": git_info(), "data_manifest_sha1": sha1(d.parent / "manifest.json"),
            "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    out.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(chk, ensure_ascii=False, indent=2))
    print(f"저장: {out}" + ("" if chk.get("same", True) else "  [주의] 저장된 eval json 과 top-1 이 다릅니다 — 원인 확인 필요"))


def main() -> None:
    from src.common import safe_console
    safe_console()
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default=None)
    ap.add_argument("--data", default=str(PROJECT_ROOT / "data" / "crops"))
    ap.add_argument("--name", default="cnn_v1")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--scale-jitter", type=float, default=0.08)
    ap.add_argument("--shift-px", type=float, default=3.0)
    ap.add_argument("--photo", type=float, default=0.15)
    ap.add_argument("--chunk", type=int, default=65536)
    ap.add_argument("--limit-train", type=int, default=0)
    ap.add_argument("--limit-val", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--allow-cpu", action="store_true")
    ap.add_argument("--eval-only", default=None, choices=("val", "test"))
    ap.add_argument("--per-page", action="store_true",
                    help="--eval-only 와 함께: 쪽별 오류를 eval_<분할>_per_page.csv 로 저장 (기존 eval_<분할>.json 은 덮어쓰지 않고 일치만 점검)")
    ap.add_argument("--weights", default=None, help="--eval-only 에 쓸 state_dict (기본: outputs/recognizer/<name>/best_model.pt)")
    ap.add_argument("--out-root", default=str(PROJECT_ROOT / "outputs" / "recognizer"))
    ap.add_argument("--reports-root", default=str(PROJECT_ROOT / "reports" / "train"))
    args = ap.parse_args()

    import torch
    import torch.nn.functional as F
    from src.recognize import CNNClassifier, LabelMap, jitter_batch, normalize

    cfg = load_config(args.env)
    rc, seed = cfg["recognizer"], cfg["project"]["seed"]
    set_seed(seed, deterministic=True)
    device = args.device or resolve_device(cfg["project"].get("device", "auto"))
    if device == "cpu" and not args.allow_cpu:
        sys.exit("[중단] GPU 를 찾지 못했습니다 (torch.cuda.is_available() False). CPU 로 하려면 --allow-cpu")
    amp = device == "cuda" and not args.no_amp
    data = Path(args.data)
    labels = LabelMap.load(data / "meta")
    out, rep = Path(args.out_root) / args.name, Path(args.reports_root) / args.name
    out.mkdir(parents=True, exist_ok=True)
    rep.mkdir(parents=True, exist_ok=True)
    print(f"장치 {device} (AMP {amp}) / 클래스 {len(labels):,} / {torch_info()}")

    model = CNNClassifier(len(labels), in_channels=rc["in_channels"], dropout=rc["dropout"]).to(device)

    if args.eval_only:
        w = Path(args.weights) if args.weights else out / "best_model.pt"
        model.load_state_dict(torch.load(str(w), map_location=device, weights_only=True), strict=True)
        sp = Split(data / args.eval_only, args.limit_val)
        if args.eval_only == "test":
            print("주의: test 는 모델 확정 후 1회만 (로그에 기록)")
        m = evaluate(model, sp, device, amp=amp, per_page=args.per_page)
        if args.per_page:
            write_per_page(m.pop("per_page"), data / args.eval_only, rep, args.eval_only, m, w)
            return
        rec = {"subset": args.eval_only, "weights": str(w), "weights_sha1": sha1(w), "metrics": m, "git": git_info(),
               "data_manifest_sha1": sha1(data / "manifest.json"), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        (rep / f"eval_{args.eval_only}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(m, ensure_ascii=False, indent=2))
        return

    tr, va = Split(data / "train", args.limit_train), Split(data / "val", args.limit_val)
    n_tr = int((tr.y[:tr.n] >= 0).sum())
    steps_per_epoch = math.ceil(n_tr / args.batch)
    total = steps_per_epoch * args.epochs
    warm = min(500, max(1, total // 10))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, total - warm)))))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    gen = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    print(f"train {n_tr:,}자 (epoch 당 {steps_per_epoch:,} step) / val {va.n:,}자 / 최대 {args.epochs} epoch")

    meta = {"argv": sys.argv, "args": vars(args), "seed": seed, "recognizer_cfg": rc, "n_classes": len(labels),
            "n_train": n_tr, "n_val": va.n, "device": device, "amp": amp, "torch": torch_info(), "git": git_info(),
            "data_manifest_sha1": sha1(data / "manifest.json"), "label_map_sha1": sha1(data / "meta" / "label_map.json"),
            "optimizer": "AdamW", "schedule": f"linear warmup {warm} steps + cosine to 0 over {total} steps"}
    hist, best, best_ep, bad, t0 = [], -1.0, 0, 0, time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        t1, loss_sum, seen, correct = time.time(), 0.0, 0, 0
        for step, (xb, yb) in enumerate(train_batches(tr, args.chunk, args.batch, rng), 1):
            x = torch.from_numpy(xb).to(device, non_blocking=True).float().unsqueeze(1)
            y = torch.from_numpy(yb.astype(np.int64)).to(device, non_blocking=True)
            x = normalize(jitter_batch(x, scale=args.scale_jitter, shift_px=args.shift_px, photo=args.photo,
                                       generator=gen), rc["norm_mean"], rc["norm_std"])
            with autocast(amp):
                logits = model(x)
                loss = F.cross_entropy(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss_sum += loss.item() * len(y)
            seen += len(y)
            correct += (logits.argmax(1) == y).sum().item()
            if step % 1000 == 0:
                print(f"  ep {ep} step {step}/{steps_per_epoch} loss {loss_sum / seen:.4f} acc {correct / seen:.4f} "
                      f"lr {sched.get_last_lr()[0]:.2e} ({time.time() - t1:.0f}s)", flush=True)
        v = evaluate(model, va, device, amp=amp)
        row = {"epoch": ep, "train_loss": loss_sum / max(1, seen), "train_top1_aug": correct / max(1, seen),
               "val_loss": v["loss"], "val_top1": v["top1"], "val_top5": v["top5"], "val_top1_known": v["top1_known"],
               "lr_end": sched.get_last_lr()[0], "seconds": round(time.time() - t1)}
        row.update({f"val_top1_{f}": d["top1"] for f, d in v["by_format"].items()})
        hist.append(row)
        print(f"epoch {ep}: " + " ".join(f"{k} {val:.4f}" if isinstance(val, float) else f"{k} {val}"
                                         for k, val in row.items() if k != "epoch"),
              flush=True)
        torch.save(model.state_dict(), out / "last_model.pt")
        if v["top1"] > best:
            best, best_ep, bad, best_v = v["top1"], ep, 0, v
            torch.save(model.state_dict(), out / "best_model.pt")
        else:
            bad += 1
            if bad >= args.patience:
                print(f"조기 종료: {args.patience} epoch 동안 val top-1 개선 없음")
                break
        with open(rep / "history.csv", "w", newline="", encoding="utf-8-sig") as f:
            keys = list(dict.fromkeys(k for r in hist for k in r))
            w = csv.DictWriter(f, fieldnames=keys, restval="")
            w.writeheader()
            w.writerows(hist)

    shutil.copytree(data / "meta", out / "meta", dirs_exist_ok=True)
    meta.update(best_epoch=best_ep, best_val=best_v, epochs_run=len(hist), elapsed_s=round(time.time() - t0),
                best_model=str(out / "best_model.pt"), best_model_sha1=sha1(out / "best_model.pt"))
    (rep / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    L = [f"# CNN 재학습 {args.name} (train_cnn.py)", "",
         f"- 클래스 {len(labels):,} / train {n_tr:,}자 / val {va.n:,}자 / {device} AMP {amp} / {meta['elapsed_s']}초",
         f"- best epoch {best_ep} / {len(hist)}: val top-1 {best_v['top1']:.4f}, top-5 {best_v['top5']:.4f}, "
         f"<UNK> 정답 제외 top-1 {best_v['top1_known']:.4f} (val 의 <UNK> 정답 비율 {best_v['unk_label_rate']:.4f})",
         "- 유형별 val top-1: " + ", ".join(f"{f} {d['top1']:.4f} (n={d['n']:,})" for f, d in best_v["by_format"].items()),
         "- 주의: 정답 박스 크롭 기준 분류 정확도다. E2E CER 은 eval_e2e --cnn 으로 따로 잰다.", "",
         "| epoch | train loss | val loss | val top-1 | val top-5 | 초 |", "|---:|---:|---:|---:|---:|---:|"]
    L += [f"| {r['epoch']} | {r['train_loss']:.4f} | {r['val_loss']:.4f} | {r['val_top1']:.4f} | {r['val_top5']:.4f} | "
          f"{r['seconds']} |" for r in hist]
    (rep / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L) + f"\n\n가중치: {out / 'best_model.pt'}\n어휘: {out / 'meta'}\n기록: {rep}")


if __name__ == "__main__":
    main()
