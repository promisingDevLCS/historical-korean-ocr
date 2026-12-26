"""RQ2 CRNN+CTC 학습 — data/lines (build_line_dataset) 의 정답 라인으로 학습, val 라인 CER 로 조기 종료.

학습 설정 (고정·기록)
  AdamW lr 1e-3, weight decay 1e-4, 선형 워밍업(최대 500 step) + 코사인 감소, 최대 12 epoch, patience 3 (val CER), batch 32 라인,
  기울기 노름 5 로 자름, AMP(CNN·LSTM fp16, CTC 손실은 float32), seed 42.
  배치는 높이가 비슷한 라인끼리 묶는다(정렬 후 묶음, epoch 마다 묶음 순서를 섞음) → 패딩 낭비 감소.
증강 (CPU, 작업자 프로세스): 박스 흔들기 — 가운데 폭을 ±10% 로 바꾸고 좌우 위치를 둘레 안에서 무작위, 위·아래를 둘레(8px) 안에서
  무작위로 자른 뒤 폭 48 로 다시 맞춤(라인 탐지 박스가 정답과 어긋나는 상황 모사) + 명암 ±15%. 반전 없음.
검증: 가운데(core) 크롭 → greedy 복호 → 라인 CER = Σ편집거리/Σ정답 글자 (글자 토큰 단위, 예측 <UNK> 는 치환).
출력: outputs/recognizer/<name>/{best_model.pt, last_model.pt, meta/, crnn_config.json}, reports/train/<name>/{history.csv, run_meta.json, summary.md}
실행 (학습 서버)
  python scripts/train_crnn.py --name crnn_smoke --epochs 1 --limit-train 5000 --limit-val 1000
  python scripts/train_crnn.py --name crnn_v1
  python scripts/train_crnn.py --name crnn_v1 --eval-only test        # (모델 확정 후 1회, build_line_dataset --subsets test 필요)
메모리: GPU 는 batch 32 × (1×Hmax×48) — Hmax 최대 1920 이라 첫 Conv 출력 32×64×1920×48×2B ≈ 0.4GB (fp16) 수준.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.common import PROJECT_ROOT, load_config, resolve_device, set_seed  # noqa: E402
from src.recognize.crnn import MARGIN, MAX_H, WIDTH  # noqa: E402

SW = WIDTH + 2 * MARGIN


class LineSet:
    """data/lines/<분할>. memmap 은 작업자 프로세스에서 처음 쓸 때 연다 (Windows spawn 대응)."""

    def __init__(self, d: Path, train: bool, limit: int = 0, scale: float = 0.1, photo: float = 0.15, seed: int = 42):
        self.d, self.train, self.scale, self.photo, self.seed = Path(d), train, scale, photo, seed
        self.index = np.load(self.d / "index.npy")
        self.y_flat = np.load(self.d / "y_flat.npy")
        self.y_off = np.load(self.d / "y_off.npy")
        if limit:
            self.index = self.index[:limit]
        self.rows = int(self.index[:, 0].max() + self.index[:, 1].max()) if len(self.index) else 0
        self._x = None
        self._rng = None

    def __len__(self):
        return len(self.index)

    def heights(self):
        return self.index[:, 1]

    def _arr(self):
        if self._x is None:
            n = (self.d / "x.bin").stat().st_size // SW
            self._x = np.memmap(self.d / "x.bin", dtype=np.uint8, mode="r", shape=(n, SW))
        return self._x

    def label(self, i):
        return self.y_flat[self.y_off[i]:self.y_off[i + 1]]

    def __getitem__(self, i):
        import cv2
        r0, h, _ = self.index[i]
        x = np.asarray(self._arr()[r0:r0 + h])
        if not self.train:
            return x[MARGIN:h - MARGIN, MARGIN:SW - MARGIN], self.label(i)
        if self._rng is None:
            import os
            self._rng = np.random.default_rng(self.seed + os.getpid())
        rng = self._rng
        wc = int(np.clip(round(WIDTH * rng.uniform(1 - self.scale, 1 + self.scale)), 8, SW))
        x0 = int(rng.integers(0, SW - wc + 1))
        t, b = int(rng.integers(0, 2 * MARGIN + 1)), int(rng.integers(0, 2 * MARGIN + 1))
        win = x[t:max(t + 4, h - b), x0:x0 + wc]
        H = int(min(MAX_H, max(4, round(win.shape[0] * WIDTH / wc))))
        out = cv2.resize(win, (WIDTH, H), interpolation=cv2.INTER_AREA if wc > WIDTH else cv2.INTER_LINEAR)
        if self.photo > 0:
            c, bb = rng.uniform(1 - self.photo, 1 + self.photo), rng.uniform(-self.photo, self.photo) * 64
            m = out.mean()
            out = np.clip((out.astype(np.float32) - m) * c + m + bb, 0, 255).astype(np.uint8)
        return out, self.label(i)


def batches(heights, bs, rng):
    order = np.argsort(heights, kind="stable")
    bl = [order[s:s + bs] for s in range(0, len(order), bs)]
    return [bl[i].tolist() for i in rng.permutation(len(bl))]


def collate(items):
    import torch
    from src.recognize.crnn import to_batch
    x, lens = to_batch([it[0] for it in items])
    tg = [torch.as_tensor(it[1], dtype=torch.long) for it in items]
    return x, torch.as_tensor(lens), torch.cat(tg), torch.as_tensor([len(t) for t in tg])


def evaluate(model, ds, device, labels, bs=32, amp=False):
    import torch
    import torch.nn.functional as F
    from src.evaluate.text import edit_counts
    from src.recognize.crnn import greedy_decode
    model.eval()
    err = ref = loss_sum = 0.0
    n = 0
    order = np.argsort(ds.heights())
    with torch.no_grad():
        for s in range(0, len(order), bs):
            items = [ds[int(i)] for i in order[s:s + bs]]
            x, lens, tg, tl = collate(items)
            with autocast(amp):
                logits = model(x.to(device))
            lp = F.log_softmax(logits.float(), 2)
            loss_sum += F.ctc_loss(lp, tg, lens, tl, blank=model.blank, reduction="sum", zero_infinity=True).item()
            for (img, y), d in zip(items, greedy_decode(lp, lens.tolist(), model.blank)):
                e = edit_counts([labels.decode(int(k)) for k in y], [labels.decode(int(k)) for k in d])
                err += e.sub + e.dele + e.ins
                ref += len(y)
            n += len(items)
    return {"cer": err / max(1, ref), "loss": loss_sum / max(1, n), "n_lines": n, "n_ref": int(ref)}


def autocast(amp):
    import torch
    return torch.autocast("cuda", dtype=torch.float16) if amp else torch.autocast("cpu", enabled=False)


def main() -> None:
    from build_crop_dataset import git_info, sha1
    from src.common import safe_console
    safe_console()
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default=None)
    ap.add_argument("--data", default=str(PROJECT_ROOT / "data" / "lines"))
    ap.add_argument("--label-meta", default=str(PROJECT_ROOT / "data" / "crops" / "meta"))
    ap.add_argument("--name", default="crnn_v1")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--width-mult", type=float, default=1.0)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit-train", type=int, default=0)
    ap.add_argument("--limit-val", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--allow-cpu", action="store_true")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--eval-only", default=None, choices=("val", "test"))
    ap.add_argument("--out-root", default=str(PROJECT_ROOT / "outputs" / "recognizer"))
    ap.add_argument("--reports-root", default=str(PROJECT_ROOT / "reports" / "train"))
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    import torch
    import torch.nn.functional as F
    from src.recognize import LabelMap
    from src.recognize.crnn import CRNN

    cfg = load_config(args.env)
    # seed = cfg["project"]["seed"]
    seed = args.seed if args.seed is not None else cfg["project"]["seed"]
    set_seed(seed, deterministic=False)       # CTC·LSTM 의 cuDNN 결정적 구현 제약 → 시드만 고정 (기록)
    device = args.device or resolve_device(cfg["project"].get("device", "auto"))
    if device == "cpu" and not args.allow_cpu:
        sys.exit("[중단] GPU 를 찾지 못했습니다. CPU 로 하려면 --allow-cpu")
    amp = device == "cuda" and not args.no_amp
    labels = LabelMap.load(args.label_meta)
    out, rep = Path(args.out_root) / args.name, Path(args.reports_root) / args.name
    out.mkdir(parents=True, exist_ok=True)
    rep.mkdir(parents=True, exist_ok=True)
    conf = {"num_classes": len(labels), "width_mult": args.width_mult, "hidden": args.hidden, "width": WIDTH,
            "margin": MARGIN, "max_h": MAX_H}
    model = CRNN(len(labels), args.width_mult, args.hidden).to(device)

    if args.eval_only:
        conf = json.loads((out / "crnn_config.json").read_text(encoding="utf-8"))
        model = CRNN(conf["num_classes"], conf["width_mult"], conf["hidden"]).to(device)
        model.load_state_dict(torch.load(str(out / "best_model.pt"), map_location=device, weights_only=True))
        m = evaluate(model, LineSet(Path(args.data) / args.eval_only, False, args.limit_val), device, labels, amp=amp)
        rec = {"subset": args.eval_only, "metrics": m, "weights_sha1": sha1(out / "best_model.pt"), "git": git_info(),
               "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        (rep / f"eval_{args.eval_only}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(m, ensure_ascii=False, indent=2))
        return

    tr = LineSet(Path(args.data) / "train", True, args.limit_train, seed=seed)
    va = LineSet(Path(args.data) / "val", False, args.limit_val)
    rng = np.random.default_rng(seed)
    steps = math.ceil(len(tr) / args.batch)
    total = steps * args.epochs
    warm = min(500, max(1, total // 10))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, total - warm)))))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    print(f"장치 {device} (AMP {amp}) / 클래스 {len(labels):,} / train {len(tr):,}라인 / val {len(va):,}라인 / "
          f"파라미터 {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    meta = {"argv": sys.argv, "args": vars(args), "seed": seed, "config": conf, "n_train": len(tr), "n_val": len(va),
            "device": device, "amp": amp, "git": git_info(), "data_manifest_sha1": sha1(Path(args.data) / "manifest.json"),
            "label_map_sha1": sha1(Path(args.label_meta) / "label_map.json"),
            "schedule": f"AdamW, warmup {warm} + cosine over {total} steps, clip 5"}
    (out / "crnn_config.json").write_text(json.dumps(conf, indent=2), encoding="utf-8")
    hist, best, best_ep, bad, t0, best_v = [], float("inf"), 0, 0, time.time(), None
    for ep in range(1, args.epochs + 1):
        model.train()
        loader = torch.utils.data.DataLoader(tr, batch_sampler=batches(tr.heights(), args.batch, rng),
                                             collate_fn=collate, num_workers=args.workers,
                                             persistent_workers=False)
        t1, ls, nb = time.time(), 0.0, 0
        for step, (x, lens, tg, tl) in enumerate(loader, 1):
            with autocast(amp):
                logits = model(x.to(device, non_blocking=True))
            lp = F.log_softmax(logits.float(), 2)
            loss = F.ctc_loss(lp, tg, lens, tl, blank=model.blank, reduction="mean", zero_infinity=True)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            ls += loss.item()
            nb += 1
            if step % 500 == 0:
                print(f"  ep {ep} step {step}/{steps} loss {ls / nb:.4f} lr {sched.get_last_lr()[0]:.2e} "
                      f"({time.time() - t1:.0f}s)", flush=True)
        v = evaluate(model, va, device, labels, amp=amp)
        row = {"epoch": ep, "train_loss": ls / max(1, nb), "val_loss": v["loss"], "val_cer": v["cer"],
               "lr_end": sched.get_last_lr()[0], "seconds": round(time.time() - t1)}
        hist.append(row)
        print(f"epoch {ep}: train_loss {row['train_loss']:.4f} val_loss {v['loss']:.4f} val_CER {v['cer']:.4f} "
              f"({row['seconds']}s)", flush=True)
        torch.save(model.state_dict(), out / "last_model.pt")
        if v["cer"] < best:
            best, best_ep, bad, best_v = v["cer"], ep, 0, v
            torch.save(model.state_dict(), out / "best_model.pt")
        else:
            bad += 1
        with open(rep / "history.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(hist[0]))
            w.writeheader()
            w.writerows(hist)
        if bad >= args.patience:
            print(f"조기 종료: {args.patience} epoch 동안 val CER 개선 없음")
            break
    shutil.copytree(Path(args.label_meta), out / "meta", dirs_exist_ok=True)
    meta.update(best_epoch=best_ep, best_val=best_v, epochs_run=len(hist), elapsed_s=round(time.time() - t0),
                best_model_sha1=sha1(out / "best_model.pt"))
    (rep / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    L = [f"# CRNN+CTC 학습 {args.name} (train_crnn.py)", "",
         f"- train {len(tr):,}라인 / val {len(va):,}라인 / {device} AMP {amp} / {meta['elapsed_s']}초",
         f"- best epoch {best_ep}/{len(hist)}: val 라인 CER **{best_v['cer']:.4f}** (정답 라인 크롭, greedy, 글자 토큰 {best_v['n_ref']:,})",
         "- 주의: 정답 라인 기준 인식 CER 이다. 라인 탐지·라인 순서를 포함한 E2E 는 eval_rq2.py.", "",
         "| epoch | train loss | val loss | val CER | 초 |", "|---:|---:|---:|---:|---:|"]
    L += [f"| {r['epoch']} | {r['train_loss']:.4f} | {r['val_loss']:.4f} | {r['val_cer']:.4f} | {r['seconds']} |" for r in hist]
    (rep / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
