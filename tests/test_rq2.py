"""RQ2 종단 시험 (합성): 라인 데이터셋 → CRNN 학습(CPU, 축소 모델) → eval_rq2 (val·test). 탐지 캐시 = 정답 글자·라인 박스."""
import csv
import json

import numpy as np

from test_crop_pipeline import _make_dataset, _run


def _cache_with_lines(labels, cache):
    from src.data import line_boxes, parse_page
    cache.mkdir()
    for jf in labels.glob("*.json"):
        rec = parse_page(jf)
        b = np.array([c.xyxy for c in rec.chars], float) / 2
        lb = np.array([(g.x1, g.y1, g.x2, g.y2) for g in line_boxes(rec)], float) / 2
        np.savez_compressed(cache / f"{jf.stem}.npz", char=b, char_conf=np.ones(len(b)), line=lb,
                            line_conf=np.ones(len(lb)), img_hw=np.array([400, 300]))


def test_crnn_ctc_learns_lines():
    import torch
    import torch.nn.functional as F
    from src.recognize.crnn import CRNN, greedy_decode, to_batch
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    pats = {k: (rng.random((6, 6)) > 0.5).astype(np.uint8) * 200 for k in range(4)}

    def make(seq):
        im = np.full((48 * len(seq), 48), 235, np.uint8)
        for t, k in enumerate(seq):
            im[48 * t + 6:48 * t + 42, 6:42] = 255 - np.kron(pats[k], np.ones((6, 6), np.uint8))
        return im
    seqs = [list(rng.integers(0, 4, rng.integers(2, 6))) for _ in range(32)]
    model = CRNN(4, width_mult=0.25, hidden=32)
    opt = torch.optim.Adam(model.parameters(), 3e-3)
    # CTC 는 처음에 blank 만 내는 정체 구간(약 300 step, 장비·부동소수 순서에 따라 다름)을 지난 뒤 학습된다.
    # 고정 step 수 대신 50 step 마다 확인하고 최대 1,500 step 까지 기다린다 (10-27 노트북: 320 step 에서 0.25 로 실패).
    x_all, lens_all = to_batch([make(s) for s in seqs])
    tg, tl = torch.cat([torch.tensor(s) for s in seqs]), torch.tensor([len(s) for s in seqs])
    acc = 0.0
    for step in range(1, 1501):
        model.train()
        lp = F.log_softmax(model(x_all), 2)
        loss = F.ctc_loss(lp, tg, torch.tensor(lens_all), tl, blank=model.blank, zero_infinity=True)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 50 == 0:
            model.eval()
            with torch.no_grad():
                dec = greedy_decode(model(x_all[:16]), lens_all[:16], model.blank)
            acc = np.mean([d == [int(v) for v in s] for d, s in zip(dec, seqs[:16])])
            if acc > 0.8:
                break
    assert acc > 0.8, (acc, step)


def test_rq2_end_to_end(tmp_path):
    labels = _make_dataset(tmp_path)
    common = ["--env", "local", "--split", tmp_path / "split.csv", "--raw-labels", labels, "--data-root", tmp_path / "yolo"]
    crops, models = tmp_path / "crops", tmp_path / "models"
    _run("scripts/build_crop_dataset.py", *common, "--min-count", 5, "--workers", 2, "--out", crops, "--reports", tmp_path / "rc",
         "--frac-train", 1, "--frac-val", 0.5)
    _run("scripts/train_cnn.py", "--env", "local", "--data", crops, "--name", "cnn_v1", "--out-root", models,
         "--reports-root", tmp_path / "rt", "--device", "cpu", "--allow-cpu", "--epochs", 2, "--batch", 32, "--chunk", 100)
    lines = tmp_path / "lines"
    out = _run("scripts/build_line_dataset.py", *common, "--label-meta", crops / "meta", "--out", lines,
               "--reports", tmp_path / "rl", "--frac-train", 1, "--frac-val", 0.5, "--workers", 2)
    assert "저장 라인" in out
    idx = np.load(lines / "train" / "index.npy")
    assert len(idx) == 16 * 3 and (np.load(lines / "train" / "y_off.npy")[-1] == 16 * 15)
    with open(lines / "val" / "pages.csv", encoding="utf-8-sig") as f:
        lv = {r["json_file"] for r in csv.DictReader(f)}
    with open(crops / "val" / "pages.csv", encoding="utf-8-sig") as f:
        cv = {r["json_file"] for r in csv.DictReader(f)}
    assert lv == cv                                     # CNN·CRNN 조기 종료 쪽이 같다 → eval 에서 함께 제외
    _run("scripts/train_crnn.py", "--env", "local", "--data", lines, "--label-meta", crops / "meta", "--name", "crnn_v1",
         "--out-root", models, "--reports-root", tmp_path / "rt", "--device", "cpu", "--allow-cpu", "--epochs", 2,
         "--batch", 8, "--workers", 0, "--width-mult", 0.25, "--hidden", 32)
    meta = json.loads((tmp_path / "rt" / "crnn_v1" / "run_meta.json").read_text(encoding="utf-8"))
    assert 0 <= meta["best_val"]["cer"] and meta["epochs_run"] >= 1
    cache = tmp_path / "det"
    _cache_with_lines(labels, cache)
    ev = ["--env", "local", "--split", tmp_path / "split.csv", "--raw-labels", labels, "--data-root", tmp_path / "yolo",
          "--cnn", models / "cnn_v1" / "best_model.pt", "--cnn-meta", models / "cnn_v1" / "meta",
          "--crnn-dir", models / "crnn_v1", "--det-cache", cache, "--device", "cpu", "--B", 100,
          "--reports-root", tmp_path / "rq2"]
    out = _run("scripts/eval_rq2.py", *ev, "--subset", "val", "--frac", 1, "--exclude-pages", crops / "val" / "pages.csv")
    assert "RQ2 E2E" in out
    # 표 머리글의 '−'(U+2212)는 Windows 파이프(cp949)에서 '?' 로 바뀌므로 콘솔이 아니라 UTF-8 요약 파일로 확인한다
    assert "C_S0 − L" in (tmp_path / "rq2" / "rq2_val" / "summary.md").read_text(encoding="utf-8")
    rows = list(csv.DictReader(open(tmp_path / "rq2" / "rq2_val" / "per_page.csv", encoding="utf-8-sig")))
    assert len(rows) == 4 - len(cv) and not ({r["name"] + ".json" for r in rows} & cv)
    for r in rows:   # 탐지 라인 = 정답 라인 → L 과 LG 의 라인 재현율 1, 순서도 같음
        assert int(r["lineDet_tp"]) == int(r["n_gt_lines"]) == 3
        assert r["L_page_errors"] == r["LG_page_errors"]
    _run("scripts/eval_rq2.py", *ev, "--subset", "test")
