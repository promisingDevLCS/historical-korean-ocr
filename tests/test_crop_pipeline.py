"""build_crop_dataset → train_cnn → (eval_e2e 와 같은 추론 경로) 의 합성 데이터 종단 시험.

글자 클래스마다 고유한 무늬를 그린 쪽 이미지를 만들고, 라벨 좌표는 이미지의 2배 크기로 둔다
(라벨 크기 ≠ 이미지 크기일 때의 좌표 환산 확인). 무작위 순열 기록에서 그림·라벨 짝이 어긋나면
학습 정확도가 우연 수준(1/6)에 머물기 때문에, 높은 정확도 자체가 짝 정합성 검사가 된다.
"""
import csv
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
CHARS = ["가", "나", "ᄀᆞ", "다", "라", "ᄂᆞᆫ"]
RARE = "희"


def _templates(seed=0):
    rng = np.random.default_rng(seed)
    return {ch: (rng.random((6, 6)) > 0.5).astype(np.uint8) * 200 for ch in CHARS + [RARE]}


def _make_dataset(tmp: Path, n_pages=24):
    T = _templates()
    rng = np.random.default_rng(1)
    rows, labels = [], tmp / "labels"
    labels.mkdir()
    for p in range(n_pages):
        split = "train" if p < 16 else ("val" if p < 20 else "test")
        name = f"img_{p:05d}"
        img = np.full((400, 300, 3), 235, np.uint8) + rng.integers(0, 15, (400, 300, 3), dtype=np.uint8)
        anns = []
        for col in range(3):
            for row in range(5):
                ch = RARE if (p == 0 and col == 0 and row == 0) else CHARS[rng.integers(len(CHARS))]
                w, h = int(rng.integers(30, 45)), int(rng.integers(30, 45))
                x, y = 230 - col * 95 + int(rng.integers(0, 10)), 15 + row * 75 + int(rng.integers(0, 10))
                glyph = cv2.resize(T[ch], (w, h), interpolation=cv2.INTER_NEAREST)
                img[y:y + h, x:x + w] = (255 - glyph)[..., None]
                anns.append({"Bbox": [2 * x, 2 * y, 2 * w, 2 * h, col, row], "annotate": ch})
        d = tmp / "yolo" / "char" / "images" / split
        d.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(d / f"{name}.png"), img)
        meta = {"Image_filename": f"필사본_001_합성{p}_{p:03d}", "Image_width": 600, "Image_height": 800,
                "Publication_format": "필사본", "Publication_name": f"합성{p % 4}", "Text_Coord": anns}
        (labels / f"{name}.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        rows.append({"stem": meta["Image_filename"], "json_file": f"{name}.json", "format": "필사본",
                     "work": f"합성{p % 4}", "res_group": "high", "split": split, "in_main": 1})
    with open(tmp / "split.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return labels


def _run(*args):
    r = subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return r.stdout


def test_build_train_and_inference_path(tmp_path):
    pytest.importorskip("torch")
    labels = _make_dataset(tmp_path)
    crops, rep = tmp_path / "crops", tmp_path / "rep"
    common = ["--env", "local", "--split", tmp_path / "split.csv", "--raw-labels", labels,
              "--data-root", tmp_path / "yolo", "--out", crops, "--reports", rep, "--min-count", 5, "--workers", 2]

    out = _run("scripts/build_crop_dataset.py", *common, "--frac-train", 1, "--frac-val", 1, "--dry-run")
    assert "dry-run" in out and not crops.exists()
    _run("scripts/build_crop_dataset.py", *common, "--frac-train", 1, "--frac-val", 1)

    x = np.load(crops / "train" / "x.npy", mmap_mode="r")
    y, pg = np.load(crops / "train" / "y.npy"), np.load(crops / "train" / "page.npy")
    assert x.shape == (16 * 15, 72, 72) and (y >= 0).all() and (pg >= 0).all()
    lm = json.loads((crops / "meta" / "label_map.json").read_text(encoding="utf-8"))
    assert lm["<UNK>"] == 0 and RARE not in lm and set(CHARS) <= set(lm)
    assert (y == 0).sum() == 1                                     # 희소 글자 1개 → <UNK>
    assert not (crops / "test").exists()                           # test 는 기본으로 만들지 않음
    man = json.loads((rep / "manifest.json").read_text(encoding="utf-8"))
    assert man["subsets"]["val"]["n"] == 4 * 15 and man["subsets"]["train"]["crop_fail"] == 0

    # 순열 기록 정합성: 같은 클래스 크롭끼리는 비슷하고 다른 클래스와는 다르다 (가운데 영역 평균 무늬)
    from src.recognize import center
    c = center(np.asarray(x)).astype(float)
    means = {k: c[y == k].mean(0) for k in set(y.tolist()) if k}
    for k, m in means.items():
        own = np.abs(c[y == k] - m).mean()
        other = min(np.abs(c[y == k] - means[j]).mean() for j in means if j != k)
        assert own < other

    out_root = tmp_path / "out"
    _run("scripts/train_cnn.py", "--env", "local", "--data", crops, "--name", "t", "--out-root", out_root,
         "--reports-root", rep, "--device", "cpu", "--allow-cpu", "--epochs", 8, "--batch", 32, "--chunk", 100,
         "--lr", 3e-3, "--patience", 8)
    meta = json.loads((rep / "t" / "run_meta.json").read_text(encoding="utf-8"))
    assert meta["best_val"]["top1"] > 0.9, meta["best_val"]
    assert (rep / "t" / "history.csv").exists() and (rep / "t" / "summary.md").exists()

    # eval_e2e 의 인식 경로 그대로: load_cnn + 원본 그레이에서 int 박스 크롭 → predict
    from src.data import parse_page
    from src.recognize import LabelMap, load_cnn, predict
    lmap = LabelMap.load(out_root / "t" / "meta")
    model = load_cnn(out_root / "t" / "best_model.pt", len(lmap))
    hit = tot = 0
    for p in range(16, 20):
        rec = parse_page(labels / f"img_{p:05d}.json")
        gray = cv2.cvtColor(cv2.imread(str(tmp_path / "yolo" / "char" / "images" / "val" / f"img_{p:05d}.png")),
                            cv2.COLOR_BGR2GRAY)
        crops_ = [gray[int(c.y / 2):int((c.y + c.h) / 2), int(c.x / 2):int((c.x + c.w) / 2)] for c in rec.chars]
        ids, _ = predict(model, crops_)
        hit += sum(lmap.decode(i) == c.text for i, c in zip(ids, rec.chars))
        tot += len(rec.chars)
    assert hit / tot > 0.9

    _run("scripts/train_cnn.py", "--env", "local", "--data", crops, "--name", "t", "--out-root", out_root,
         "--reports-root", rep, "--device", "cpu", "--allow-cpu", "--eval-only", "val")
    ev = json.loads((rep / "t" / "eval_val.json").read_text(encoding="utf-8"))
    assert abs(ev["metrics"]["top1"] - meta["best_val"]["top1"]) < 1e-9

    # (10-29) --per-page: 기존 eval json 은 그대로 두고, 쪽별 합 = 전체, 통일 규칙 오류 ≥ top-1 오류
    before = (rep / "t" / "eval_val.json").read_bytes()
    _run("scripts/train_cnn.py", "--env", "local", "--data", crops, "--name", "t", "--out-root", out_root,
         "--reports-root", rep, "--device", "cpu", "--allow-cpu", "--eval-only", "val", "--per-page")
    assert (rep / "t" / "eval_val.json").read_bytes() == before
    import csv as _csv
    with open(rep / "t" / "eval_val_per_page.csv", encoding="utf-8-sig") as f:
        pp = list(_csv.DictReader(f))
    assert len(pp) == 4 and all(int(r["n"]) == int(r["n_chars_label"]) == 15 for r in pp)
    e1, eu = sum(int(r["err_top1"]) for r in pp), sum(int(r["err_unified"]) for r in pp)
    assert abs((1 - e1 / 60) - ev["metrics"]["top1"]) < 1e-9 and eu >= e1
    chk = json.loads((rep / "t" / "eval_val_per_page.json").read_text(encoding="utf-8"))["check"]
    assert chk["same"] is True and chk["n"] == 60


def test_rerun_merges_manifest_guards_vocab_and_path(tmp_path):
    labels = _make_dataset(tmp_path)
    crops, rep = tmp_path / "crops", tmp_path / "rep"
    common = ["--env", "local", "--split", tmp_path / "split.csv", "--raw-labels", labels,
              "--data-root", tmp_path / "yolo", "--min-count", 5, "--workers", 2]
    _run("scripts/build_crop_dataset.py", *common, "--out", crops, "--reports", rep, "--frac-train", 1, "--frac-val", 1)
    _run("scripts/build_crop_dataset.py", *common, "--out", crops, "--reports", rep, "--subsets", "test")
    man = json.loads((rep / "manifest.json").read_text(encoding="utf-8"))
    assert set(man["subsets"]) == {"train", "val", "test"} and len(man["runs"]) == 2   # 앞 기록 유지
    assert man["subsets"]["test"]["n"] == 4 * 15
    assert "| train |" in (rep / "summary.md").read_text(encoding="utf-8")

    # 어휘가 달라지는 설정(min_count)으로 같은 폴더에 쓰면 멈춘다
    r = subprocess.run([sys.executable, "scripts/build_crop_dataset.py", *map(str, common[:-4]), "--min-count", "1000",
                        "--workers", "2", "--out", str(crops), "--reports", str(rep), "--subsets", "val"],
                       cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert r.returncode != 0 and "기존" in (r.stdout + r.stderr)

    # RQ3 경로: P2(이진화)로 자른 크롭은 대부분 0/255 (확대 보간으로 경계만 중간값), 원본 그레이 크롭은 그렇지 않다
    p2 = tmp_path / "crops_P2"
    _run("scripts/build_crop_dataset.py", *common, "--out", p2, "--reports", tmp_path / "rep_P2", "--path", "P2",
         "--subsets", "val", "--frac-val", 1)
    x2 = np.load(p2 / "val" / "x.npy")
    x0 = np.load(crops / "val" / "x.npy")
    assert np.isin(x2, [0, 255]).mean() > 0.75 and np.isin(x0, [0, 255]).mean() < 0.3
    assert json.loads((p2 / "manifest.json").read_text(encoding="utf-8"))["path"] == "P2"


def test_merge_manifests_keeps_report_side_records():
    """10-29 회귀: data 쪽 manifest 에 test 만 있어도 reports 쪽의 train/val 기록과 실행 이력을 지우지 않는다."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from build_crop_dataset import merge_manifests
    r1 = {"argv": ["a"], "subsets": ["train", "val"], "git": {"commit": "e65"}}
    r2 = {"argv": ["a", "--subsets", "test"], "subsets": ["test"], "git": {"commit": "4bc"}}
    rep = {"subsets": {"train": {"n": 1}, "val": {"n": 2}, "test": {"n": 3}}, "runs": [r1, r2], "note": "수동 병합"}
    data = {"subsets": {"test": {"n": 3}}, "runs": [r2]}
    new = {"argv": ["a", "--subsets", "test"], "subsets": ["test"], "git": {"commit": "55b"}}
    subsets, runs, note = merge_manifests(data, rep, {"test": {"n": 3, "seconds": 9}}, new)
    assert list(subsets) == ["train", "val", "test"] and subsets["test"]["seconds"] == 9
    assert runs == [r1, r2, new] and note == "수동 병합"
    s2, runs2, _ = merge_manifests({}, {}, {"train": {"n": 1}}, new)          # 첫 실행
    assert list(s2) == ["train"] and runs2 == [new]
