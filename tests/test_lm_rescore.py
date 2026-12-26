"""lm_rescore.py 종단 시험 (합성): fit → val(λ 선택) → test(선택된 λ 만). 탐지 캐시는 정답 박스."""
import csv
import json
import subprocess
import sys

import numpy as np

from test_crop_pipeline import ROOT, _make_dataset, _run


def _cache(labels, cache):
    cache.mkdir()
    for jf in labels.glob("*.json"):
        d = json.loads(jf.read_text(encoding="utf-8"))
        b = np.array([[a["Bbox"][0], a["Bbox"][1], a["Bbox"][0] + a["Bbox"][2], a["Bbox"][1] + a["Bbox"][3]]
                      for a in d["Text_Coord"]], float) / 2
        np.savez_compressed(cache / f"{jf.stem}.npz", char=b, char_conf=np.ones(len(b)), line=np.zeros((0, 4)),
                            line_conf=np.zeros(0), img_hw=np.array([400, 300]))


def test_lm_rescore_end_to_end(tmp_path):
    labels = _make_dataset(tmp_path)
    crops, models, rep = tmp_path / "crops", tmp_path / "models", tmp_path / "rep_lm"
    _run("scripts/build_crop_dataset.py", "--env", "local", "--split", tmp_path / "split.csv", "--raw-labels", labels,
         "--data-root", tmp_path / "yolo", "--min-count", 5, "--workers", 2, "--out", crops, "--reports", tmp_path / "rc",
         "--frac-train", 1, "--frac-val", 0.5)
    _run("scripts/train_cnn.py", "--env", "local", "--data", crops, "--name", "cnn_v1", "--out-root", models,
         "--reports-root", tmp_path / "rt", "--device", "cpu", "--allow-cpu", "--epochs", 3, "--batch", 32, "--chunk", 100)
    cache = tmp_path / "det"
    _cache(labels, cache)
    common = ["--env", "local", "--split", tmp_path / "split.csv", "--raw-labels", labels, "--data-root", tmp_path / "yolo",
              "--label-meta", models / "cnn_v1" / "meta", "--cnn", models / "cnn_v1" / "best_model.pt",
              "--lm", tmp_path / "lm.pkl", "--reports", rep, "--det-cache", cache, "--device", "cpu", "--B", 100]
    out = _run("scripts/lm_rescore.py", "fit", *common)
    assert "퍼플렉서티" in out and (tmp_path / "lm.pkl").exists()

    _run("scripts/lm_rescore.py", "run", *common, "--subset", "val", "--frac", 1, "--lams", "0,0.5",
         "--exclude-pages", crops / "val" / "pages.csv", "--topk-cache", tmp_path / "kv")
    sel = json.loads((rep / "lm_val" / "selected.json").read_text(encoding="utf-8"))
    assert sel["lambda"] in (0.0, 0.5)
    rows = list(csv.DictReader(open(rep / "lm_val" / "per_page.csv", encoding="utf-8-sig")))
    assert rows and all(f"{o}_0_page_errors" in rows[0] for o in ("S0", "A", "O"))
    for r in rows:   # 정답 박스 탐지 → 순서 O 와 정답 순서 같음 → O 의 오류는 인식 오류뿐이라 S0 이하
        assert int(r["O_0_page_errors"]) <= int(r["S0_0_page_errors"]) + 1

    bad = subprocess.run([sys.executable, "scripts/lm_rescore.py", "run", *map(str, common), "--subset", "test",
                          "--lams", "0,1"], cwd=ROOT, capture_output=True, text=True)
    assert bad.returncode != 0                                         # test 에서 λ 지정 금지
    out = _run("scripts/lm_rescore.py", "run", *common, "--subset", "test", "--topk-cache", tmp_path / "kt")
    assert "보정 이득" in out and (rep / "lm_test" / "summary.md").exists()
