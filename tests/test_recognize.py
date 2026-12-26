from pathlib import Path

import numpy as np
import pytest
import torch

from src.recognize import CNNClassifier, LabelMap, load_cnn, predict, preprocess_crops

# 선행 프로젝트 체크포인트의 state_dict 키 (구조 호환성의 기준)
LEGACY_KEYS = {
    "features.0.weight", "features.0.bias", "features.1.weight", "features.1.bias",
    "features.1.running_mean", "features.1.running_var", "features.1.num_batches_tracked",
    "features.4.weight", "features.4.bias", "features.5.weight", "features.5.bias",
    "features.5.running_mean", "features.5.running_var", "features.5.num_batches_tracked",
    "features.8.weight", "features.8.bias", "features.9.weight", "features.9.bias",
    "features.9.running_mean", "features.9.running_var", "features.9.num_batches_tracked",
    "classifier.1.weight", "classifier.1.bias", "classifier.4.weight", "classifier.4.bias",
}


def test_architecture_matches_legacy():
    m = CNNClassifier(769)
    assert set(m.state_dict()) == LEGACY_KEYS
    n_params = sum(p.numel() for p in m.parameters())
    assert 1.5e6 < n_params < 1.6e6
    assert m(torch.zeros(2, 1, 64, 64)).shape == (2, 769)


def test_preprocess_crops_shape_and_range():
    crops = [np.zeros((30, 50), np.uint8), np.full((80, 40, 3), 255, np.uint8)]
    x = preprocess_crops(crops)
    assert x.shape == (2, 1, 64, 64)
    assert torch.isclose(x[0].min(), torch.tensor(-1.0)) and torch.isclose(x[1].max(), torch.tensor(1.0))


def test_predict_returns_ids_and_probs():
    m = CNNClassifier(10).eval()
    ids, probs = predict(m, [np.random.randint(0, 255, (40, 40), np.uint8) for _ in range(3)])
    assert ids.shape == (3,) and probs.shape == (3, 10)
    assert np.allclose(probs.sum(1), 1, atol=1e-5)


def test_label_map_build_and_roundtrip(tmp_path):
    toks = ["가"] * 60 + ["ᄀᆞ"] * 55 + ["희"] * 3
    lm = LabelMap.build(toks, min_count=50)
    assert lm.encode("<UNK>") == 0 and lm.encode("희") == 0
    assert lm.decode(lm.encode("ᄀᆞ")) == "ᄀᆞ"
    assert lm.rare_chars == ["희"]
    lm.save(tmp_path)
    lm2 = LabelMap.load(tmp_path)
    assert lm2.char2id == lm.char2id and len(lm2) == 3


def test_legacy_checkpoint_loads(local_paths):
    """로컬 에 선행 체크포인트가 있으면 strict 로딩과 어휘 크기 일치를 확인한다."""
    ckpt, meta = Path(local_paths["baseline_cnn"]), Path(local_paths["baseline_label_meta"])
    if not (ckpt.exists() and meta.exists()):
        pytest.skip("선행 체크포인트 없음")
    lm = LabelMap.load(meta)
    model = load_cnn(ckpt, num_classes=len(lm))
    assert model.classifier[-1].out_features == len(lm)
