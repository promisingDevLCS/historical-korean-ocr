"""YOLO 데이터셋 생성 테스트 — 합성 라벨·이미지로 구조, 라벨, 링크, 크기 점검을 확인한다."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from src.common import imwrite

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("byd", ROOT / "scripts" / "build_yolo_dataset.py")
byd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(byd)


@pytest.fixture
def raw(tmp_path, sample_json):
    """쪽 3개(train/val/test 하나씩) + 크기가 다른 이미지 하나(비율 같음) + 비율이 다른 이미지 하나."""
    base = json.loads(Path(sample_json).read_text(encoding="utf-8"))      # 1000×1200, 글자 9개, 열 3개
    labels, images = tmp_path / "labels", tmp_path / "images"
    rows = []
    for i, (split, size) in enumerate([("train", (1200, 1000)), ("val", (600, 500)), ("test", (1000, 1000))]):
        d = dict(base, Image_filename=f"필사본_065_작품{i}_001")
        (labels / "sub").mkdir(parents=True, exist_ok=True)
        (labels / "sub" / f"img_{i:05d}.json").write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
        imwrite(images / f"img_{i:05d}.png", np.full((*size, 3), 230, np.uint8))     # (H, W)
        rows.append({"split": split, "stem": d["Image_filename"], "json_file": f"img_{i:05d}.json",
                     "format": "필사본", "work": f"작품{i}"})
    rename = {r["stem"]: Path(r["json_file"]).stem for r in rows}
    json_index = {p.name: str(p) for p in labels.rglob("*.json")}
    return rows, json_index, byd.build_image_index(images), rename, str(images)


@pytest.mark.parametrize("mode", ["link", "resize"])
def test_build_structure_and_labels(tmp_path, raw, mode):
    rows, jidx, iidx, rename, idir = raw
    out = tmp_path / "yolo"
    man = byd.build(rows, jidx, iidx, rename, idir, out, mode=mode, max_side=400)
    st = {m["split"]: m["status"] for m in man}
    assert st == {"train": "ok", "val": "scaled", "test": "size_mismatch"}
    for task, n in (("char", 9), ("line", 3)):
        lab = (out / task / "labels" / "train" / "img_00000.txt").read_text().splitlines()
        assert len(lab) == n and all(l.startswith("0 ") for l in lab)
        assert (out / task / "data.yaml").exists()
        assert not (out / task / "images" / "test").exists()          # 비율이 다른 쪽은 건너뜀
    assert byd.check_dataset(out) == []
    if mode == "resize":
        from src.common import imread
        assert max(imread(out / "char" / "images" / "train" / "img_00000.jpg").shape[:2]) == 400


def test_line_images_are_hardlinks_of_char_images(tmp_path, raw):
    rows, jidx, iidx, rename, idir = raw
    out = tmp_path / "yolo"
    byd.build(rows[:1], jidx, iidx, rename, idir, out, mode="link")
    a = out / "char" / "images" / "train" / "img_00000.png"
    b = out / "line" / "images" / "train" / "img_00000.png"
    assert a.stat().st_ino == b.stat().st_ino                             # 디스크 한 번만 사용


def test_check_dataset_detects_cross_split_duplicate(tmp_path):
    out = tmp_path / "yolo"
    for split in ("train", "val"):
        (out / "char" / "images" / split).mkdir(parents=True)
        (out / "char" / "labels" / split).mkdir(parents=True)
        (out / "char" / "images" / split / "img_1.png").write_bytes(b"x")
        (out / "char" / "labels" / split / "img_1.txt").write_text("0 0.5 0.5 0.1 0.1\n")
    assert any("누수" in p for p in byd.check_dataset(out, ("char",)))


def test_exif_rotation_is_applied(tmp_path, sample_json):
    """EXIF 회전값이 있으면 회전을 픽셀에 적용한 PNG 로 저장한다 (라벨은 '보이는 대로' 기준, 10-15 육안 확인).

    회전값 3(180°): 원본 왼쪽 위의 표시점이 결과에서는 오른쪽 아래에 있어야 한다.
    """
    from PIL import Image
    import cv2

    base = json.loads(Path(sample_json).read_text(encoding="utf-8"))        # 라벨 크기 1000×1200
    labels, images = tmp_path / "labels", tmp_path / "images"
    labels.mkdir()
    images.mkdir()
    d = dict(base, Image_filename="필사본_065_회전_001")
    (labels / "img_00009.json").write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    raw = np.full((1200, 1000, 3), 255, np.uint8)
    raw[:100, :100] = 0                                                     # 원본 왼쪽 위 검은 표시점
    ex = Image.Exif()
    ex[0x0112] = 3
    Image.fromarray(raw).save(images / "img_00009.png", exif=ex)

    rows = [{"split": "train", "stem": d["Image_filename"], "json_file": "img_00009.json",
             "format": "필사본", "work": "회전"}]
    out = tmp_path / "yolo"
    man = byd.build(rows, {"img_00009.json": str(labels / "img_00009.json")}, byd.build_image_index(images),
                    {d["Image_filename"]: "img_00009"}, str(images), out)
    assert man[0]["placed"] == "exif_applied"
    img = cv2.imread(str(out / "char" / "images" / "train" / "img_00009.png"))
    assert img.shape[:2] == (1200, 1000)
    assert img[-50:, -50:].mean() < 10 and img[:50, :50].mean() > 245     # 180° 회전 적용됨
    assert (out / "line" / "images" / "train" / "img_00009.png").exists()
    assert byd.check_dataset(out) == []


def test_exif_rotation_90_uses_displayed_size(tmp_path):
    """회전값 6(90°)은 보이는 크기의 가로·세로가 바뀐다 → 크기 점검도 보이는 크기로 해야 한다."""
    from PIL import Image

    p = tmp_path / "r.jpg"
    ex = Image.Exif()
    ex[0x0112] = 6
    Image.fromarray(np.zeros((1200, 1000, 3), np.uint8)).save(p, exif=ex)    # 저장 격자 1000×1200
    assert byd.image_header(p) == (1200, 1000, 6)
