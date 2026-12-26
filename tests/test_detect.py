import numpy as np
import pytest
import yaml

from src.detect import Detection, crop, write_dataset_yaml


def test_detection_geometry():
    d = Detection(10, 20, 30, 60, 0.9)
    assert d.xyxy == [10, 20, 30, 60] and d.cx == 20 and d.cy == 40


def test_crop_clips_to_image():
    img = np.arange(100 * 80).reshape(100, 80).astype(np.uint16)
    out = crop(img, Detection(-5, 90, 20, 140, 1.0))
    assert out.shape == (10, 20)


def test_dataset_yaml(tmp_path):
    p = write_dataset_yaml(tmp_path / "line.yaml", tmp_path / "ds", {0: "line"})
    d = yaml.safe_load(p.read_text(encoding="utf-8"))
    assert d["names"] == {0: "line"} and d["train"] == "train/images"


def test_yolo_wrapper_predict_smoke():
    """무작위 초기화 모델(yolov8n.yaml, 다운로드 없음)로 추론 인터페이스만 확인한다."""
    pytest.importorskip("ultralytics")
    from src.detect import YOLODetector

    det = YOLODetector("yolov8n.yaml", device="cpu", imgsz=320, conf=0.01)
    out = det.predict(np.full((400, 300), 255, np.uint8))
    assert isinstance(out, list)
    assert all(isinstance(d, Detection) for d in out)
