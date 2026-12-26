"""YOLOv8 탐지 래퍼 — 선행 프로젝트 yolo_detector.py 의 수정 이식본.

글자 단위 탐지(기준선)와 라인 단위 탐지(RQ1)에 같은 클래스를 쓴다.
무엇을 탐지하는지는 학습 데이터(YOLO 라벨)가 결정하며, 래퍼는 단위를 모른다.

선행 프로젝트 대비 수정 사항
---------------------------------------------------------------
1. 설정 파일 경로를 내부에서 열지 않고 하이퍼파라미터를 인자로 받는다.
   실험마다 어떤 값으로 학습했는지 호출부(실험 스크립트)에 남기기 위해서다.
2. seed 와 deterministic 을 학습에 명시적으로 전달한다. 기존 학습은 ultralytics 기본
   seed=0 으로 돌았고, 설정 파일의 seed 42 는 탐지기 학습에 반영되지 않았다.
3. max_det 를 학습 중 검증에도 적용한다. 기존 검증은 ultralytics 기본값 300 이어서,
   쪽당 300자를 넘는 필사본·활자본(표본 평균 337자, 931자)의 Recall 이 과소평가될 수 있었다.
4. 장치 자동 선택 (cuda → mps → cpu). 기존 학습 기록은 device=cpu 였다.
5. Crop 저장을 래퍼에서 분리했다 (기존 cv2.imwrite 는 한글 경로에서 실패).

메모: imgsz 는 쪽 이미지의 긴 변을 그 크기로 줄여 넣는다는 뜻이다. 로컬 표본 48쪽 기준
실효 글자 폭(imgsz 640): 3,8xx×4,9xx 권 약 20~27px, 1920×1080 권(한조삼성기봉,
선보집략언해) 약 7~9px, 1366×768 권(고불응험명성경언해) 약 6px. YOLOv8 의 최소
stride 가 8px 이므로 저해상도 권의 글자 단위 탐지는 구조적으로 불리하다.
흘림체 효과와 해상도 효과가 섞이지 않도록 scripts/check_labels.py 의 volumes.csv 로
층화해 평가하고, imgsz 를 키우거나 타일링하는 설정을 비교해야 한다.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..common.seed import resolve_device


@dataclass(frozen=True)
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    cls: int = 0

    @property
    def xyxy(self) -> List[float]:
        return [self.x1, self.y1, self.x2, self.y2]

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2


class YOLODetector:
    def __init__(
        self,
        weights: str = "yolov8n.pt",
        device: str = "auto",
        imgsz: int = 640,
        conf: float = 0.3,
        iou: float = 0.45,
        max_det: int = 1000,
    ):
        """weights: 사전학습 이름('yolov8n.pt') 또는 학습된 체크포인트 경로."""
        from ultralytics import YOLO

        self.model = YOLO(str(weights))
        self.device = resolve_device(device)
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou
        self.max_det = max_det

    # ── 학습 ────────────────────────────────────────────────

    def train(
        self,
        data_yaml: str,
        out_dir: str,
        name: str,
        epochs: int = 20,
        batch: int = 16,
        seed: int = 42,
        lr0: float = 0.001,
        optimizer: str = "SGD",
        patience: int = 20,
        **overrides,
    ) -> Path:
        """ultralytics 학습을 실행하고 best.pt 경로를 돌려준다.

        overrides 로 ultralytics 인자를 그대로 넘길 수 있다 (예: fliplr=0.0, mosaic=0.0).
        모든 인자는 ultralytics 가 out_dir/name/args.yaml 에 기록하므로 재현에 쓸 수 있다.
        """
        self.model.train(
            data=str(Path(data_yaml).resolve()),
            project=str(Path(out_dir).resolve()),
            name=name,
            exist_ok=True,
            epochs=epochs,
            batch=batch,
            imgsz=self.imgsz,
            lr0=lr0,
            optimizer=optimizer,
            patience=patience,
            seed=seed,
            deterministic=True,
            max_det=self.max_det,
            device=self.device,
            **overrides,
        )
        return Path(self.model.trainer.save_dir) / "weights" / "best.pt"

    # ── 추론 ────────────────────────────────────────────────

    def _to_bgr(self, image: np.ndarray) -> np.ndarray:
        import cv2

        if image.ndim == 2:
            return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        if image.shape[2] == 1:
            return cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2BGR)
        return image

    def predict(self, image: np.ndarray, conf: Optional[float] = None) -> List[Detection]:
        """단일 이미지 추론. 좌표는 입력 이미지의 픽셀 좌표계 (YOLO 가 리사이즈를 되돌려 줌)."""
        return self.predict_batch([image], conf=conf)[0]

    def predict_batch(self, images: Sequence[np.ndarray],
                      conf: Optional[float] = None) -> List[List[Detection]]:
        results = self.model.predict(
            source=[self._to_bgr(im) for im in images],
            imgsz=self.imgsz,
            conf=self.conf if conf is None else conf,
            iou=self.iou,
            max_det=self.max_det,
            device=self.device,
            verbose=False,
        )
        out = []
        for r in results:
            boxes = r.boxes
            xyxy = boxes.xyxy.cpu().numpy() if len(boxes) else np.zeros((0, 4))
            confs = boxes.conf.cpu().numpy() if len(boxes) else np.zeros(0)
            clss = boxes.cls.cpu().numpy().astype(int) if len(boxes) else np.zeros(0, int)
            out.append([Detection(*map(float, b), float(c), int(k))
                        for b, c, k in zip(xyxy, confs, clss)])
        return out


def crop(image: np.ndarray, det: Detection, pad: int = 0) -> np.ndarray:
    """탐지 영역을 잘라낸다. 이미지 경계 밖은 잘라낸다. 빈 영역이면 크기 0 배열."""
    h, w = image.shape[:2]
    x1 = max(0, int(det.x1) - pad)
    y1 = max(0, int(det.y1) - pad)
    x2 = min(w, int(round(det.x2)) + pad)
    y2 = min(h, int(round(det.y2)) + pad)
    return image[y1:y2, x1:x2]


def write_dataset_yaml(path: str, root: str, names: Dict[int, str],
                       train: str = "train/images", val: str = "val/images",
                       test: Optional[str] = "test/images") -> Path:
    """ultralytics 데이터 설정 파일을 만든다. 글자용·라인용 데이터셋을 각각 만들 때 쓴다."""
    import yaml

    content = {"path": str(Path(root).resolve()), "train": train, "val": val,
               "names": names}
    if test:
        content["test"] = test
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(content, f, allow_unicode=True, sort_keys=False)
    return path
