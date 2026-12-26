"""한글 경로 대응 이미지 입출력.

cv2.imread / cv2.imwrite 는 Windows 에서 경로에 한글이 있으면 실패한다.
파일을 바이트로 읽은 뒤 cv2.imdecode 로 해석하면 경로 인코딩과 무관하게 동작한다.
"""
from pathlib import Path
from typing import Union

import cv2
import numpy as np

PathLike = Union[str, Path]


def imread(path: PathLike, grayscale: bool = False) -> np.ndarray:
    """이미지를 읽는다. 실패하면 FileNotFoundError 를 던진다 (조용한 실패 방지)."""
    flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, flag)
    if image is None:
        raise FileNotFoundError(f"이미지 로드 실패: {path}")
    return image


def imwrite(path: PathLike, image: np.ndarray) -> None:
    """이미지를 저장한다. 상위 폴더가 없으면 만든다."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix.lower() or ".png", image)
    if not ok:
        raise IOError(f"이미지 인코딩 실패: {path}")
    encoded.tofile(str(path))


def safe_console() -> None:
    """콘솔·파이프 출력에서 표현할 수 없는 문자를 '?' 로 바꿔 스크립트가 멈추지 않게 한다.

    Windows 에서 출력을 파이프/파일로 돌리면(pytest 의 subprocess, `> log.txt`, `| Tee-Object`) 파이썬은
    시스템 인코딩 cp949 로 쓴다. cp949 에 없는 '—'(U+2014)·'−'(U+2212)·'≈'(U+2248) 를 print 하면
    UnicodeEncodeError 로 결과 저장 직후 비정상 종료한다 (10-27 노트북 pytest). 파일 저장(utf-8 지정)에는 영향 없음.
    """
    import sys
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
