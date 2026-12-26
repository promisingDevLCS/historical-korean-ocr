"""기준선 S0 — 선행 프로젝트 열 클러스터링 정렬 (src/ocr/pipeline.py 의 _sort_by_reading_order, _filter_noise_bbox).

알고리즘 (선행 코드와 같음)
  1. 글자 중심 x 내림차순(오른쪽부터)으로 훑으며, '현재 열 중심 x 평균'과의 거리가 임계값 미만이면 그 열에 넣고
     아니면 새 열을 연다. 임계값 = 전체 글자 박스 평균 너비 × 0.5. 기존 열은 만든 순서대로 검사한다(첫 번째로 맞는 열).
  2. 열 안은 중심 y 오름차순(위→아래), 열은 중심 x 평균 내림차순(오른쪽→왼쪽).

선행 코드 대비 차이 (결과는 같고 속도·좌표계만 다름)
  - 열 평균을 매번 다시 더하지 않고 누적합으로 유지 → O(n·k) (k = 열 수). 선행 코드는 O(n·k·열 길이).
  - 좌표계: 선행 추론은 640 패딩 영상 좌표에서 정렬했다. 클러스터링 규칙은 모두 상대값(평균 너비 비율)이라
    좌표계와 무관하다. 단, 노이즈 필터의 '오른쪽 5%' 규칙은 640 패딩 영상 폭 기준이었으므로
    noise_filter_prev(frame="letterbox") 로 그 기준을 원본 좌표로 옮겨 재현한다.
  - 선행 추론의 기울기 보정(deskew)은 이식하지 않았다. 선행 test 103쪽 실측 각도 0.04~0.6°, 정답 박스 정렬
    실험(1b)에서 deskew 유무로 결과가 같았다 (로그 2026-10-23).

노이즈 필터는 정렬과 별개의 휴리스틱(글자를 지움)이라, RQ1 주 비교에서는 끄고(S0) 선행 그대로(S0+filter)는 따로 보고한다.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np


def noise_filter_prev(boxes: np.ndarray, img_w: int, img_h: int, frame: str = "letterbox",
                      imgsz: int = 640) -> np.ndarray:
    """선행 _filter_noise_bbox. 남길 박스의 bool 마스크.

    1. 면적 < 평균 면적 × 0.2 → 제거 (책 제목·쪽 번호를 노린 규칙. 작은 독음·토 글자도 같이 지워진다)
    2. x1 > 오른쪽 경계 → 제거. 경계 = 0.95 × 폭.
       frame="letterbox": 선행 추론처럼 긴 변 imgsz 패딩 영상의 폭 기준 (세로로 긴 쪽은 경계가 패딩 영역에 걸려 거의 무효)
       frame="image"    : 원본 폭 기준
    """
    b = np.asarray(boxes, float).reshape(-1, 4)
    if len(b) == 0:
        return np.zeros(0, bool)
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    keep = area >= area.mean() * 0.2
    if frame == "letterbox":
        s = imgsz / max(img_w, img_h)
        left = (imgsz - int(img_w * s)) // 2
        right = (imgsz * 0.95 - left) / s
    elif frame == "image":
        right = img_w * 0.95
    else:
        raise ValueError(frame)
    return keep & ~(b[:, 0] > right)


def sort_columns_prev(boxes: np.ndarray, width_ratio: float = 0.5) -> Tuple[List[int], List[List[int]]]:
    """열 클러스터링 정렬. 반환: (읽기 순서 인덱스, 열별 인덱스 목록[읽기 순서]).

    boxes: (n, 4) xyxy. 필터는 호출 쪽에서 먼저 적용한다 (인덱스는 넘겨받은 배열 기준).
    복잡도: 정렬 O(n log n) + 배정 O(n·k), 메모리 O(n).
    """
    b = np.asarray(boxes, float).reshape(-1, 4)
    n = len(b)
    if n == 0:
        return [], []
    cx = (b[:, 0] + b[:, 2]) / 2
    cy = (b[:, 1] + b[:, 3]) / 2
    thr = float((b[:, 2] - b[:, 0]).mean()) * width_ratio
    cols: List[List[int]] = []
    sums: List[float] = []
    # 선행 코드는 sorted(key=-cx) (안정 정렬) — 같은 cx 는 입력 순서를 유지한다
    for i in sorted(range(n), key=lambda i: -cx[i]):
        for c, members in enumerate(cols):
            if abs(cx[i] - sums[c] / len(members)) < thr:
                members.append(i)
                sums[c] += cx[i]
                break
        else:
            cols.append([i])
            sums.append(cx[i])
    for members in cols:
        members.sort(key=lambda i: cy[i])
    order_cols = sorted(range(len(cols)), key=lambda c: -sums[c] / len(cols[c]))
    cols = [cols[c] for c in order_cols]
    return [i for col in cols for i in col], cols
