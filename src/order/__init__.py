"""예측 글자 박스의 읽기 순서 복원 — RQ1 비교 대상 두 가지.

cluster.sort_columns_prev : 기준선 S0. 선행 프로젝트 pipeline._sort_by_reading_order 이식 (글자 중심 x 로 열 클러스터링).
lines.order_by_lines      : 안 A. 라인 탐지 박스에 글자를 배정하고 라인 → 글자 순으로 정렬.

두 함수 모두 같은 입력(글자 박스 n×4, 원본 픽셀 좌표)을 받아 '읽기 순서대로 나열한 글자 인덱스'를 돌려준다.
인식(글자 판독)은 여기서 하지 않는다 — 같은 탐지·같은 인식 결과에 정렬만 바꿔 끼우기 위해서다.
"""
from .cluster import noise_filter_prev, sort_columns_prev
from .lines import LineOrder, order_by_lines, order_lines_only

__all__ = ["noise_filter_prev", "sort_columns_prev", "LineOrder", "order_by_lines", "order_lines_only"]
