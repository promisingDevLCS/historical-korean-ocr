"""평가 모듈 — 글자 토큰 CER, 무시 영역, 탐지 P/R, 읽기 순서 τ, 부트스트랩 신뢰구간."""
from .bootstrap import CI, bootstrap_ratio, paired_diff
from .geometry import DetCounts, detection_counts, greedy_match, ignore_mask, inside_fraction, iou_matrix
from .order import count_inversions, kendall_tau, order_from_pairs
from .page import (PredChar, PredLine, evaluate_page, evaluate_page_lines, gap_regions, lines_from_gt,
                   predictions_from_gt)
from .text import UNK, EditCounts, edit_counts, edit_ops, oov_count

__all__ = [
    "CI", "bootstrap_ratio", "paired_diff",
    "DetCounts", "detection_counts", "greedy_match", "ignore_mask", "inside_fraction", "iou_matrix",
    "count_inversions", "kendall_tau", "order_from_pairs",
    "PredChar", "PredLine", "evaluate_page", "evaluate_page_lines", "gap_regions", "lines_from_gt",
    "predictions_from_gt",
    "UNK", "EditCounts", "edit_counts", "edit_ops", "oov_count",
]
