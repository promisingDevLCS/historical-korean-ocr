"""쪽 하나의 End-to-End 평가 — 파이프라인 출력(글자 박스+글자, 예측 읽기 순서)을 정답 라벨과 비교한다.

입력 형식 (파이프라인 공통)
  preds: List[PredChar] — **예측 읽기 순서대로** 나열한 글자. 글자 단위 기준선(S0~S2)이든
         라인 탐지 방식(RQ1)이든 최종 출력은 이 형식으로 맞춘다.
  pred_lines: (선택) 예측 라인 박스, 예측 읽기 순서대로 — 라인 탐지·라인 순서 평가용.

보고하는 값과 의미
  page_*   : 쪽 전체 토큰열 CER. 읽기 순서 오류가 그대로 오류로 잡힌다 (사용자가 실제로 겪는 품질).
  line_*   : 라인 정렬 CER. 예측 글자를 위치로 정답 라인에 배정한 뒤 라인마다 CER 을 잰다.
             라인 **사이** 순서는 보지 않으므로, page CER − line CER ≈ 라인 간 읽기 순서 오류의 몫.
             (RQ1 의 핵심 주장 '라인 탐지가 순서 오류를 줄인다'를 분리해서 보여 주는 값)
  tau      : 짝지어진 글자의 읽기 순서 켄달 τ, tau_cov 는 짝지은 비율 (order.py 주의 참고).
  char_*   : 글자 탐지 TP/FP/FN (IoU ≥ iou_thr), 무시 영역 안 미매칭 예측은 ignored.
  n_oov    : 정답 글자 중 어휘 밖 글자 수 (vocab 을 줄 때만).

무시 영역 처리: 미매칭 예측 중 무시 영역에 cover 이상 들어간 것은 CER·탐지 계산 모두에서 뺀다.
정답과 매칭된 예측은 무시 영역과 겹쳐도 빼지 않는다.

글자 박스가 없는 라인 인식기(RQ2: CRNN+CTC)는 evaluate_page_lines() 를 쓴다. 이 경우 글자 위치가 없어
무시 영역을 적용할 수 없으므로, **두 방식을 비교하는 주 결과는 use_ignore=False 로 맞춘다**
(한쪽만 무시 영역 혜택을 받으면 비교가 기울어진다). 무시 영역 적용 값은 글자 방식 진단용으로만 쓴다.

복잡도 (정답 n, 예측 m): IoU 행렬 O(nm), 매칭 O(nm log nm), 편집 거리 O(nm),
라인 정렬 CER 은 라인별 편집 거리 합 ≤ O(nm). 메모리 O(nm).
"""
from __future__ import annotations

from dataclasses import dataclass
from statistics import median
from typing import Dict, List, Optional, Sequence, Set

import numpy as np

from ..data.aihub_parser import CharBox, PageRecord, column_gaps, line_boxes, reading_order
from .geometry import DetCounts, as_boxes, greedy_match, inside_fraction, iou_matrix
from .order import kendall_tau, order_from_pairs
from .text import UNK, EditCounts, edit_counts, oov_count


@dataclass(frozen=True)
class PredChar:
    x1: float
    y1: float
    x2: float
    y2: float
    text: str


def gap_regions(rec: PageRecord, min_gap_ratio: float = 0.8) -> np.ndarray:
    """무시 영역 (K,4) xyxy: 열 내부 큰 간격의 세로 범위 × 그 열 글자들의 가로 범위."""
    by_col: Dict[int, List[CharBox]] = {}
    for c in rec.chars:
        by_col.setdefault(c.col, []).append(c)
    out = []
    for col, y0, y1 in column_gaps(rec, min_gap_ratio):
        cs = by_col[col]
        out.append((min(c.x for c in cs), y0, max(c.x + c.w for c in cs), y1))
    return as_boxes(out)


def predictions_from_gt(rec: PageRecord, order: str = "correct") -> List[PredChar]:
    """정답을 그대로 예측으로 쓴 '완벽한 인식기'. 평가 코드 점검용.

    order="correct" : (col, row) — 올바른 읽기 순서
    order="prev_bug": (-col, row) — 선행 프로젝트의 정답 정렬 (왼쪽 열부터 읽는 버그)
    """
    if order == "correct":
        cs = reading_order(rec.chars)
    elif order == "prev_bug":
        cs = sorted(rec.chars, key=lambda c: (-c.col, c.row))
    else:
        raise ValueError(order)
    return [PredChar(*c.xyxy, c.text) for c in cs]


def _assign_to_lines(rec: PageRecord, boxes: np.ndarray) -> np.ndarray:
    """예측 박스 중심이 들어가는 정답 라인 번호 (없으면 -1). 여러 라인이면 가로 중심이 가까운 쪽.

    정답 글자와 매칭되지 않은 예측에만 쓴다 (evaluate_page 3단계 참고). 라인 박스가 겹치면 틀릴 수 있다.
    """
    lines = line_boxes(rec)
    if not lines or len(boxes) == 0:
        return np.full(len(boxes), -1)
    mw = median(c.w for c in rec.chars) / 2
    mh = median(c.h for c in rec.chars) / 2
    lb = np.array([(l.x1 - mw, l.y1 - mh, l.x2 + mw, l.y2 + mh) for l in lines])
    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    cy = (boxes[:, 1] + boxes[:, 3]) / 2
    inside = ((cx[:, None] >= lb[None, :, 0]) & (cx[:, None] <= lb[None, :, 2]) &
              (cy[:, None] >= lb[None, :, 1]) & (cy[:, None] <= lb[None, :, 3]))
    dist = np.abs(cx[:, None] - (lb[None, :, 0] + lb[None, :, 2]) / 2)
    dist[~inside] = np.inf
    best = dist.argmin(axis=1)
    return np.where(np.isfinite(dist.min(axis=1)), best, -1)


@dataclass(frozen=True)
class PredLine:
    """라인 인식기 출력: 라인 박스 + 위→아래 글자 토큰 (글자별 위치 없음)."""
    x1: float
    y1: float
    x2: float
    y2: float
    tokens: tuple


def evaluate_page(rec: PageRecord, preds: Sequence[PredChar], *,
                  pred_lines: Optional[Sequence[Sequence[float]]] = None,
                  vocab: Optional[Set[str]] = None, iou_thr: float = 0.5, line_iou_thr: float = 0.5,
                  cover: float = 0.5, min_gap_ratio: float = 0.8, use_ignore: bool = True,
                  unk: str = UNK) -> Dict[str, object]:
    gt = reading_order(rec.chars)
    gt_boxes = as_boxes([c.xyxy for c in gt])
    ref = [c.text for c in gt]
    pb = as_boxes([(p.x1, p.y1, p.x2, p.y2) for p in preds])
    regions = gap_regions(rec, min_gap_ratio) if use_ignore else as_boxes([])

    # 1) 매칭과 무시 영역
    pairs = greedy_match(iou_matrix(pb, gt_boxes), iou_thr)
    matched = np.zeros(len(pb), bool)
    matched[[p for p, _ in pairs]] = True
    ignored = ~matched & (inside_fraction(pb, regions) >= cover)
    keep = ~ignored
    det = DetCounts(len(pairs), int((~matched & keep).sum()), len(gt) - len(pairs), int(ignored.sum()))

    # 2) 쪽 CER (예측 순서 그대로)
    hyp = [p.text for p, k in zip(preds, keep) if k]
    page = edit_counts(ref, hyp, unk)

    # 3) 라인 정렬 CER (라인 사이 순서 무시, 라인 안 순서는 예측 순서)
    # [수정 10-15] 정답 글자와 매칭된 예측은 그 정답 글자의 라인에 배정한다. 처음 버전은 모든 예측을
    # 박스 중심 위치로만 배정해서, 라인 박스가 겹치는 쪽(할주·토·기울어진 열)에서 정답 그대로의
    # 예측(oracle)조차 이웃 라인에 배정되는 오류가 있었다 (test 4,582쪽 중 785쪽). 위치 배정은
    # 매칭되지 않은 예측에만 쓴다.
    lines = line_boxes(rec)
    line_of_col = {ln.col: i for i, ln in enumerate(lines)}
    kept_idx = np.nonzero(keep)[0]
    assign = _assign_to_lines(rec, pb[kept_idx])
    gt_line_of_pred = {p: line_of_col[gt[g].col] for p, g in pairs}
    assign = np.array([gt_line_of_pred.get(int(i), a) for i, a in zip(kept_idx, assign)], dtype=int)
    line = EditCounts()
    for li, ln in enumerate(lines):
        hyp_l = [preds[i].text for i, a in zip(kept_idx, assign) if a == li]
        line = line + edit_counts(list(ln.texts), hyp_l, unk)
    line = line + EditCounts(ins=int((assign == -1).sum()))

    # 4) 읽기 순서
    tau = kendall_tau(order_from_pairs(pairs))

    out: Dict[str, object] = {"stem": rec.stem, **page.as_dict("page_"), **line.as_dict("line_"),
                              "tau": tau, "tau_n": len(pairs),
                              "tau_cov": len(pairs) / len(gt) if gt else None,
                              **det.as_dict("char_")}
    if vocab is not None:
        out["n_oov"] = oov_count(ref, vocab)[0]

    # 5) (선택) 라인 탐지와 라인 순서
    if pred_lines is not None:
        gl = as_boxes([(l.x1, l.y1, l.x2, l.y2) for l in lines])
        lp = greedy_match(iou_matrix(pred_lines, gl), line_iou_thr)
        out.update({"lineDet_tp": len(lp), "lineDet_fp": len(as_boxes(pred_lines)) - len(lp),
                    "lineDet_fn": len(gl) - len(lp), "line_tau": kendall_tau(order_from_pairs(lp))})
    return out


def evaluate_page_lines(rec: PageRecord, lines_pred: Sequence[PredLine], *,
                        vocab: Optional[Set[str]] = None, line_iou_thr: float = 0.5,
                        unk: str = UNK) -> Dict[str, object]:
    """라인 단위 인식기 평가. 키 이름은 evaluate_page 와 같게 맞춰 결과 표를 합칠 수 있게 했다.

    page_* : 예측 라인 순서대로 토큰을 이어 붙인 쪽 CER.
    line_* : 예측 라인과 정답 라인을 IoU ≥ line_iou_thr 로 1:1 매칭해 쌍마다 CER, 매칭 안 된 정답 라인은
             전부 삭제, 매칭 안 된 예측 라인은 전부 삽입. 두 열을 하나로 합친 예측 라인은 어느 쪽과도
             IoU 가 낮아 매칭되지 않으므로 그만큼 벌점을 받는다 (라인 탐지 오류가 그대로 드러남).
    tau    : 라인 순서 켄달 τ (글자 순서 τ 가 아님 — 결과 표에 구분해 적는다).
    무시 영역은 적용하지 않는다 (글자 위치가 없음).
    """
    gt_lines = line_boxes(rec)
    ref = [t for ln in gt_lines for t in ln.texts]
    hyp = [t for pl in lines_pred for t in pl.tokens]
    page = edit_counts(ref, hyp, unk)

    gl = as_boxes([(l.x1, l.y1, l.x2, l.y2) for l in gt_lines])
    pl = as_boxes([(p.x1, p.y1, p.x2, p.y2) for p in lines_pred])
    pairs = greedy_match(iou_matrix(pl, gl), line_iou_thr)
    line = EditCounts()
    mp, mg = set(), set()
    for p, g in pairs:
        line = line + edit_counts(list(gt_lines[g].texts), list(lines_pred[p].tokens), unk)
        mp.add(p)
        mg.add(g)
    for g, ln in enumerate(gt_lines):
        if g not in mg:
            line = line + EditCounts(dele=len(ln.texts), n_ref=len(ln.texts))
    for p, pr in enumerate(lines_pred):
        if p not in mp:
            line = line + EditCounts(ins=len(pr.tokens))

    out: Dict[str, object] = {"stem": rec.stem, **page.as_dict("page_"), **line.as_dict("line_"),
                              "tau": kendall_tau(order_from_pairs(pairs)), "tau_n": len(pairs),
                              "tau_cov": len(pairs) / len(gt_lines) if gt_lines else None,
                              "lineDet_tp": len(pairs), "lineDet_fp": len(pl) - len(pairs),
                              "lineDet_fn": len(gl) - len(pairs)}
    if vocab is not None:
        out["n_oov"] = oov_count(ref, vocab)[0]
    return out


def lines_from_gt(rec: PageRecord, order: str = "correct") -> List[PredLine]:
    """정답 라인을 그대로 쓴 완벽한 라인 인식기 (점검용). order="reversed" 는 라인 순서만 뒤집는다."""
    ls = [PredLine(l.x1, l.y1, l.x2, l.y2, tuple(l.texts)) for l in line_boxes(rec)]
    return ls[::-1] if order == "reversed" else ls
