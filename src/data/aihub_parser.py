"""AI Hub 옛한글 OCR 라벨(JSON) 파서 — 선행 프로젝트 aihub_parser.py 의 수정 이식본.

라벨 구조 (실제 파일 기준):
    {
      "Image_filename": "필사본_065_윤하정삼문취록68_012",   # 확장자 없음
      "Image_width": 3850, "Image_height": 4900,
      "Publication_format": "필사본",
      "Publication_id": 65, "Publication_name": "윤하정삼문취록68",
      "Text_Coord": [ {"Bbox": [x, y, w, h, col, row], "annotate": "흐"}, ... ]
    }

선행 프로젝트 대비 수정 사항
---------------------------------------------------------------
1. [버그 수정] 읽기 순서: col 0 이 *가장 오른쪽* 열이다. 따라서 세로쓰기 읽기 순서는
   (col 오름차순, row 오름차순)이다. 기존 코드는 col 내림차순으로 정렬해 정답 문자열이
   왼쪽 열부터 시작했고, 이 때문에 완벽한 인식기도 CER ≈ 88% 를 받는 상태였다
   (표본 48쪽 시뮬레이션). check_col_direction() 으로 이 가정을 데이터마다 검증할 수 있다.
2. 정답 텍스트를 이어 붙인 문자열이 아니라 **글자(토큰) 리스트** 로 반환한다.
   고어 음절(예: ᄀᆞ)은 유니코드 코드포인트 2~3개로 이루어져, 문자열로 편집거리를
   계산하면 CER 이 글자 단위가 아니라 코드포인트 단위가 되기 때문이다.
3. 작품(work) 이름을 노출한다. 같은 작품의 여러 권(예: 한조삼성기봉 7·9·11·14권)은
   필체가 같을 가능성이 높으므로, 데이터 분할은 권이 아니라 작품 단위로 해야 한다.
4. 라인(열) BBox 생성 함수를 추가한다 (RQ1 라인 탐지 학습 라벨).
5. 설정 파일 경로를 내부에서 하드코딩하지 않는다. 필요한 값은 인자로 받는다.

복잡도: 쪽당 글자 수를 n 이라 할 때 파싱 O(n), 정렬 O(n log n), 라인 병합 O(n).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG")


# ─────────────────────────────────────────────────────────────
# 자료 구조
# ─────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class CharBox:
    """글자 하나의 정답. 좌표는 원본 이미지 픽셀 기준 (좌상단 x, y, 너비 w, 높이 h)."""

    x: float
    y: float
    w: float
    h: float
    col: int
    row: int
    text: str

    @property
    def cx(self) -> float:
        return self.x + self.w / 2

    @property
    def cy(self) -> float:
        return self.y + self.h / 2

    @property
    def xyxy(self) -> Tuple[float, float, float, float]:
        return (self.x, self.y, self.x + self.w, self.y + self.h)


@dataclass(frozen=True)
class LineBox:
    """세로 텍스트 라인(열) 하나. 같은 col 에 속한 글자 BBox 들의 외접 사각형."""

    col: int
    x1: float
    y1: float
    x2: float
    y2: float
    texts: Tuple[str, ...]          # 위 → 아래 순서의 글자 토큰
    char_boxes: Tuple[CharBox, ...]  # 같은 순서의 글자 BBox (라인 내 분할 라벨로 사용)


@dataclass
class PageRecord:
    stem: str                       # Image_filename (확장자 없음)
    width: int
    height: int
    doc_format: str                 # 목판본 / 필사본 / 활자본
    publication_id: Optional[int]
    publication_name: str
    chars: List[CharBox] = field(default_factory=list)
    json_path: str = ""
    meta: Dict[str, object] = field(default_factory=dict)

    @property
    def work_name(self) -> str:
        """권 번호를 뗀 작품 이름. 예: '윤하정삼문취록68' → '윤하정삼문취록'.

        이름 끝의 숫자를 권 번호로 보는 휴리스틱이다. 전체 데이터에 적용하기 전에
        scripts/check_labels.py 의 작품 목록 출력으로 묶음이 맞는지 눈으로 확인해야 한다.
        """
        name = re.sub(r"\d+$", "", self.publication_name).strip()
        return name or self.publication_name


# ─────────────────────────────────────────────────────────────
# 파싱
# ─────────────────────────────────────────────────────────────

_ANN_KEYS = ("Text_Coord", "annotations", "chars")
_TEXT_KEYS = ("annotate", "text", "char")
_META_KEYS = ("Publication_category", "Publication_period", "Publication_difficulty",
              "Publication_author", "Licensor")


def _first(d: dict, keys: Sequence[str], default=None):
    for k in keys:
        if k in d:
            return d[k]
    return default


def parse_char(ann: dict) -> Optional[CharBox]:
    """Text_Coord 항목 하나 → CharBox. 좌표·순서·글자 중 하나라도 없으면 None."""
    bbox = ann.get("Bbox") or ann.get("bbox")
    text = _first(ann, _TEXT_KEYS)
    if bbox is None or len(bbox) < 6 or not text:
        return None
    x, y, w, h, col, row = bbox[:6]
    return CharBox(float(x), float(y), float(w), float(h), int(col), int(row), str(text))


def parse_page(json_path: str | Path) -> PageRecord:
    """JSON 라벨 파일 하나를 읽는다."""
    json_path = Path(json_path)
    with open(json_path, encoding="utf-8-sig") as f:      # BOM 이 붙은 JSON 도 읽는다
        d = json.load(f)

    anns = _first(d, _ANN_KEYS, default=[]) or []
    chars = [c for c in (parse_char(a) for a in anns) if c is not None]

    stem = str(_first(d, ("Image_filename", "file_name"), default=json_path.stem))
    doc_format = str(d.get("Publication_format") or stem.split("_")[0])

    pub_id = d.get("Publication_id")
    return PageRecord(
        stem=Path(stem).stem,
        width=int(_first(d, ("Image_width", "width"), default=0)),
        height=int(_first(d, ("Image_height", "height"), default=0)),
        doc_format=doc_format,
        publication_id=int(pub_id) if pub_id is not None else None,
        publication_name=str(d.get("Publication_name", "")),
        chars=chars,
        json_path=str(json_path),
        meta={k: d[k] for k in _META_KEYS if k in d},
    )


def iter_pages(label_dir: str | Path,
               errors: Optional[List[Tuple[str, str]]] = None) -> Iterator[PageRecord]:
    """label_dir 아래 모든 JSON 을 정렬된 순서로 순회한다 (메모리에 한꺼번에 올리지 않음).

    errors 에 리스트를 넘기면 읽기에 실패한 파일을 (경로, 오류) 로 모으고 건너뛴다.
    넘기지 않으면 첫 오류에서 예외가 난다 (테스트에서 조용한 실패를 막기 위해).
    전체 데이터(4만여 개)에는 깨진 파일이 섞여 있을 수 있으므로 점검 스크립트는 errors 를 쓴다.
    """
    for path in sorted(Path(label_dir).glob("**/*.json")):
        if errors is None:
            yield parse_page(path)
            continue
        try:
            yield parse_page(path)
        except (OSError, ValueError, KeyError, TypeError) as e:
            errors.append((str(path), f"{type(e).__name__}: {e}"))


# ─────────────────────────────────────────────────────────────
# 읽기 순서와 정답 텍스트
# ─────────────────────────────────────────────────────────────

def reading_order(chars: Sequence[CharBox]) -> List[CharBox]:
    """세로쓰기 읽기 순서: 오른쪽 열(col 0)부터, 각 열은 위(row 0)부터.

    [수정] 기존 코드의 (-col, row) 정렬은 col 0 이 가장 왼쪽이라는 잘못된 가정에 기반했다.
    """
    return sorted(chars, key=lambda c: (c.col, c.row))


def page_tokens(record: PageRecord) -> List[str]:
    """정답 글자 토큰 리스트 (읽기 순서). CER 은 이 리스트 단위로 계산해야 한다."""
    return [c.text for c in reading_order(record.chars)]


def _col_mean_x(record: PageRecord) -> List[float]:
    """col 오름차순으로, 각 col 에 속한 글자 중심 x 의 평균."""
    sums: Dict[int, List[float]] = {}
    for c in record.chars:
        s = sums.setdefault(c.col, [0.0, 0])
        s[0] += c.cx
        s[1] += 1
    return [sums[k][0] / sums[k][1] for k in sorted(sums)]


def col_direction_rho(record: PageRecord) -> Optional[float]:
    """col 순번과 열 평균 x 사이의 스피어만 순위 상관계수 ρ.

    ρ ≈ −1 : col 이 커질수록 왼쪽 (세로쓰기 규약과 일치)
    ρ ≈ +1 : 규약이 뒤집힘 (선행 프로젝트 정렬 버그와 같은 종류의 문제)
    열이 2개 미만이면 None. 동점 처리는 하지 않는다 (평균 x 가 정확히 같은 경우는 드묾).
    """
    xs = _col_mean_x(record)
    n = len(xs)
    if n < 2:
        return None
    x_rank = [0] * n
    for r, i in enumerate(sorted(range(n), key=lambda i: xs[i])):
        x_rank[i] = r
    d2 = sum((i - x_rank[i]) ** 2 for i in range(n))      # col 순위 = 0..n−1
    return 1 - 6 * d2 / (n * (n ** 2 - 1))


def check_col_direction(record: PageRecord, max_rho: float = -0.8) -> bool:
    """'col 이 커질수록 왼쪽 열'이라는 규약이 쪽 전체 경향으로 성립하는지 검사한다.

    [수정 2026-10-07] 처음 버전은 인접 col 의 x 가 하나라도 역전되면 위반으로 판정했다.
    로컬 1,021쪽에서 123쪽이 위반으로 나왔는데, 확인해 보니 규약이 뒤집힌 것이 아니라
    (1) 한문 본문 옆에 작게 붙인 한글 토(예: ᄒᆞ며)를 좌우로 나란히 쓴 경우,
    (2) 한 물리적 열을 위·아래 두 col 로 나눠 라벨링한 경우였다.
    이런 국소 역전은 읽기 순서상 정상이므로, 쪽 전체의 순위 상관으로 판정한다.
    국소 역전 개수는 local_reversals() 로 따로 센다.
    """
    rho = col_direction_rho(record)
    return rho is None or rho <= max_rho


def local_reversals(record: PageRecord) -> int:
    """인접한 col 쌍 중 오른쪽→왼쪽 순서가 지켜지지 않은 쌍의 수 (레이아웃 불규칙성 지표)."""
    xs = _col_mean_x(record)
    return sum(1 for a, b in zip(xs, xs[1:]) if not a > b)


def col_stats(record: PageRecord) -> Tuple[float, float]:
    """(col 당 글자 수 중앙값, 글자 2개 이하인 col 비율).

    본문 전체가 한글인 쪽은 col 당 수십 자다. 한문 본문에 한글 토만 라벨된 쪽은
    col 당 1~2자로 매우 작다. 이런 쪽에서는 'col = 물리적 텍스트 라인' 이 성립하지 않아
    라인 단위 탐지(RQ1)의 라벨로 쓸 수 없다.
    """
    counts: Dict[int, int] = {}
    for c in record.chars:
        counts[c.col] = counts.get(c.col, 0) + 1
    if not counts:
        return 0.0, 0.0
    vals = sorted(counts.values())
    mid = len(vals) // 2
    median = vals[mid] if len(vals) % 2 else (vals[mid - 1] + vals[mid]) / 2
    return float(median), sum(v <= 2 for v in vals) / len(vals)


def column_gaps(record: PageRecord, min_gap_ratio: float = 0.8
                ) -> List[Tuple[int, float, float]]:
    """같은 col 안에서 연속한 두 라벨 글자 사이의 큰 세로 간격 목록 [(col, y_시작, y_끝)].

    '큰 간격' = 쪽 전체 글자 높이 중앙값 × min_gap_ratio 이상.
    한글 열 안에 끼어 있는 **라벨 없는 한자**(예: 선보집략언해의 인명 宋時烈)가 주된 원인이다.
    다만 공격(空格, 존칭 앞 빈칸)처럼 실제로 비어 있는 경우도 같은 신호를 내므로,
    간격 영역에 먹이 있는지는 이미지로 확인해야 한다 (gap_has_ink).

    용도: 라인 내부 분할·인식 평가에서 이 구간을 '무시 영역'으로 처리한다.
    라벨 없는 글자를 모델이 인식하면 CER 에 모델 탓이 아닌 삽입 오류가 생기기 때문이다.
    """
    if not record.chars:
        return []
    heights = sorted(c.h for c in record.chars)
    thr = heights[len(heights) // 2] * min_gap_ratio
    by_col: Dict[int, List[CharBox]] = {}
    for c in record.chars:
        by_col.setdefault(c.col, []).append(c)
    gaps = []
    for col in sorted(by_col):
        cs = sorted(by_col[col], key=lambda c: c.row)
        for a, b in zip(cs, cs[1:]):
            g0, g1 = a.y + a.h, b.y
            if g1 - g0 >= thr:
                gaps.append((col, g0, g1))
    return gaps


def col_fill_ratio(record: PageRecord) -> Optional[float]:
    """col 의 세로 채움 비율 중앙값: Σ(글자 높이) / (col 의 세로 범위). 글자 2개 이상인 col 만.

    한글 본문이 이어지는 열은 글자가 빈틈없이 쌓여 1 에 가깝다 (로컬 표본 0.83~1.00).
    한문 본문 옆에 한글 토만 띄엄띄엄 라벨된 쪽은 작다 (표본 0.29~0.36).
    'col = 물리적 텍스트 라인' 가정이 성립하는지 판단하는 지표로 쓴다.
    """
    by_col: Dict[int, List[CharBox]] = {}
    for c in record.chars:
        by_col.setdefault(c.col, []).append(c)
    fills = []
    for cs in by_col.values():
        if len(cs) < 2:
            continue
        span = max(c.y + c.h for c in cs) - min(c.y for c in cs)
        if span > 0:
            fills.append(min(1.0, sum(c.h for c in cs) / span))
    if not fills:
        return None
    fills.sort()
    mid = len(fills) // 2
    return fills[mid] if len(fills) % 2 else (fills[mid - 1] + fills[mid]) / 2


# ─────────────────────────────────────────────────────────────
# YOLO 라벨 변환 (글자 단위 / 라인 단위)
# ─────────────────────────────────────────────────────────────

def is_valid_box(x1: float, y1: float, x2: float, y2: float,
                 img_w: int, img_h: int, min_area: float = 100) -> bool:
    """이미지 밖으로 나가거나 면적이 너무 작은 BBox 를 거른다."""
    w, h = x2 - x1, y2 - y1
    if w <= 0 or h <= 0:
        return False
    if x1 < 0 or y1 < 0 or x2 > img_w or y2 > img_h:
        return False
    return w * h >= min_area


def _to_yolo(x1: float, y1: float, x2: float, y2: float, img_w: int, img_h: int) -> str:
    cx = (x1 + x2) / 2 / img_w
    cy = (y1 + y2) / 2 / img_h
    return f"0 {cx:.6f} {cy:.6f} {(x2 - x1) / img_w:.6f} {(y2 - y1) / img_h:.6f}"


def _yolo_rows(boxes, img_w: int, img_h: int, min_area: float,
               stats: Optional[Dict[str, int]] = None) -> List[str]:
    """xyxy 박스들 → YOLO 라벨 행. 이미지 밖으로 나간 부분은 잘라내고(clip) 남은 박스를 쓴다.

    [수정 10-15] 처음 버전은 이미지 경계를 1px 만 넘어도 박스 전체를 버렸고(is_valid_box),
    면적 100px² 미만도 버렸다. 전체 데이터 생성 결과 활자본 train 글자 6,061개·라인 137개가 버려졌는데,
    라인은 면적이 커서 경계 초과가 원인일 수밖에 없고, 작은 글자는 저해상도 권의 실제 글자다.
    버린 박스는 학습에서 '배경'이 되어 탐지기에 그 글자를 무시하라고 가르치게 되므로,
    경계 초과는 잘라서 살리고 면적 기준은 잡음 수준(기본 16px² = 4×4)으로 낮췄다.
    stats 를 주면 clipped / tiny / outside 개수를 더한다.
    """
    rows = []
    for x1, y1, x2, y2 in boxes:
        cx1, cy1, cx2, cy2 = max(0.0, x1), max(0.0, y1), min(float(img_w), x2), min(float(img_h), y2)
        if cx2 <= cx1 or cy2 <= cy1:
            key = "outside"
        elif (cx2 - cx1) * (cy2 - cy1) < min_area:
            key = "tiny"
        else:
            key = "clipped" if (cx1, cy1, cx2, cy2) != (x1, y1, x2, y2) else None
            rows.append(_to_yolo(cx1, cy1, cx2, cy2, img_w, img_h))
        if stats is not None and key:
            stats[key] = stats.get(key, 0) + 1
    return rows


def to_yolo_char_lines(record: PageRecord, min_area: float = 16,
                       stats: Optional[Dict[str, int]] = None) -> List[str]:
    """글자 단위 탐지 라벨 (기준선). 클래스는 0 하나."""
    return _yolo_rows([c.xyxy for c in record.chars], record.width, record.height, min_area, stats)


def line_boxes(record: PageRecord) -> List[LineBox]:
    """같은 col 의 글자 BBox 를 병합해 라인 BBox 를 만든다. 반환 순서 = 읽기 순서.

    주의: 할주(割注, 한 열 안에 작은 글씨 두 줄)가 있는 쪽은 한 col 안에 글자가
    좌우로 나란히 놓일 수 있다. 이 경우 외접 사각형이 넓어지므로, 학습 전에
    라인 너비 분포를 확인해 이상치를 따로 살펴봐야 한다.
    """
    by_col: Dict[int, List[CharBox]] = {}
    for c in record.chars:
        by_col.setdefault(c.col, []).append(c)

    out = []
    for col in sorted(by_col):
        cs = sorted(by_col[col], key=lambda c: c.row)
        out.append(LineBox(
            col=col,
            x1=min(c.x for c in cs),
            y1=min(c.y for c in cs),
            x2=max(c.x + c.w for c in cs),
            y2=max(c.y + c.h for c in cs),
            texts=tuple(c.text for c in cs),
            char_boxes=tuple(cs),
        ))
    return out


def to_yolo_line_lines(record: PageRecord, min_area: float = 16,
                       stats: Optional[Dict[str, int]] = None) -> List[str]:
    """라인 단위 탐지 라벨 (RQ1). 클래스는 0 하나."""
    return _yolo_rows([(l.x1, l.y1, l.x2, l.y2) for l in line_boxes(record)],
                      record.width, record.height, min_area, stats)


# ─────────────────────────────────────────────────────────────
# 이미지 파일 찾기
# ─────────────────────────────────────────────────────────────

def build_image_index(image_dir: str | Path) -> Dict[str, Path]:
    """image_dir 아래(하위 폴더 포함) 모든 이미지를 한 번만 훑어 {stem: 경로} 색인을 만든다.

    AI Hub 원본처럼 이미지가 여러 하위 폴더에 나뉘어 있으면, 쪽마다 재귀 검색을 하는
    방식은 O(쪽 수 × 파일 수) 라 4만 쪽에서 수 시간이 걸린다. 색인은 O(파일 수) 한 번이다.
    같은 stem 이 여러 곳에 있으면 먼저 찾은 하나만 쓴다.
    """
    import os

    index: Dict[str, Path] = {}
    exts = {e.lower() for e in IMAGE_EXTS}
    for root, _, files in os.walk(image_dir):
        for name in files:
            stem, ext = os.path.splitext(name)
            if ext.lower() in exts and stem not in index:
                index[stem] = Path(root) / name
    return index


def find_image(record: PageRecord, image_dir: str | Path,
               rename_map: Optional[Dict[str, str]] = None,
               index: Optional[Dict[str, Path]] = None) -> Optional[Path]:
    """라벨에 대응하는 이미지 파일을 찾는다.

    rename_map: 선행 프로젝트처럼 파일명을 img_XXXXX 로 바꾼 경우의 {원본 stem: 새 stem}.
    전체 데이터를 원본 파일명 그대로 쓰면 필요 없다.
    index: build_image_index() 결과. 쪽이 많을 때는 반드시 넘긴다 (재귀 검색을 하지 않음).
    """
    image_dir = Path(image_dir)
    stems = [record.stem]
    if rename_map and record.stem in rename_map:
        stems.insert(0, rename_map[record.stem])
    if index is not None:
        for stem in stems:
            if stem in index:
                return index[stem]
        return None
    for stem in stems:
        for ext in IMAGE_EXTS:
            p = image_dir / f"{stem}{ext}"
            if p.exists():
                return p
    for stem in stems:                     # 하위 폴더까지 (느리므로 마지막 수단)
        for ext in IMAGE_EXTS:
            hits = list(image_dir.glob(f"**/{stem}{ext}"))
            if hits:
                return hits[0]
    return None


def load_rename_map(csv_path: str | Path) -> Dict[str, str]:
    """선행 프로젝트의 image_rename_mapping.csv (original, renamed) → {원본 stem: 새 stem}."""
    import csv

    out: Dict[str, str] = {}
    with open(csv_path, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            out[Path(row["original"]).stem] = Path(row["renamed"]).stem
    return out
