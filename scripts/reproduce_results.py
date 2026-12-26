"""README의 CER 표를 쪽별 오류 수(results/*.csv)에서 다시 계산한다. 이미지·GPU·모델 가중치가 필요 없다.

CER = Σ(편집 거리) / Σ(정답 글자 수). 신뢰구간은 작품 단위 군집 부트스트랩(B=2000, seed 42)이다.

실행: python scripts/reproduce_results.py
"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluate import bootstrap_ratio, paired_diff  # noqa: E402


def load(name):
    with open(ROOT / "results" / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def col(rows, name):
    return [float(r[name]) for r in rows]


def show(label, ci):
    print(f"| {label} | {ci.point:.2%} | {ci.lo:.2%} ~ {ci.hi:.2%} |")


def main():
    rows = load("pages_train_infer_gap.csv")
    works = [r["work"] for r in rows]
    print(f"\n[실험 1·2] {len(rows):,}쪽, {len(set(works))}작품\n")
    print("| 조건 | CER | 95% CI |\n|---|---|---|")
    for label, key in [
        ("완벽한 인식기 + 잘못된 채점", "perf_orig"),
        ("기존 파이프라인 + 잘못된 채점", "D1C1m300_orig_tok"),
        ("채점 순서 수정", "D1C1m300"),
        ("최대 탐지 수 300 → 1,000", "D1C1"),
        ("원본 해상도에서 글자 크롭", "D1C3"),
        ("이진화 제거", "D1C2"),
        ("원본 영상에서 탐지", "D2C2"),
    ]:
        show(label, bootstrap_ratio(col(rows, key + "_err"), col(rows, key + "_n"), groups=works))

    rows = [r for r in load("pages_char_vs_line.csv") if r["in_main"] == "1"]
    works = [r["work"] for r in rows]
    n = col(rows, "n_ref")
    print(f"\n[실험 3] {len(rows):,}쪽, {len(set(works))}작품\n")
    print("| 방식 | CER | 95% CI |\n|---|---|---|")
    for label, key in [
        ("글자 단위 탐지 + CNN", "char_err"),
        ("글자 단위 + 3-gram 재채점", "char_lm_err"),
        ("라인 단위 탐지 + CRNN (시드 42)", "line_err_s42"),
        ("라인 단위 탐지 + CRNN (시드 43)", "line_err_s43"),
        ("라인 단위 탐지 + CRNN (시드 44)", "line_err_s44"),
    ]:
        show(label, bootstrap_ratio(col(rows, key), n, groups=works))
    diff, _ = paired_diff(col(rows, "char_err"), col(rows, "line_err_s42"), n, groups=works)
    print(f"\n글자 − 라인 CER 차이: {diff.point * 100:.2f}%p [{diff.lo * 100:.2f}, {diff.hi * 100:.2f}]")

    by_work = {}
    for r in rows:
        c, l = by_work.get(r["work"], (0, 0))
        by_work[r["work"]] = (c + int(r["char_err"]), l + int(r["line_err_s42"]))
    print(f"라인 방식의 오류가 더 적은 작품: {sum(l < c for c, l in by_work.values())} / {len(by_work)}")


if __name__ == "__main__":
    main()
