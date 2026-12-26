"""평가 모듈 점검 + 선행 정렬 버그의 영향 측정 (실제 라벨, split-v1 분할).

두 가지 '완벽한 인식기'(정답 글자·박스를 그대로 출력)를 평가한다.
  oracle   : 올바른 읽기 순서 (col, row)  → CER 0, τ 1 이어야 한다. 하나라도 어긋나면 평가 코드 버그.
  prev_bug : 선행 프로젝트의 정답 정렬 (-col, row) → 인식이 완벽해도 생기는 CER.
             논문 1.1 '선행 평가의 CER 85% 중 상당 부분은 평가 코드의 정렬 오류였다'는 주장의 정량 근거.
함께 보고: line CER(라인 사이 순서를 보지 않는 CER, prev_bug 에서도 0 이어야 함),
           --label-meta 를 주면 선행 어휘 기준 OOV 율(인식기가 원리상 맞힐 수 없는 글자 비율).

실행 (저장소 루트):
  python scripts/eval_sanity.py                         # test 분할
  python scripts/eval_sanity.py --subset all --limit 50 # 분할 무관 표본 (로컬 시험용)
출력: reports/eval/sanity_pages.csv (쪽별), reports/eval/sanity_summary.md
비용: 쪽마다 평가 2회. 쪽당 글자 n 에 대해 O(n²) — 쪽당 수십 ms, test 4,582쪽이면 수 분.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import PROJECT_ROOT, load_config  # noqa: E402
from src.data import parse_page  # noqa: E402
from src.evaluate import (bootstrap_ratio, evaluate_page, evaluate_page_lines, lines_from_gt,  # noqa: E402
                          predictions_from_gt)


def index_json(label_dir: str):
    out = {}
    for root, _, files in os.walk(label_dir):
        for f in files:
            if f.lower().endswith(".json"):
                out[f] = os.path.join(root, f)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default=None)
    ap.add_argument("--split", default=str(PROJECT_ROOT / "reports" / "split" / "split.csv"))
    ap.add_argument("--subset", default="test", help="train / val / test / all(제외 쪽 빼고 전부)")
    ap.add_argument("--limit", type=int, default=0, help="0 이면 전부")
    ap.add_argument("--label-meta", default="auto", help="선행 label_map.json 폴더. auto=설정의 baseline_label_meta")
    ap.add_argument("--out", default=str(PROJECT_ROOT / "reports" / "eval"))
    ap.add_argument("--B", type=int, default=2000)
    args = ap.parse_args()

    paths = load_config(args.env)["paths"]
    with open(args.split, encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] != "excluded"
                and (args.subset == "all" or r["split"] == args.subset)]
    if args.limit:
        rows = rows[:args.limit]

    vocab = None
    meta = paths.get("baseline_label_meta") if args.label_meta == "auto" else args.label_meta
    if meta and Path(meta).exists():
        from src.recognize import LabelMap
        vocab = set(LabelMap.load(meta).char2id) - {"<UNK>"}
        print(f"선행 어휘 {len(vocab)}자 로드: {meta}")

    print("라벨 파일 색인 중...")
    jidx = index_json(paths["raw_labels"])
    out_rows, bad_oracle, missing = [], [], 0
    reasons = Counter()            # oracle 실패를 항목별로 센다 (원인 추적용)
    t0 = time.time()
    for k, r in enumerate(rows, 1):
        jp = jidx.get(r["json_file"])
        if jp is None:
            missing += 1
            continue
        rec = parse_page(jp)
        o = evaluate_page(rec, predictions_from_gt(rec, "correct"), vocab=vocab)
        ol = evaluate_page_lines(rec, lines_from_gt(rec))          # 라인 인식기 경로도 함께 점검
        why = [k for k, bad in (("char_page", o["page_errors"]), ("char_line", o["line_errors"]),
                                ("char_tau", o["tau"] is not None and o["tau"] < 1.0),
                                ("char_unmatched", o["char_fp"] or o["char_fn"]),
                                ("line_page", ol["page_errors"]), ("line_line", ol["line_errors"])) if bad]
        if why:
            reasons.update(why)
            bad_oracle.append({"stem": r["stem"], "format": r["format"], "reasons": "+".join(why),
                               "char_line_errors": o["line_errors"], "char_fp": o["char_fp"],
                               "char_fn": o["char_fn"], "tau": o["tau"], "n_ref": o["page_n_ref"]})
        b = evaluate_page(rec, predictions_from_gt(rec, "prev_bug"))
        out_rows.append({"stem": r["stem"], "format": r["format"], "work": r["work"], "split": r["split"],
                         "in_main": r["in_main"], "n_ref": o["page_n_ref"], "n_oov": o.get("n_oov", ""),
                         "bug_page_errors": b["page_errors"], "bug_line_errors": b["line_errors"],
                         "bug_tau": b["tau"]})
        if k % 500 == 0:
            print(f"  {k}/{len(rows)}쪽 ({time.time() - t0:.0f}s)")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "sanity_pages.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)

    if bad_oracle:
        with open(out / "oracle_failures.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(bad_oracle[0]))
            w.writeheader()
            w.writerows(bad_oracle)
    lines = ["# 평가 모듈 점검 (eval_sanity.py)", "",
             f"- 분할: `{Path(args.split).name}` / subset = {args.subset} / 평가 쪽 {len(out_rows)} (라벨 없음 {missing})",
             f"- oracle(올바른 순서) 이상 쪽: **{len(bad_oracle)}** (0 이어야 정상)"
             + (f" — 항목별 {dict(reasons)}, 목록: oracle_failures.csv" if bad_oracle else ""),
             f"- 부트스트랩 B={args.B}, seed 42, 95% 백분위수 구간", "",
             "| 유형 | 쪽 | 작품 | 선행 정렬 버그 CER (쪽 단위 CI) | 작품 단위 CI | line CER | τ 평균 | OOV 율 |",
             "|---|---:|---:|---|---|---:|---:|---:|"]
    groups = defaultdict(list)
    for r in out_rows:
        groups[r["format"]].append(r)
        groups["(전체)"].append(r)
    for fmt in sorted(groups, key=lambda g: (g == "(전체)", g)):
        rs = groups[fmt]
        num = [r["bug_page_errors"] for r in rs]
        den = [r["n_ref"] for r in rs]
        ci_p = bootstrap_ratio(num, den, B=args.B)
        ci_w = bootstrap_ratio(num, den, groups=[r["work"] for r in rs], B=args.B)
        line_cer = sum(r["bug_line_errors"] for r in rs) / sum(den)
        taus = [r["bug_tau"] for r in rs if r["bug_tau"] is not None]
        oov = (f"{sum(r['n_oov'] for r in rs) / sum(den):.4f}" if vocab is not None else "-")
        lines.append(f"| {fmt} | {len(rs)} | {ci_w.n_units} | {ci_p.point:.3f} [{ci_p.lo:.3f}, {ci_p.hi:.3f}] "
                     f"| [{ci_w.lo:.3f}, {ci_w.hi:.3f}] | {line_cer:.3f} | {sum(taus) / max(len(taus), 1):.3f} | {oov} |")
    lines += ["", "해석: 인식·탐지가 완벽해도 선행 정렬 버그만으로 위 CER 이 생긴다. line CER 이 0 이면",
              "그 오류가 전부 '라인 사이 순서' 때문이라는 뜻이다 (평가 모듈의 분해가 의도대로 동작)."]
    (out / "sanity_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\n저장: {out}")


if __name__ == "__main__":
    main()
