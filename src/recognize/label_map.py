"""글자 ↔ 클래스 ID 매핑 — 선행 프로젝트 label_builder.py 이식본.

파일 형식(label_map.json, rare_chars.json)은 기존과 같아서 선행 프로젝트 파일을 그대로 읽는다.

선행 프로젝트 대비 수정 사항
---------------------------------------------------------------
1. [누수 방지] 기존 run_preprocess 는 train/val/test 전체 글자로 어휘를 만들었다.
   build() 에는 **학습 분할의 토큰만** 넘겨야 한다. 평가 문헌에만 나오는 글자가
   어휘에 들어가면, 평가 분할의 정보가 모델 출력 공간에 새어 들어간다.
2. 빈도 기준(min_count)을 인자로 받는다. 기존 설정 파일에는 50(config.yaml)과
   10(data.yaml)이 서로 다르게 적혀 있었고 실제로는 50 이 쓰였다.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List

UNK = "<UNK>"


class LabelMap:
    def __init__(self, char2id: Dict[str, int], rare_chars: List[str] | None = None):
        if char2id.get(UNK) != 0:
            raise ValueError("<UNK> 는 ID 0 이어야 한다")
        self.char2id = char2id
        self.id2char = {v: k for k, v in char2id.items()}
        self.rare_chars = rare_chars or []

    @classmethod
    def build(cls, train_tokens: Iterable[str], min_count: int = 50) -> "LabelMap":
        """학습 분할 토큰으로 어휘를 만든다. min_count 미만 글자는 <UNK> 로 보낸다.

        ID 는 글자 정렬 순서로 부여해 같은 입력이면 항상 같은 매핑이 나오게 한다.
        """
        counter = Counter(train_tokens)
        rare = sorted(ch for ch, n in counter.items() if n < min_count)
        valid = sorted(ch for ch, n in counter.items() if n >= min_count)
        char2id = {UNK: 0}
        char2id.update({ch: i + 1 for i, ch in enumerate(valid)})
        return cls(char2id, rare)

    def __len__(self) -> int:
        return len(self.char2id)

    def encode(self, ch: str) -> int:
        return self.char2id.get(ch, 0)

    def decode(self, idx: int) -> str:
        return self.id2char.get(int(idx), UNK)

    def save(self, meta_dir: str | Path) -> None:
        meta_dir = Path(meta_dir)
        meta_dir.mkdir(parents=True, exist_ok=True)
        with open(meta_dir / "label_map.json", "w", encoding="utf-8") as f:
            json.dump(self.char2id, f, ensure_ascii=False, indent=2)
        with open(meta_dir / "rare_chars.json", "w", encoding="utf-8") as f:
            json.dump(self.rare_chars, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, meta_dir: str | Path) -> "LabelMap":
        meta_dir = Path(meta_dir)
        with open(meta_dir / "label_map.json", encoding="utf-8") as f:
            char2id = json.load(f)
        rare_path = meta_dir / "rare_chars.json"
        rare = json.load(open(rare_path, encoding="utf-8")) if rare_path.exists() else []
        return cls(char2id, rare)
