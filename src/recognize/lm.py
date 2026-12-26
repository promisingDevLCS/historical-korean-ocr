"""글자 n-gram 언어 모델(Language Model, LM)과 인식 후보 재채점 — 기여 보강 실험 A (10-27).

모델: 보간 Kneser-Ney 3-gram (Chen & Goodman 계열의 표준 평활화; 할인 D 고정 0.75)
  P3(w|u,v) = max(c(uvw) − D, 0)/c(uv·) + D·N1+(uv·)/c(uv·) · P2(w|v)          [c(uv·) = 0 이면 P2(w|v)]
  P2(w|v)   = max(N1+(·vw) − D, 0)/N1+(·v·) + D·N1+(v·)/N1+(·v·) · P1(w)      [연속 횟수(continuation count)]
  P1(w)     = (1 − ε)·N1+(··w)/N1+(··) + ε/|V|                                 [모르는 글자 대비 균등 혼합, ε = 1e-3]
  문장 시작은 <s> 두 개로 채운다. 학습 시퀀스 = 쪽 하나의 정답 토큰 (읽기 순서), 어휘 밖 글자는 <UNK>.
재채점 (beam_rescore): 예측 읽기 순서의 글자마다 CNN 상위 K 후보 (토큰, log p_cnn) 가 있을 때
  점수 = Σ_t [ log p_cnn(c_t) + λ · log P3(c_t | c_{t−2}, c_{t−1}) ] 를 빔 폭 B 로 최대화.
  λ = 0 이면 각 위치 top-1 과 같다 (기존 결과 재현 확인용). 글자 개수는 바꾸지 않으므로 치환 오류만 달라진다.
복잡도: 학습 O(N) (N = 토큰 수), 메모리 O(서로 다른 3-gram 수). 재채점 시간 O(T·B·K) 확률 계산(문맥별 메모) +
역추적 O(T), 메모리 O(T·B) 역포인터.
"""
from __future__ import annotations

import math
import pickle
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

BOS = "<s>"


class KNTrigramLM:
    def __init__(self, D: float = 0.75, eps: float = 1e-3):
        self.D, self.eps = D, eps
        self.c3: Dict[Tuple[str, str, str], int] = {}
        self.c3ctx: Dict[Tuple[str, str], int] = {}          # c(uv·)
        self.n3ctx: Dict[Tuple[str, str], int] = {}          # N1+(uv·)
        self.cc2: Dict[Tuple[str, str], int] = {}            # N1+(·vw)
        self.cc2ctx: Dict[str, int] = {}                     # N1+(·v·)
        self.n2ctx: Dict[str, int] = {}                      # N1+(v·) (연속 횟수 > 0 인 w 수)
        self.cc1: Dict[str, int] = {}                        # N1+(··w)
        self.cc1_total = 0
        self.vocab: set = set()
        self._memo: Dict[Tuple[str, str, str], float] = {}

    def fit(self, sequences: Iterable[Sequence[str]]) -> "KNTrigramLM":
        c3 = defaultdict(int)
        for seq in sequences:
            s = [BOS, BOS] + list(seq)
            self.vocab.update(seq)
            for i in range(2, len(s)):
                c3[(s[i - 2], s[i - 1], s[i])] += 1
        self.c3 = dict(c3)
        c3ctx, n3ctx, cc2 = defaultdict(int), defaultdict(int), defaultdict(int)
        for (u, v, w), n in self.c3.items():
            c3ctx[(u, v)] += n
            n3ctx[(u, v)] += 1
            cc2[(v, w)] += 1
        cc2ctx, n2ctx, cc1 = defaultdict(int), defaultdict(int), defaultdict(int)
        for (v, w), n in cc2.items():
            cc2ctx[v] += n
            n2ctx[v] += 1
            cc1[w] += 1
        self.c3ctx, self.n3ctx, self.cc2 = dict(c3ctx), dict(n3ctx), dict(cc2)
        self.cc2ctx, self.n2ctx, self.cc1 = dict(cc2ctx), dict(n2ctx), dict(cc1)
        self.cc1_total = sum(self.cc1.values())
        self._memo = {}
        return self

    def _p1(self, w: str) -> float:
        V = max(1, len(self.vocab))
        return (1 - self.eps) * self.cc1.get(w, 0) / max(1, self.cc1_total) + self.eps / V

    def _p2(self, v: str, w: str) -> float:
        tot = self.cc2ctx.get(v, 0)
        if tot == 0:
            return self._p1(w)
        return (max(self.cc2.get((v, w), 0) - self.D, 0) / tot
                + self.D * self.n2ctx[v] / tot * self._p1(w))

    def prob(self, u: str, v: str, w: str) -> float:
        key = (u, v, w)
        p = self._memo.get(key)
        if p is None:
            tot = self.c3ctx.get((u, v), 0)
            if tot == 0:
                p = self._p2(v, w)
            else:
                p = (max(self.c3.get(key, 0) - self.D, 0) / tot
                     + self.D * self.n3ctx[(u, v)] / tot * self._p2(v, w))
            self._memo[key] = p
        return p

    def logprob(self, u: str, v: str, w: str) -> float:
        return math.log(self.prob(u, v, w))

    def perplexity(self, sequences: Iterable[Sequence[str]]) -> Tuple[float, int]:
        lp, n = 0.0, 0
        for seq in sequences:
            u, v = BOS, BOS
            for w in seq:
                lp += self.logprob(u, v, w)
                u, v = v, w
                n += 1
        return (math.exp(-lp / n) if n else float("nan")), n

    def save(self, path: str | Path) -> None:
        state = {k: getattr(self, k) for k in ("D", "eps", "c3", "c3ctx", "n3ctx", "cc2", "cc2ctx", "n2ctx", "cc1",
                                                "cc1_total", "vocab")}
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: str | Path) -> "KNTrigramLM":
        with open(path, "rb") as f:
            state = pickle.load(f)
        lm = cls(state["D"], state["eps"])
        for k, v in state.items():
            setattr(lm, k, v)
        lm._memo = {}
        return lm


def beam_rescore(cands: Sequence[Sequence[Tuple[str, float]]], lm: KNTrigramLM, lam: float,
                 beam: int = 8) -> List[str]:
    """cands[t] = [(토큰, log p_cnn), …] (CNN 확률 내림차순) → 재채점한 토큰 열.

    λ = 0 이면 언어 모델을 부르지 않고 각 위치의 첫 후보를 돌려준다 (top-1 재현 보장).
    빔 상태 = (끝 두 토큰) → 같은 상태는 점수가 높은 것만 남긴다 (3-gram 에서는 이것이 정확한 동적 계획).
    """
    if lam == 0 or not cands:
        return [c[0][0] for c in cands]
    hyps: Dict[Tuple[str, str], float] = {(BOS, BOS): 0.0}
    back: List[Dict[Tuple[str, str], Tuple[Tuple[str, str], str]]] = []     # 위치별: 상태 → (이전 상태, 토큰)
    for cand in cands:
        nxt: Dict[Tuple[str, str], float] = {}
        bp: Dict[Tuple[str, str], Tuple[Tuple[str, str], str]] = {}
        for (u, v), sc in hyps.items():
            for tok, lpc in cand:
                s = sc + lpc + lam * lm.logprob(u, v, tok)
                key = (v, tok)
                if key not in nxt or s > nxt[key]:
                    nxt[key] = s
                    bp[key] = ((u, v), tok)
        keep = sorted(nxt, key=nxt.get, reverse=True)[:beam]
        hyps = {k: nxt[k] for k in keep}
        back.append(bp)
    state = max(hyps, key=hyps.get)
    out: List[str] = []
    for bp in reversed(back):                          # 역추적 O(T)
        state, tok = bp[state][0], bp[state][1]
        out.append(tok)
    return out[::-1]
