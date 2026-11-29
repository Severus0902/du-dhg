"""Dependency-free bilingual (English + CJK) Okapi BM25 and query-centered snippet helper.

Uses pure Python stdlib by default so offline verification runs on any Python 3.9+
environment without requiring NumPy, while returning plain float lists cleanly.
"""
from __future__ import annotations

import math
import re
from collections import Counter

_EN_TOKEN_RE = re.compile(r"[a-z0-9']+")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")


def tokenize(text: str) -> list[str]:
    """Bilingual tokenizer emitting English lowercase words plus CJK unigrams and bigrams."""
    s = (text or "").lower()
    tokens: list[str] = _EN_TOKEN_RE.findall(s)
    for run in _CJK_RUN_RE.findall(s):
        # Emit unigrams and overlapping bigrams for robust Chinese lexical matching
        for ch in run:
            tokens.append(ch)
        for i in range(len(run) - 1):
            tokens.append(run[i : i + 2])
    return tokens


class SimpleBM25:
    """Lightweight Okapi BM25 index requiring only Python stdlib."""

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.n = len(docs)
        self.tf: list[Counter[str]] = []
        self.doc_len: list[int] = []
        df: Counter[str] = Counter()
        for doc in docs:
            toks = tokenize(doc)
            counts = Counter(toks)
            self.tf.append(counts)
            self.doc_len.append(len(toks))
            for tok in counts:
                df[tok] += 1
        self.avgdl = (sum(self.doc_len) / self.n) if self.n else 1.0
        self.idf = {
            tok: math.log((self.n - freq + 0.5) / (freq + 0.5) + 1.0)
            for tok, freq in df.items()
        }

    def scores(self, query: str) -> list[float]:
        out = [0.0] * self.n
        if self.n == 0:
            return out
        qtoks = tokenize(query)
        if not qtoks:
            return out
        for i in range(self.n):
            dl = self.doc_len[i]
            if dl == 0:
                continue
            tf_i = self.tf[i]
            denom_base = self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
            score = 0.0
            for qt in qtoks:
                freq = tf_i.get(qt)
                if freq:
                    score += self.idf.get(qt, 0.0) * (freq * (self.k1 + 1.0)) / (freq + denom_base)
            out[i] = score
        return out


def query_centered_snippet(text: str, query: str, max_chars: int = 480) -> str:
    """Preserve the opening header plus a window centered around the densest query match."""
    flat = re.sub(r"\s+", " ", text or "").strip()
    if len(flat) <= max_chars:
        return flat

    qtoks = [t for t in dict.fromkeys(tokenize(query)) if len(t) >= 2]
    if not qtoks:
        return flat[:max_chars] + "..."

    lower = flat.lower()
    head_len = min(160, max(40, max_chars // 3))
    tail_budget = max(60, max_chars - head_len - 7)

    match_positions: list[tuple[int, str]] = []
    for qt in qtoks:
        pos = lower.find(qt)
        while pos != -1:
            match_positions.append((pos, qt))
            pos = lower.find(qt, pos + len(qt))
    if not match_positions:
        return flat[:max_chars] + "..."

    match_positions.sort()
    best_score = -1
    best_window_start = 0
    for mpos, _ in match_positions:
        w_start = max(0, min(mpos - 35, len(flat) - tail_budget))
        w_end = w_start + tail_budget
        distinct = {qt for p, qt in match_positions if w_start <= p and p + len(qt) <= w_end}
        if len(distinct) > best_score:
            best_score = len(distinct)
            best_window_start = w_start

    if best_window_start + tail_budget <= max_chars:
        return flat[:max_chars] + "..."

    head = flat[:head_len].rstrip()
    mid_start = max(head_len, best_window_start)
    mid_end = min(len(flat), mid_start + tail_budget)
    mid = flat[mid_start:mid_end].strip()
    suffix = "..." if mid_end < len(flat) else ""
    return f"{head} [...] {mid}{suffix}"
