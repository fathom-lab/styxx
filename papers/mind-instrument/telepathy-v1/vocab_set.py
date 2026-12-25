"""TELEPATHY v1, a whole vocabulary: the words, fixed before any model read them for this study.

The list is every word the lab had already written down for other purposes: the 576 words of the forward test
(288 of them the shared anchors), the 96 nouns of the sentence study, and the 5,199 eligible words of
`papers/disjoint-worlds/concept_pool.json` (one corpus, eight stated filters, recorded 2026-09-01). Nobody picked a
word for this study. With repeats taken out it is 5,463 words: 288 anchors and 5,175 others.

numpy only. No model is touched here.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import fresh_words as fw            # noqa: E402
import own_pairs as op              # noqa: E402
import sentence_set as ss           # noqa: E402

SEED = 20270125
N_SHORT, BITS = 64, 4               # the short message: 64 numbers of 4 bits, 32 bytes


def words() -> list:
    """The 672 words of `sentence_set.words()` in their order, then the pool's words that are not among them."""
    first = ss.words()
    have = {w.lower() for w in first}
    pool = json.loads(fw.POOL.read_text(encoding="utf-8"))["eligible"]["words"]
    return first + [w for w in pool if w not in have]


def anchors() -> np.ndarray:
    """Positions of the 288 shared anchor words: 96 of each of three sets, in the forward test's order."""
    return np.asarray(op.anchors())


def others() -> np.ndarray:
    """Positions of every other word. Each is a message, and all of them are the candidates."""
    return np.setdiff1d(np.arange(len(words())), anchors())


def short() -> np.ndarray:
    """The 64 anchors of the short message, drawn by seed, as positions among the 288."""
    return np.sort(np.random.default_rng(SEED).permutation(len(anchors()))[:N_SHORT])


def groups() -> dict:
    """Positions among `others()` of the hand-written nouns and of the words of the pool."""
    o = others()
    drawn = (o >= 384) & (o < 576)                  # the forward test's drawn words came from the same pool
    return {"hand_written": np.flatnonzero((o < 672) & ~drawn), "pool": np.flatnonzero((o >= 672) | drawn)}


def sha() -> str:
    return hashlib.sha256("\n".join(words()).encode()).hexdigest()
