"""TELEPATHY v1, a model's own state for two words: the word pairs and the frames, shared by the extraction
(`extract_pairs_own.py`) and the scoring (`run_own.py`) so that both read one definition.

The 576 words are the forward test's three sets in stored order (`fresh_words.word_sets`): 288 anchors and
288 other words. A pair is two word positions in that list, first word then second word.

- calibration, 576 pairs of ANCHOR words: two seeded rings through all 288 anchors;
- test, 288 pairs of the OTHER words: one seeded ring through all of them.

A ring visits every word once and pairs each word with the next one, so inside a ring every word is the
first word of one pair and the second word of one other, and no word is paired with itself. No test word is
in a calibration pair.

numpy only. No model is touched here.
"""
from __future__ import annotations

import hashlib

import numpy as np

import fresh_words as fw

SEED = 20270106
SETS = ("J", "N", "R")
NB = 96                             # anchors, and other words, in each set
# The extraction's single-word templates 1 to 7 ("a {w}" ... "look at that {w}"), each with a second slot.
FRAMES = ["a {x} and a {y}", "the {x} and the {y}", "I saw a {x} and a {y}", "there is a {x} and a {y}",
          "this is a {x} and a {y}", "they showed me the {x} and the {y}", "look at that {x} and that {y}"]
TAIL = " together"                  # read after both words, on a token that is neither of them
N_CAL, N_TEST = 576, 288
CHECK_WORDS = ("river", "window")   # the --check pair; a test holds both out of every word set
SINGLES = tuple(192 * s + j for s in range(3) for j in (0, 13, 40, 77, 96, 121, 150, 191))


def words() -> list:
    sets = fw.word_sets()
    return [w for s in SETS for w in sets[s]]


def anchors() -> np.ndarray:
    return np.concatenate([np.arange(NB) + 2 * NB * s for s in range(3)])


def others() -> np.ndarray:
    return anchors() + NB


def ring(idx, tag: int) -> np.ndarray:
    p = np.asarray(idx)[np.random.default_rng([SEED, tag]).permutation(len(idx))]
    return np.stack([p, np.roll(p, -1)], axis=1)


def pairs() -> tuple:
    """(calibration pairs, test pairs): integer arrays (n, 2), first word then second word."""
    return np.concatenate([ring(anchors(), 1), ring(anchors(), 2)]), ring(others(), 3)


def texts(x: str, y: str) -> list:
    """Per frame: (the text up to the end of the second word, the whole text with the tail)."""
    return [(f.format(x=x, y=y), f.format(x=x, y=y) + TAIL) for f in FRAMES]


def sha() -> str:
    """One hash over the words, the pairs and the frames: the extraction records it, the scoring checks it."""
    cal, test = pairs()
    s = "\n".join(words()) + "|" + repr(cal.tolist()) + "|" + repr(test.tolist()) + "|" + repr(FRAMES + [TAIL])
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def pack(X) -> tuple:
    """States to one byte a value: each column on its own 256-step scale. Returns (codes, low, step)."""
    X = np.asarray(X, dtype=np.float64)
    lo = X.min(0)
    st = (X.max(0) - lo) / 255.0
    st = np.where(st == 0, 1.0, st)
    return np.round((X - lo) / st).astype(np.uint8), lo.astype(np.float32), st.astype(np.float32)


def unpack(q, lo, st) -> np.ndarray:
    return np.asarray(q, dtype=np.float64) * np.asarray(st, dtype=np.float64) + np.asarray(lo, dtype=np.float64)
