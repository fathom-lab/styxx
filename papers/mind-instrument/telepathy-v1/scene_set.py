"""TELEPATHY v1, new sentences: what the words-first study cannot settle, because its messages had been read before.

Two sets, both told in the frame of `sentence_set.py`, with its 16 verbs, its four openings and its closing word:

- **new events, 192**, each in both voices: two seeded rings through 96 nouns that are in no sentence any model here has
  read for this work. `the painter pushed the bottle today`.
- **scenes**, three nouns: `the painter pushed the bottle near the temple today`. **3,072 shared scenes** of the 192 anchor
  nouns of every earlier study, sixteen seeded rings, each scene read once with one of the four openings; **192 test
  scenes** of the same 96 new nouns, two seeded rings, each read with all four.

The 96 nouns were picked by hand from the 4,791 words of the whole-vocabulary list that are in no word set and no sentence
of the earlier studies: words that name one person, animal, thing or place, spelled as one word. Nothing was looked at but
the list. Several are close in meaning (`writer`, `author`, `poet`). Every model's distances for them are already stored.

numpy only. No model is touched here.
"""
from __future__ import annotations

import hashlib

import numpy as np

import sentence_set as ss
import vocab_set as vs

SEED = 20270131
NOUNS = """sailor dancer singer actor editor professor student officer priest governor mayor coach athlete driver passenger
tourist guest customer manager assistant painter writer poet author journalist reporter photographer musician drummer
guitarist detective agent criminal witness patient surgeon widow infant teenager husband wife boy girl
telephone clock bottle curtain door fence wall statue flag book magazine newspaper package wagon tank rocket satellite
cow sheep pig chicken duck rat turtle frog fish whale monkey deer bee butterfly owl
temple station hotel restaurant forest mountain island village market office farm theater cave tunnel
bride son twin choir orchestra runner host""".split()
SCENE = "the {a} {v} the {b} near the {c}"
SHARED_RINGS, TEST_RINGS = 16, 2
NB = len(NOUNS)
N_SHARED, N_TEST = SHARED_RINGS * 192, TEST_RINGS * NB


def noun_positions() -> np.ndarray:
    """Where the 96 nouns are in `vocab_set.words()`."""
    at = {w: i for i, w in enumerate(vs.words())}
    return np.array([at[w] for w in NOUNS])


def _rings(n_nouns, rings, tag, slots):
    """Rows of `slots` different nouns, as positions: in a ring every noun stands once in every slot."""
    out = []
    for i in range(rings):
        r = np.random.default_rng([SEED, tag, i])
        p = r.permutation(n_nouns)
        step = np.concatenate([[0], 1 + r.permutation(n_nouns - 1)[:slots - 1]])        # different turns of one order
        out.append(np.stack([np.roll(p, -int(s)) for s in step], axis=1))
    return np.concatenate(out)


def _verbs(n, tag):
    return (np.arange(n) % len(ss.VERBS))[np.random.default_rng([SEED, tag, 99]).permutation(n)]


def events() -> np.ndarray:
    """The new events: rows (who, whom, verb), nouns as positions in `NOUNS`."""
    p = _rings(NB, 2, 1, 2)
    return np.concatenate([p, _verbs(len(p), 1)[:, None]], axis=1)


def scenes() -> tuple:
    """(shared, test): rows (who, whom, near what, verb, opening). Shared nouns are positions among the 192 anchor nouns,
    test nouns positions in `NOUNS`. A test scene is read with every opening and its last column is 0."""
    s, t = _rings(192, SHARED_RINGS, 2, 3), _rings(NB, TEST_RINGS, 3, 3)
    opening = (np.arange(len(s)) % 4)[np.random.default_rng([SEED, 2, 98]).permutation(len(s))]
    return (np.column_stack([s, _verbs(len(s), 2), opening]), np.column_stack([t, _verbs(len(t), 3), np.zeros(len(t), int)]))


def scene_text(a: str, v: str, b: str, c: str, opening: int) -> str:
    return ss.FRONTS[opening] + SCENE.format(a=a, v=v, b=b, c=c) + ss.TAIL


def sha() -> str:
    s, t = scenes()
    x = "\n".join(NOUNS) + SCENE + ss.sha() + repr(events().tolist()) + repr(s.tolist()) + repr(t.tolist())
    return hashlib.sha256(x.encode("utf-8")).hexdigest()
