"""TELEPATHY v1, sentences: the nouns, verbs, events and wordings shared by the extraction (`extract_sentences.py`)
and the scoring (`run_sentence.py`).

An event is (who, what they did, to whom). Every event is told twice, once in each voice:

    active    "the fox pushed the barrel today"
    passive   "the barrel was pushed by the fox today"

The one who acts is named first in one and last in the other, so a receiver that only knows which noun came first
does not know who acted.

- **Shared events, 768**: four seeded rings through the 192 anchor nouns of the forward test's sets J and N, which
  every earlier study shares. Each noun acts four times and is acted on four times.
- **Test events, 192**: two seeded rings through 96 NEW nouns, eight hand-written kinds of twelve. None of them is in
  any word set, bank or battery of the earlier studies, and no model here has been read on them.
- **Verbs, 16**, regular, so the active and the passive use one form. All 16 are in the shared events; the receiver is
  told which verb each shared event has.

Four wordings per telling, one state each, averaged: with "", "they said ", "we heard that " and "it seems " in front.
The state is read on the last word, " today", which is neither noun nor the verb.

numpy only. No model is touched here.
"""
from __future__ import annotations

import hashlib

import numpy as np

import fresh_words as fw

SEED = 20270118
NEW_KINDS = {
    "court": ["prince", "princess", "knight", "duke", "wizard", "witch", "monk", "thief", "pirate", "emperor", "bishop",
              "jester"],
    "trade": ["tailor", "barber", "carpenter", "waiter", "clerk", "cashier", "janitor", "blacksmith", "gardener",
              "mechanic", "electrician", "cleaner"],
    "toy": ["doll", "puppet", "kite", "marble", "puzzle", "robot", "whistle", "rattle", "domino", "trampoline", "dice",
            "yoyo"],
    "weapon": ["sword", "spear", "arrow", "shield", "cannon", "dagger", "pistol", "bomb", "armor", "catapult",
               "crossbow", "grenade"],
    "container": ["barrel", "basket", "crate", "suitcase", "backpack", "wallet", "purse", "trunk", "tray", "briefcase",
                  "sack", "pouch"],
    "jewelry": ["necklace", "bracelet", "crown", "earring", "brooch", "pendant", "tiara", "medal", "locket", "badge",
                "anklet", "bangle"],
    "beast": ["panda", "koala", "kangaroo", "hippo", "badger", "raccoon", "moose", "hedgehog", "skunk", "bison",
              "hyena", "walrus"],
    "creature": ["ghost", "dragon", "vampire", "zombie", "giant", "troll", "goblin", "fairy", "mermaid", "unicorn",
                 "ogre", "elf"],
}
VERBS = ["followed", "pushed", "touched", "covered", "reached", "passed", "replaced", "joined", "faced", "moved",
         "carried", "watched", "matched", "crushed", "guarded", "dropped"]
FRONTS = ["", "they said ", "we heard that ", "it seems "]
ACTIVE, PASSIVE = "the {a} {v} the {b}", "the {b} was {v} by the {a}"
TAIL = " today"
VOICES = ("active", "passive")
NB = 96
N_OLD = 576                         # the forward test's words come first in the list of nouns, in stored order
SHARED_RINGS, TEST_RINGS = 4, 2
N_SHARED, N_TEST = SHARED_RINGS * 2 * NB, TEST_RINGS * NB
CHECK_EVENT = ("river", "touched", "window")    # nouns in no word set


def new_nouns() -> list:
    return [w for k in NEW_KINDS.values() for w in k]


def words() -> list:
    """The forward test's 576 words, then the 96 new nouns."""
    sets = fw.word_sets()
    return [w for s in ("J", "N", "R") for w in sets[s]] + new_nouns()


def shared_nouns() -> np.ndarray:
    """Positions of the 192 anchor nouns: June's anchors, then the forward test's new-kind anchors."""
    return np.concatenate([np.arange(NB), np.arange(NB) + 2 * NB])


def vocabulary() -> np.ndarray:
    """The 288 nouns the receiver chooses among: the 96 new ones, then June's and the forward test's 192 others."""
    return np.concatenate([np.arange(NB) + N_OLD, np.arange(NB) + NB, np.arange(NB) + 3 * NB])


def _rings(idx, n, tag):
    out = []
    for i in range(n):
        p = np.asarray(idx)[np.random.default_rng([SEED, tag, i]).permutation(len(idx))]
        out.append(np.stack([p, np.roll(p, -1)], axis=1))
    return np.concatenate(out)


def _verbs(n, tag):
    return (np.arange(n) % len(VERBS))[np.random.default_rng([SEED, tag, 99]).permutation(n)]


def events() -> tuple:
    """(shared, test): integer rows (who acts, who is acted on, verb)."""
    out = []
    for idx, rings, tag in ((shared_nouns(), SHARED_RINGS, 1), (np.arange(NB) + N_OLD, TEST_RINGS, 2)):
        p = _rings(idx, rings, tag)
        out.append(np.concatenate([p, _verbs(len(p), tag)[:, None]], axis=1))
    return tuple(out)


def tellings(ev) -> np.ndarray:
    """Every event in both voices: rows (who acts, who is acted on, verb, voice), all actives first."""
    return np.concatenate([np.concatenate([ev, np.full((len(ev), 1), v)], axis=1) for v in (0, 1)])


def texts(a: str, v: str, b: str, voice: int) -> list:
    core = (ACTIVE, PASSIVE)[voice].format(a=a, v=v, b=b)
    return [f + core + TAIL for f in FRONTS]


def sha() -> str:
    """One hash over all of it: the extraction records it, the scoring checks it."""
    s, t = events()
    x = "\n".join(words()) + repr(VERBS) + repr(FRONTS) + ACTIVE + PASSIVE + TAIL + repr(s.tolist()) + repr(t.tolist())
    return hashlib.sha256(x.encode("utf-8")).hexdigest()
