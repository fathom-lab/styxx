"""Telepathy v1, sure: a receiver that asks the strangers about each other.

`telepathy_trust.py` was right each time it said that it had understood a list, and it was sure of new messages that it had
wrong. It judged every stranger by itself. When several strangers send the same messages there is more to go by, and none of
it needs a label:

1. **How well each stranger is understood** (`how_well`). Two readings that are wrong are seldom wrong in the same way: there
   are thousands of nouns. So the share of nouns that two strangers' messages come out alike is about the share of the one that
   is right times the share of the other. With three strangers or more that settles every one of the shares.
2. **Which way round** (`lean_together`). A sentence that is active in one stranger's hands is active in the other's. So what is
   known of the voice of one list counts for all.
3. **Which new messages to be sure of** (`sure`). Three readings must say the same: the one with everything, and two that share
   nothing of the anchors from the start. One stranger alone must say it too. No other reading may lie near. And each of its
   nouns must have been heard in other messages: a word that is misheard is seldom misheard the same way twice, and in talk
   the words come back.
"""
from __future__ import annotations

import numpy as np

HEARD = 3                                               # in how many other messages each noun of a sure message is heard
CLEAR = 12.0                                            # how far the next best reading of a sure message has to lie


def places(heard):
    """The noun that stands first and the one that stands last, of messages given as who, whom, verb and voice."""
    i = np.arange(len(heard))
    return heard[i, heard[:, 3]], heard[i, 1 - heard[:, 3]]


def shares(M, rounds=400):
    """The numbers between 0 and 1 whose products come nearest to `M` off its diagonal."""
    a = np.full(len(M), 0.5)
    for _ in range(rounds):
        for i in range(len(a)):
            o = np.arange(len(a)) != i
            a[i] = np.clip(M[i, o] @ a[o] / max(a[o] @ a[o], 1e-9), 0, 1)
    return a


def how_well(heard):
    """For each stranger, what share of the first nouns and of the last nouns the receiver has right, by how the strangers
    agree. `heard`: what each stranger's messages, the same for all, were taken to say. With fewer than three it cannot tell."""
    if len(heard) < 3:
        return np.zeros((len(heard), 2))
    return np.stack([shares(np.array([[(x == y).mean() for y in X] for x in X])) for X in zip(*map(places, heard))], 1)


def lean_together(heard, leans):
    """How surely each list is the right way round, by all the strangers together."""
    v = np.stack([h[:, 3] for h in heard])
    alike = 2 * (v[:, None] == v[None]).mean(2) - 1
    return alike @ np.asarray(leans, dtype=np.float64)


def again(heard):
    """In how many other messages each of a message's two nouns is heard; the smaller of the two."""
    n = heard[:, :2]
    return np.min([(n[None] == n[:, k][:, None, None]).any(2).sum(1) - 1 for k in (0, 1)], axis=0)


def sure(together, clear, halves, singles):
    """Which messages to be sure of. `together`: what the strangers together are taken to say and `clear` how far the next best
    reading lies, `halves`: the same by the two readings that share no anchors, `singles`: what each stranger alone is taken to
    say."""
    def same(x):
        return (x == together).all(1)
    return (np.all([same(h) for h in halves], axis=0) & np.any([same(s) for s in singles], axis=0)
            & (again(together) >= HEARD) & (clear >= CLEAR))
