"""Telepathy v1, ask: a receiver that asks to hear it again, the other way round.

`telepathy_sure.py` says which new messages the receiver has understood. For most of them it stays silent. People in that place
say "say that again?", and get the same thing in other words. Here the receiver does so. Where it is not sure of a message it
asks the strangers for the other telling of the same event: the passive if it heard the active, the active if it heard the
passive. Then it reads the two together (`read_twice`): who, whom and the verb are the same in both, the voice is the other one,
and the noun that stood last, which is the easy one, stands first now, so each noun is once in the easy place.

After that it is sure by the same rule as before, or it says that it still is not. Nothing it asks for tells it what a message
says. An answer that belongs to another question must leave it unsure.
"""
from __future__ import annotations

import numpy as np

import telepathy_sure as ts

HEARD = 2                                               # in how many of the other events each noun of a sure one is heard


def _parts(models, places, orders):
    """What every noun in the first place, every noun in the last place and every verb in each voice add to the score of each
    message, over all the strangers, and what two nouns take off together."""
    N = first = last = rest_ = 0.0
    for m, z, o in zip(models, places, orders):
        F, B, rest = m["first"][o], m["last"][o], m["rest"].reshape(2 * m["rest"].shape[0], -1)
        z = ((z - m["mean"]) @ m["L"]).astype(np.float32)
        N = N + 2.0 * F @ B.T
        first = first + 2.0 * (z @ F.T)[:, None] - 2.0 * (rest @ F.T)[None] - (F ** 2).sum(1)
        last = last + 2.0 * (z @ B.T)[:, None] - 2.0 * (rest @ B.T)[None] - (B ** 2).sum(1)
        rest_ = rest_ - (z ** 2).sum(1)[:, None] + 2.0 * z @ rest.T - (rest ** 2).sum(1)[None]
    return N, first, last, rest_


def read_twice(models, places, answers, orders, few=60, many=300):
    """`telepathy_trust.read_sure`, of messages heard in both voices. `places`: where the strangers' first tellings lie, `answers`:
    where their second ones do. The voice it gives is that of the first telling."""
    N, f1, l1, r1 = _parts(models, places, orders)
    _, f2, l2, r2 = _parts(models, answers, orders)
    N = N + N.T
    np.fill_diagonal(N, np.inf)
    out, clear = np.zeros((len(f1), 4), dtype=int), np.zeros(len(f1))
    H = f1.shape[1]
    for s in range(len(out)):
        def pairs(h, k):                                    # h ^ 1: the same verb in the other voice
            x, y = f1[s, h] + l2[s, h ^ 1], l1[s, h] + f2[s, h ^ 1]
            p, q = (np.argpartition(-u, k - 1)[:k] for u in (x, y))
            return p, q, x[p][:, None] + y[q][None] - N[np.ix_(p, q)] + r1[s, h] + r2[s, h ^ 1]
        k = min(few, len(N))
        by = np.array([pairs(h, k)[2].max() for h in range(H)])
        h = int(by.argmax())
        p, q, T = pairs(h, min(many, len(N)))
        i, j = np.unravel_index(T.argmax(), T.shape)
        clear[s] = T[i, j] - max(np.partition(T.ravel(), -2)[-2], np.delete(by, h).max())
        w, v = divmod(h, 2)
        out[s] = (p[i], q[j], w, v) if v == 0 else (q[j], p[i], w, v)
    return out, clear


def sure(together, clear, halves, singles, latest):
    """`telepathy_sure.sure`, with the nouns counted over `latest`: one reading for each event, the newest it has."""
    def same(x):
        return (x == together).all(1)
    n = latest[:, :2]
    others = ~np.eye(len(n), dtype=bool)
    uses = np.array([[((n == x).any(1) & o).sum() for x in g[:2]] for g, o in zip(together, others)])
    return (np.all([same(h) for h in halves], axis=0) & np.any([same(s) for s in singles], axis=0)
            & (uses.min(1) >= HEARD) & (clear >= ts.CLEAR))


def talk(once, twice):
    """One talk: what the receiver takes every event to be in the end, what it is sure of at once, and what after asking.
    `once` and `twice`: the reading together, how clear it is, the two by halves and the ones by each stranger alone, of the first
    telling and of both tellings."""
    at_once = sure(*once, once[0])
    said = np.where(at_once[:, None], once[0], twice[0])
    return said, at_once, ~at_once & sure(*twice, said)
