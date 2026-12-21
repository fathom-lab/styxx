"""A vote across a network of models on each pair's dictionary, and what the vote share says. numpy only.

Every ordered pair of models (a, b) has a dictionary found without labels (a's anchor i -> b's anchor).
For one pair the network offers many opinions on where a's anchor i lands in b:

  the pair's own dictionary a -> b, and the inverse of the one found b -> a;
  for every third model c: a -> c -> b, and the inverses b -> c -> a read backwards.

Each opinion is one vote. The voted dictionary is the one-to-one assignment with the most votes, and an
anchor's vote share is the fraction of opinions that agree with it. Nothing here reads a label: a model can
compute its side from dictionaries alone. Whether a high share means a right pairing is an empirical
question the study's plan gates.
"""
from __future__ import annotations

import numpy as np

from telepathy_lib import decode_scores, lsa


def vote(P: dict, names: list, n: int, pairs=None, hops=None) -> dict:
    """{(a, b): (voted dictionary, vote share per anchor, number of opinions)}.

    P[(a, b)] is the dictionary found for the ordered pair, for every ordered pair of `names`.
    `pairs` limits which pairs are voted on; `hops(a, b)` limits which third models may be used.
    """
    inv = {k: np.argsort(v) for k, v in P.items()}
    ar = np.arange(n)
    out = {}
    for (a, b) in (pairs if pairs is not None else list(P)):
        V = np.zeros((n, n))
        V[ar, P[(a, b)]] += 1.0
        V[ar, inv[(b, a)]] += 1.0
        tot = 2
        for c in (names if hops is None else hops(a, b)):
            if c in (a, b):
                continue
            V[ar, P[(c, b)][P[(a, c)]]] += 1.0
            V[ar, inv[(b, c)][inv[(c, a)]]] += 1.0
            tot += 2
        pi = lsa(-V)
        out[(a, b)] = (pi, V[ar, pi] / tot, tot)
    return out


def hide(P: dict, orders: dict) -> dict:
    """The same dictionaries with every model's anchors in its own private order:
    orders[m][p] is the true index held at private position p."""
    inv = {m: np.argsort(o) for m, o in orders.items()}
    return {(a, b): inv[b][pi[orders[a]]] for (a, b), pi in P.items()}


def unhide(pi: np.ndarray, a: str, b: str, orders: dict) -> np.ndarray:
    out = np.empty(len(pi), dtype=np.int64)
    out[orders[a]] = orders[b][pi]
    return out


def decode_subset(msgA: np.ndarray, profB: np.ndarray, pi: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """June's decode with the message cut down to the sender's anchors in `keep`."""
    idx = np.where(keep)[0]
    return decode_scores(msgA[:, idx], profB[:, pi[idx]], np.arange(len(idx)))


def auc(pos, neg) -> float:
    """The chance that a value drawn from pos is above one drawn from neg (ties count half)."""
    pos, neg = np.asarray(pos, dtype=np.float64), np.asarray(neg, dtype=np.float64)
    gt = (pos[:, None] > neg[None, :]).sum()
    eq = (pos[:, None] == neg[None, :]).sum()
    return float((gt + 0.5 * eq) / (len(pos) * len(neg)))


def _ranks(x) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="stable")
    r = np.empty(len(x))
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return r


def spearman(x, y) -> float:
    rx, ry = _ranks(x), _ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])
