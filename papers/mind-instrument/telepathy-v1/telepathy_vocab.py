"""TELEPATHY v1, the whole-vocabulary receiver.

The phrase receiver (`telepathy_phrase.py`) with one word in place of two. The sender fits nothing and sends distances:
its table among its own 288 anchor words, and for a message the word's distances to them. The receiver

1. draws the sender's space from the table, up to a turn, and places the message in it (`telepathy_phrase.embed`);
2. fits, through the found dictionary, where each of its OWN words would lie in that space (kernel ridge on 288 anchors),
   and learns from anchors it leaves out which directions of that space its predictions can be trusted in;
3. names the word of its own vocabulary whose predicted place is nearest, in those trusted directions.

It needs of its own words only their products with its own anchors. The ridge, the floor and the folds are the phrase
receiver's. numpy only.
"""
from __future__ import annotations

import numpy as np

import telepathy_phrase as tp


def products(near):
    """Products of unit vectors from their distances."""
    return 1.0 - np.asarray(near, dtype=np.float64) ** 2 / 2.0


def learn(table, G, W, ridge=tp.RIDGE, shrink=tp.SHRINK):
    """`table`: the sender's distances among its anchors. `G`: products among the receiver's anchors, in the SENDER's
    order (through the dictionary). `W`: products of the receiver's words with those anchors. Returns the predicted
    places of the words, ready to be compared with messages placed by `place`."""
    n = len(table)
    Y, _ = tp.embed(table, table[:1], n - 1)
    f = tp.word_folds(n)
    E = np.zeros_like(Y)
    for g in range(tp.FOLDS):
        o, k = f == g, f != g
        mu = Y[k].mean(0)
        E[o] = Y[o] - mu - G[np.ix_(o, k)] @ tp._solve(G[np.ix_(k, k)], Y[k] - mu, ridge)
    S = E.T @ E / n
    S += shrink * np.trace(S) / len(S) * np.eye(len(S))
    L = np.linalg.cholesky(np.linalg.inv(S))
    mu = Y.mean(0)
    return {"table": np.asarray(table), "mean": mu, "L": L, "words": W @ tp._solve(G, Y - mu, ridge) @ L,
            "explained_left_out": float(1.0 - (E ** 2).sum() / ((Y - mu) ** 2).sum())}


def scores(model, messages):
    """(messages, words), larger is nearer: minus the squared distance in the trusted directions, counted from the
    message's best word, which is 0."""
    z = (tp.embed(model["table"], messages, len(model["table"]) - 1)[1] - model["mean"]) @ model["L"]
    p = model["words"]
    S = 2.0 * z @ p.T - (p ** 2).sum(1)[None]
    return (S - S.max(1, keepdims=True)).astype(np.float32)


def short(table, messages, bits):
    """Messages in `bits` bits a number, on a grid both sides know: equal steps between the 0.005 and 0.995 points of the
    sender's own table, which the receiver holds already."""
    d = table[~np.eye(len(table), dtype=bool)]
    lo, hi = np.quantile(d, 0.005), np.quantile(d, 0.995)
    n = 2 ** bits
    return lo + (np.clip(np.floor((messages - lo) / (hi - lo) * n), 0, n - 1) + 0.5) * (hi - lo) / n


def ranks(S):
    """How many words score at least as well as the one sent (word i was sent in row i), itself aside."""
    t = np.diag(S)[:, None]
    return (S >= t).sum(1) - 1
