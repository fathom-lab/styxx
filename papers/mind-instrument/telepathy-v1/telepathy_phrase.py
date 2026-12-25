"""TELEPATHY v1, the phrase receiver: it learns how the sender's states are built from words, then asks which
two words would have built the state it was sent.

The two-word study turned a model's state for "a X and a Y together" into the mean of two word states with a map
fitted at the sender, sent that point, and had the receiver peel it. Both words came back 0.199 of the time. This
receiver uses the same 576 shared phrases of anchor words the other way round.

**What crosses.** Distances only. The handshake is the table of distances among the sender's own states for the 576
anchor phrases, and which two of its anchors each phrase holds. A message is one state's distances to those 576
states. The sender fits nothing.

**What the receiver does.**

1. `embed`: from the distances it draws the sender's phrase space, up to a turn (classical scaling), and places
   the message in it.
2. `learn`: through the found dictionary it knows its OWN states for the words in each phrase. It fits how a
   phrase's place depends on the first word and on the second, one linear part each (kernel ridge). Every phrase
   is also predicted from a fit that saw neither of its words, and the errors of those predictions say which
   directions of the sender's space can be trusted.
3. `read`: it predicts the place of all 82,656 ordered pairs of its own 288 other words and scores each by its
   error-weighed distance to the message. The nearest is the answer, first word and second word in order.
4. A chorus is the sum of the scores from several senders who read the same phrase.

No test word is in any anchor phrase. numpy only.
"""
from __future__ import annotations

import numpy as np

RIDGE = 1.0                 # times the mean of the kernel's diagonal
SHRINK = 0.2                # share of the mean error added to every direction of the error table
RANK = 560                  # directions of the sender's phrase space kept (576 centred states span 575)
FOLDS = 8
FOLD_SEED = 0


def distances(X, Y):
    """Plain distances between two sets of states, from inner products."""
    X, Y = np.asarray(X, dtype=np.float64), np.asarray(Y, dtype=np.float64)
    return np.sqrt(np.maximum(0.0, (X ** 2).sum(1)[:, None] + (Y ** 2).sum(1)[None] - 2.0 * X @ Y.T))


def embed(table, messages, rank=RANK):
    """Coordinates of the sender's phrases and of the messages, from distances alone. The table's own mean is the
    origin; the coordinates are the sender's space turned in a way the receiver cannot know and does not need."""
    D2, M2 = np.asarray(table) ** 2, np.asarray(messages) ** 2
    m = D2.mean(0)
    G = -0.5 * (D2 - m[None] - m[:, None] + m.mean())
    B = -0.5 * (M2 - M2.mean(1, keepdims=True) - m[None] + m.mean())
    w, V = np.linalg.eigh((G + G.T) / 2.0)
    keep = np.argsort(-w)[:min(rank, int((w > 1e-9 * w.max()).sum()))]
    w, V = w[keep], V[:, keep]
    return V * np.sqrt(w), B @ V / np.sqrt(w)


def word_folds(n_anchors, seed=FOLD_SEED):
    f = np.empty(n_anchors, dtype=int)
    f[np.random.default_rng(seed).permutation(n_anchors)] = np.arange(n_anchors) % FOLDS
    return f


def _solve(K, Y, ridge):
    return np.linalg.solve(K + ridge * np.trace(K) / len(K) * np.eye(len(K)), Y)


def learn(Y, own, phrases, ridge=RIDGE, shrink=SHRINK):
    """How the sender's phrase places depend on the receiver's own words. `own`: the receiver's unit anchors in the
    SENDER's order (through the dictionary); `phrases`: (n, 2) sender anchor positions, first then second."""
    a, b = phrases[:, 0], phrases[:, 1]
    K = own @ own.T
    K = K[np.ix_(a, a)] + K[np.ix_(b, b)]
    f = word_folds(len(own))[phrases]
    E = np.zeros_like(Y)
    for g in range(FOLDS):
        out = (f == g).any(1)
        k, mu = ~out, Y[~out].mean(0)
        E[out] = Y[out] - mu - K[np.ix_(out, k)] @ _solve(K[np.ix_(k, k)], Y[k] - mu, ridge)
    S = E.T @ E / len(E)
    S += shrink * np.trace(S) / len(S) * np.eye(len(S))
    L = np.linalg.cholesky(np.linalg.inv(S))
    mu = Y.mean(0)
    C = _solve(K, Y - mu, ridge) @ L
    return {"mean": mu, "L": L, "first": own[a].T @ C, "second": own[b].T @ C,
            "explained_left_out": float(1.0 - (E ** 2).sum() / ((Y - mu) ** 2).sum())}


def read(model, z, words):
    """Scores of every ordered pair of the receiver's words for each message: (messages, words, words), larger is
    nearer. A word is never paired with itself."""
    p, q = words @ model["first"], words @ model["second"]
    z = (z - model["mean"]) @ model["L"]
    n = (p ** 2).sum(1)[:, None] + (q ** 2).sum(1)[None] + 2.0 * p @ q.T
    S = 2.0 * ((z @ p.T)[:, :, None] + (z @ q.T)[:, None, :]) - n[None] - (z ** 2).sum(1)[:, None, None]
    i = np.arange(len(words))
    S[:, i, i] = -np.inf
    return S


def best(S):
    """The nearest ordered pair for each message."""
    k = S.reshape(len(S), -1).argmax(1)
    return np.stack([k // S.shape[2], k % S.shape[2]], axis=1)


def marks(picks, sent):
    """Shares of messages whose first word, second word and whole ordered pair are right; and how often both words
    are there but the wrong way round."""
    f, s = picks[:, 0] == sent[:, 0], picks[:, 1] == sent[:, 1]
    sw = (picks[:, 0] == sent[:, 1]) & (picks[:, 1] == sent[:, 0])
    return {"first": float(f.mean()), "second": float(s.mean()), "whole": float((f & s).mean()), "swapped": float(sw.mean())}
