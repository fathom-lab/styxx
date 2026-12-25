"""TELEPATHY v1, words first, then sentences: the sentence receiver (`telepathy_sentence.py`, its form `order`) for two
models that have swapped their words one at a time beforehand.

In the sentence study the receiver guessed, from its OWN states for single words, how the sender writes a noun into a
sentence. Here the sender first sends its words: each one's distances to its anchors, in an order of its own that says
nothing. The receiver

1. **names** every entry of that list, with the whole-vocabulary receiver (`telepathy_vocab.py`);
2. fits how the sender's place for a shared telling depends on the SENDER's own words in it, which it now holds;
3. finds which two entries of the sender's list, which verb and which voice would have made the message, and says the
   names it gave those entries.

What the receiver adds of its own is the dictionary of anchors and the names. All that crosses is distances, and for each
shared telling which anchors, verb and voice it has.

numpy only.
"""
from __future__ import annotations

import numpy as np

import telepathy_phrase as tp
import telepathy_sentence as ts

VERB, VOICE, VERB_IN_VOICE = ts.VERB, ts.VOICE, ts.VERB_IN_VOICE
SHORT, LONG = 150, 1000             # entries a side looked at while the verb and the voice are open, and after


def learn(Y, G, W, tellings, n_verbs, ridge=tp.RIDGE, shrink=tp.SHRINK):
    """`Y`: places of the shared tellings. `G`: products among the anchor nouns; `W`: products of every word that may be
    named with those anchor nouns. `tellings`: rows (who, whom, verb, voice), nouns as positions in `G`. Returns every
    word's part of a place when it is named first and when it is named last, in the trusted directions."""
    f, l = ts._named(tellings)
    verb = tellings[:, 2][:, None] == tellings[:, 2][None]
    voice = tellings[:, 3][:, None] == tellings[:, 3][None]
    K = G[np.ix_(f, f)] + G[np.ix_(l, l)] + VERB * verb + VOICE * voice + VERB_IN_VOICE * (verb & voice)
    fold = tp.word_folds(len(G))[tellings[:, :2]]
    E = np.zeros_like(Y)
    for g in range(tp.FOLDS):
        out = (fold == g).any(1)
        k, mu = ~out, Y[~out].mean(0)
        E[out] = Y[out] - mu - K[np.ix_(out, k)] @ tp._solve(K[np.ix_(k, k)], Y[k] - mu, ridge)
    S = E.T @ E / len(E)
    S += shrink * np.trace(S) / len(S) * np.eye(len(S))
    L = np.linalg.cholesky(np.linalg.inv(S))
    mu = Y.mean(0)
    C = tp._solve(K, Y - mu, ridge) @ L
    first, last = np.zeros((len(G), Y.shape[1])), np.zeros((len(G), Y.shape[1]))
    np.add.at(first, f, C)
    np.add.at(last, l, C)
    rest = np.empty((n_verbs, 2, Y.shape[1]))
    for w in range(n_verbs):
        for v in (0, 1):
            a, b = tellings[:, 2] == w, tellings[:, 3] == v
            rest[w, v] = (VERB * a + VOICE * b + VERB_IN_VOICE * (a & b)) @ C
    return {"mean": mu, "L": L, "first": (W @ first).astype(np.float32), "last": (W @ last).astype(np.float32),
            "rest": rest.astype(np.float32),
            "explained_left_out": float(1.0 - (E ** 2).sum() / ((Y - mu) ** 2).sum())}


def read(models, places, orders=None):
    """The best (who, whom, verb, voice) for each message, over one sender or several heard together. Words are positions
    in each model's own list; `orders[k][i]` is the entry of sender k's list that carries word i, when the lists differ.
    Every verb and voice is tried on the `SHORT` nearest entries a side, then the best of them on the `LONG` nearest."""
    N = near_first = near_last = 0.0
    n_verbs = models[0]["rest"].shape[0]
    for k, (m, z) in enumerate(zip(models, places)):
        F, B = (m[x] if orders is None else m[x][orders[k]] for x in ("first", "last"))
        z = ((z - m["mean"]) @ m["L"]).astype(np.float32)
        rest = m["rest"].reshape(2 * n_verbs, -1)
        f2, b2 = (F ** 2).sum(1), (B ** 2).sum(1)
        N = N + 2.0 * F @ B.T
        # what an entry adds on its own, (messages, verb and voice, entries), and the part no entry changes
        near_first = near_first + 2.0 * (z @ F.T)[:, None] - 2.0 * (rest @ F.T)[None] - f2
        near_last = near_last + 2.0 * (z @ B.T)[:, None] - 2.0 * (rest @ B.T)[None] - b2
        c = (z ** 2).sum(1)[:, None] - 2.0 * z @ rest.T + (rest ** 2).sum(1)[None]
        both = c if k == 0 else both + c
    n = len(N)
    i = np.arange(n)
    N[i, i] = np.inf                                                # a noun never does anything to itself
    few, many = min(SHORT, n), min(LONG, n)

    def pairs(a, b, size):
        p, q = (np.argpartition(-x, size - 1)[:size] for x in (a, b))
        T = a[p][:, None] + b[q][None] - N[np.ix_(p, q)]
        k = int(T.argmax())
        return float(T.flat[k]), int(p[k // size]), int(q[k % size])
    out = np.zeros((len(places[0]), 4), dtype=int)
    for s in range(len(out)):
        h = int(np.argmax([pairs(near_first[s, h], near_last[s, h], few)[0] - both[s, h] for h in range(2 * n_verbs)]))
        _, x, y = pairs(near_first[s, h], near_last[s, h], many)
        w, v = divmod(h, 2)
        out[s] = (x, y, w, v) if v == 0 else (y, x, w, v)
    return out
