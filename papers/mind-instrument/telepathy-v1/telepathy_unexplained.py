"""TELEPATHY v1, nothing explained: the receiver works out by itself what the sender's sentences say.

In the words-first study (`telepathy_swap.py`) the two models shared 1,536 sentences, and for each one the receiver was told
which anchor words, verb and voice it has. Here it is told nothing about any sentence. Each model has read a list. The
sender's list arrives as distances only, in an order that says nothing, and the two lists may be the same, or overlap in a
part that nobody points out. The receiver knows what the sentences of its OWN list say, as any reader does. It

1. **mends the dictionary of anchors** (`mend`): the swapped words, once named, say how far every anchor is from thousands
   of words in both models, and that settles which anchor is which;
2. **guesses which of its own sentences each of the sender's is** (`match`), from how far each lies from the anchors, and
   goes on from the surest guesses: they give a turn between the two models, and a reading of the sender's sentences in the
   sender's own words, and the next guess has to please both;
3. **teaches itself** (`teach`): it learns to read the sender from the guesses it trusts, reads every sentence of the
   sender's list with a reader that has not used it, keeps the guess where the sentence bears it out, and otherwise takes
   its own reading, also of sentences it has never read itself; and again.

What comes out is a label for every sentence of the sender's list, which `telepathy_swap.py` then learns from, unchanged.

numpy only.
"""
from __future__ import annotations

import numpy as np

import telepathy_phrase as tp
import telepathy_sentence as ts
import telepathy_swap as sw

STEPS, ROUNDS, FOLDS = 14, 7, 5     # of guessing, of teaching, and the parts a guess is checked across
FLOOR = 80                          # never go on from fewer sentences than this
SURE_FROM, OWN_FROM = 3, 5          # the steps from which only sure guesses, and the sender's own words, count
OWN_WEIGHT = 0.5
TURN, FIT, TEACH = 150, 300, 700    # directions used by the turn, by the sender's own words in `match`, and in `teach`


def _unit(X):
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def _middle(D):
    """Products about the two sets' own middles, from the distances between them."""
    q = -0.5 * np.asarray(D, dtype=np.float64) ** 2
    return q - q.mean(0) - q.mean(1, keepdims=True) + q.mean()


def towards(sentences, anchors, across, ridge=0.1):
    """Where each sentence lies among the anchors: its cosines to them, both seen from their own middle, evened out so that
    anchors that say the same count once. `sentences`, `anchors`: distances inside each set; `across`: between them."""
    P = _middle(across) / np.sqrt(np.diag(_middle(sentences)))[:, None] / np.sqrt(np.diag(_middle(anchors)))[None]
    P = (P - P.mean(0)) / P.std(0)
    s, V = np.linalg.svd(P, full_matrices=False)[1:]
    return P @ (V.T / np.sqrt(s ** 2 + ridge * (s ** 2).mean())) @ V


def against(C, k=10):
    """Scores against the ten best of their row and of their column, so that nothing is everyone's neighbour."""
    D = 2.0 * C - np.sort(C, 1)[:, -k:].mean(1)[:, None] - np.sort(C, 0)[-k:].mean(0)[None]
    return D / D.std()


def split(x):
    """The value that best parts `x` into a low and a high group (Otsu)."""
    x = np.sort(x)
    n, c = len(x), np.cumsum(x)
    i = np.arange(1, n)
    low, high = c[:-1] / i, (c[-1] - c[:-1]) / (n - i)
    return float(x[1 + int(np.argmax(i * (n - i) * (high - low) ** 2))])


def one_to_one(C):
    """For each row a column of its own, the row that is clearest first."""
    C, out = C.copy(), np.full(len(C), -1)
    for _ in range(len(C)):
        t = np.partition(C, -2, axis=1)
        j = int(np.where(out < 0, t[:, -1] - t[:, -2], -np.inf).argmax())
        out[j] = int(C[j].argmax())
        C[:, out[j]] = -1e9
    return out


def mend(names, sender, receiver, pi, rounds=3):
    """The dictionary of anchors, mended. `names(pi)`: scores of the receiver's words (columns) for the entries of the
    sender's list (rows) under a dictionary. `sender`, `receiver`: distances of the entries, and of the words, to each
    side's own anchors. `pi[i]`: which of the receiver's anchors the sender's anchor i is."""
    def column(X):
        X = X - X.mean(1, keepdims=True)
        X = X - X.mean(0)
        return X / np.linalg.norm(X, axis=0)
    for _ in range(rounds):
        S = names(pi)
        to, back = S.argmax(1), S.argmax(0)
        k = np.flatnonzero(back[to] == np.arange(len(to)))
        new = one_to_one(against(column(sender[k]).T @ column(receiver[to[k]])))
        if (new == pi).all():
            break
        pi = new
    return pi


def _spots(m, tell):
    f, l = ts._named(tell)
    return m["first"][f] + m["last"][l] + m["rest"][tell[:, 2], tell[:, 3]]


def match(Pa, Pb, A, B, G, tell, n_verbs, rng):
    """`Pa`, `Pb`: both lists' places among the anchors, columns in the sender's order. `A`, `B`: places of the sentences in
    each model. `G`: products among the sender's anchor nouns. `tell`: what the receiver's sentences say, in the sender's
    anchors. Returns for every sentence of the sender the receiver's sentence it is taken for, how sure that is (-9 where
    the choice is not mutual), and the sentences the last step went on from."""
    n, I = len(A), np.arange(len(A))
    C = against(_unit(Pa) @ _unit(Pb).T)
    for it in range(STEPS):
        pi, back = C.argmax(1), C.argmax(0)
        mu = np.flatnonzero(back[pi] == I)
        if it >= SURE_FROM and len(mu) > FLOOR:
            s = C[mu, pi[mu]]
            mu = mu[s >= min(split(s), np.sort(s)[-FLOOR])]
        if len(mu) < FLOOR:
            mu = np.argsort(-C.max(1))[:FLOOR]
        k = min(TURN, 20 + 6 * it, max(20, len(mu) // 2), A.shape[1], B.shape[1])
        fold = rng.integers(FOLDS, size=n)
        turned, own = np.zeros((n, k)), np.zeros((n, len(B)))
        for g in range(FOLDS):                              # no sentence is judged by a fit that used it
            i, h = mu[fold[mu] != g], fold == g
            U, _, V = np.linalg.svd(A[i, :k].T @ B[pi[i], :k])
            turned[h] = A[h, :k] @ (U @ V)
            if it >= OWN_FROM:
                m = sw.learn(A[i, :FIT], G, G, tell[pi[i]], n_verbs)
                T = _spots(m, tell)
                own[h] = 2.0 * ((A[h, :FIT] - m["mean"]) @ m["L"]) @ T.T - (T ** 2).sum(1)
        C = against(_unit(turned) @ _unit(B[:, :k]).T)
        if it >= OWN_FROM:
            C = against(C + OWN_WEIGHT * against(own - own.mean(1, keepdims=True)))
    pi, back = C.argmax(1), C.argmax(0)
    return pi, np.where(back[pi] == I, C[I, pi], -9.0), mu


def _read(m, Y):
    """The best label for each place among all the anchor nouns, verbs and voices, and how far the place is from it."""
    Z = ((Y - m["mean"]) @ m["L"]).astype(np.float32)
    F, B, n = m["first"], m["last"], len(m["first"])
    N = (F ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None] + 2.0 * F @ B.T
    N[np.arange(n), np.arange(n)] = np.inf
    top, out = np.full(len(Z), -np.inf), np.zeros((len(Z), 4), dtype=int)
    for v in range(m["rest"].shape[1]):
        for w in range(len(m["rest"])):
            t = Z - m["rest"][w, v]
            a, b, c = 2.0 * t @ F.T, 2.0 * t @ B.T, (t ** 2).sum(1)
            for i in range(len(Z)):
                T = a[i][:, None] + b[i][None] - N
                k = int(T.argmax())
                if T.flat[k] - c[i] > top[i]:
                    top[i] = T.flat[k] - c[i]
                    x, y = divmod(k, n)
                    out[i] = (x, y, w, v) if v == 0 else (y, x, w, v)
    return out, -top


def teach(A, G, guess, mutual, seeds, n_verbs, rng, rounds=ROUNDS, folds=4):
    """`guess`: the label of the sentence each was taken for. Returns a label for every sentence of the sender, and which of
    them kept the guess, that is, are taken to be on both lists."""
    n, A = len(A), A[:, :TEACH]
    use, label = seeds, guess.copy()
    for it in range(rounds):
        fold = rng.integers(folds, size=n)
        got, worse = np.empty((n, 4), dtype=int), np.empty(n)
        for g in range(folds):
            j, h = use[fold[use] != g], fold == g
            m = sw.learn(A[j], G, G, label[j], n_verbs)
            got[h], best = _read(m, A[h])
            worse[h] = (((A[h] - m["mean"]) @ m["L"] - _spots(m, guess[h])) ** 2).sum(1) - best
        worse = np.sqrt(np.maximum(worse, 0.0))             # how much worse the guess explains the sentence than the reading
        keep = mutual & (worse <= split(worse[mutual]))
        label = np.where(keep[:, None], guess, got)
        use = np.flatnonzero(keep) if it == 0 else np.arange(n)
    return label, keep
