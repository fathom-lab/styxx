"""TELEPATHY v1, scenes: the words-first receiver (`telepathy_swap.py`) for a sentence with three nouns, "the painter
pushed the bottle near the temple today".

The sender's place for a shared scene is fitted on the sender's own words for the noun that acts, the one acted on and the
one it happens near, one linear part each, with a part for the verb and one for the opening. Errors are weighed by scenes
none of whose three nouns the fit has seen. The ridge, the floor and the folds are the sentence study's.

There are 138 billion ordered threes of 5,175 words, so not every one is looked at: the reader tries every verb with the
`FEW` nearest words a slot, takes the best verb with the `MANY` nearest, and then lets each slot in turn choose again
among all the words until nothing changes.

numpy only.
"""
from __future__ import annotations

import numpy as np

import telepathy_phrase as tp

VERB, OPENING = 0.5, 0.25
FEW, MANY, ROUNDS = 24, 120, 5
SLOTS = 3


def learn(Y, G, W, scenes, n_verbs, n_openings=4, ridge=tp.RIDGE, shrink=tp.SHRINK):
    """`Y`: places of the shared scenes. `G`, `W`: products among the anchor nouns, and of every word with them. `scenes`:
    rows (who, whom, near what, verb, opening), nouns as positions in `G`."""
    n = scenes[:, :SLOTS]
    verb = scenes[:, 3][:, None] == scenes[:, 3][None]
    opening = scenes[:, 4][:, None] == scenes[:, 4][None]
    K = sum(G[np.ix_(n[:, j], n[:, j])] for j in range(SLOTS)) + VERB * verb + OPENING * opening
    fold = tp.word_folds(len(G))[n]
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
    parts = []
    for j in range(SLOTS):
        c = np.zeros((len(G), Y.shape[1]))
        np.add.at(c, n[:, j], C)
        parts.append((W @ c).astype(np.float32))
    return {"mean": mu, "L": L, "parts": parts,
            "verb": np.stack([VERB * C[scenes[:, 3] == v].sum(0) for v in range(n_verbs)]).astype(np.float32),
            "opening": np.stack([OPENING * C[scenes[:, 4] == o].sum(0) for o in range(n_openings)]).astype(np.float32),
            "explained_left_out": float(1.0 - (E ** 2).sum() / ((Y - mu) ** 2).sum())}


def read(models, places, opening=None, orders=None):
    """(who, whom, near what, verb) for each message, over one sender or several heard together. `opening`: the wording's
    opening, or None for a mean over all of them. `orders[k][i]`: the entry of sender k's list that carries word i."""
    heard = []
    for k, (m, z) in enumerate(zip(models, places)):
        P = [p if orders is None else p[orders[k]] for p in m["parts"]]
        z = ((z - m["mean"]) @ m["L"]).astype(np.float32)
        z = z - (m["opening"].mean(0) if opening is None else m["opening"][opening])
        heard.append((P, z, m["verb"]))
    n_verbs, n = len(heard[0][2]), len(heard[0][0][0])
    # near[j][s, v, i]: what word i adds in slot j of message s with verb v, larger is nearer; both[s, v]: the rest
    near = [sum(2.0 * (z @ P[j].T)[:, None] - 2.0 * (V @ P[j].T)[None] - (P[j] ** 2).sum(1) for P, z, V in heard)
            for j in range(SLOTS)]
    both = sum((z ** 2).sum(1)[:, None] - 2.0 * z @ V.T + (V ** 2).sum(1)[None] for _, z, V in heard)

    def meet(i, j, a, b):
        """Twice the products of the words `a` in slot i with the words `b` in slot j."""
        return sum(2.0 * P[i][a] @ P[j][b].T for P, _, _ in heard)

    def best(s, v, size):
        t = [np.argpartition(-near[j][s, v], size - 1)[:size] if size < n else np.arange(n) for j in range(SLOTS)]
        x = [near[j][s, v][t[j]] for j in range(SLOTS)]
        ab, ac, bc = (meet(i, j, t[i], t[j]) for i, j in ((0, 1), (0, 2), (1, 2)))
        for M, i, j in ((ab, 0, 1), (ac, 0, 2), (bc, 1, 2)):
            M[t[i][:, None] == t[j][None]] = np.inf                     # three different nouns
        T = (x[0][:, None] + x[1][None] - ab)[:, :, None] - ac[:, None, :] - bc[None] + x[2]
        k = np.unravel_index(int(T.argmax()), T.shape)
        return float(T[k]), [int(t[j][k[j]]) for j in range(SLOTS)]

    few, many = min(FEW, n), min(MANY, n)
    out = np.zeros((len(both), 4), dtype=int)
    for s in range(len(out)):
        v = int(np.argmax([best(s, h, few)[0] - both[s, h] for h in range(n_verbs)]))
        w = best(s, v, many)[1]
        for _ in range(ROUNDS):
            was = list(w)
            for j in range(SLOTS):
                rest = [i for i in range(SLOTS) if i != j]
                x = near[j][s, v] - sum(meet(j, i, slice(None), [w[i]])[:, 0] for i in rest)
                x[[w[i] for i in rest]] = -np.inf
                w[j] = int(x.argmax())
            if w == was:
                break
        out[s] = (*w, v)
    return out


def marks(got, sent):
    """Shares of messages: each noun in its place, all three, the verb, everything; and how many of the three are right."""
    hit = got[:, :SLOTS] == sent[:, :SLOTS]
    v = got[:, 3] == sent[:, 3]
    return {"who": float(hit[:, 0].mean()), "whom": float(hit[:, 1].mean()), "near": float(hit[:, 2].mean()),
            "nouns": float(hit.all(1).mean()), "two_or_more": float((hit.sum(1) >= 2).mean()), "verb": float(v.mean()),
            "whole": float((hit.all(1) & v).mean())}
