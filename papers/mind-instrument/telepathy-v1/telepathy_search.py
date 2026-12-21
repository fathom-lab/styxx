"""A two-level search for the dictionary between two models: kinds first, then words. numpy only.

The sealed study beside this file (RESULT_telepathy_v1_2026_12_21.md) found that the true dictionary
outscores the one June's finder reaches in 80 of 80 cross-family pairs. This is a search built to reach it.

It reads two 96 x 96 distance matrices and nothing else. It is told that the anchors come in 8 groups of 12
(the battery's design, as June's matcher v1 was told). It is told no word, no group's name and no group's
members.

  1. each model's anchors are split into 8 groups of 12 from that model's own distances (balanced k-means on
     coordinates rebuilt from the distance matrix);
  2. all 40320 ways of pairing the two models' groups are scored by the agreement of the two 8 x 8 tables
     of mean distances between groups, and the best `topk` are kept;
  3. for each kept pairing, words are paired inside each pair of groups by their mean distances to the 8
     groups, then June's refinement, a short low-temperature annealing of swaps, and June's refinement again;
  4. among those candidates and the dictionary June's finder gives, the one with the highest agreement
     between the two distance matrices is returned. That choice reads no label.
"""
from __future__ import annotations

import itertools

import numpy as np

from telepathy_lib import lsa, translate_v0

K, G = 8, 12
PERMS = np.array(list(itertools.permutations(range(K))), dtype=np.int64)      # 40320 x 8
TOPK, SWEEPS, T0M, T1M = 6, 300, 0.3, 0.01
DIMS, INITS, ITERS = 16, 8, 25


def standardise(D: np.ndarray) -> np.ndarray:
    """Off-diagonal entries to mean 0 and variance 1; the diagonal to 0."""
    D = np.asarray(D, dtype=np.float64)
    n = D.shape[0]
    off = ~np.eye(n, dtype=bool)
    Z = (D - D[off].mean()) / (D[off].std() + 1e-12)
    Z[~off] = 0.0
    return Z


def agreement(A: np.ndarray, B: np.ndarray, pi: np.ndarray) -> float:
    """Mean product of the two standardised distance matrices at a dictionary: their correlation over
    ordered pairs of distinct anchors. The score the search climbs and is judged by."""
    n = A.shape[0]
    return float((A * B[pi][:, pi]).sum()) / (n * (n - 1))


def mds(D: np.ndarray, k: int) -> np.ndarray:
    D = np.asarray(D, dtype=np.float64)
    n = D.shape[0]
    J = np.eye(n) - 1.0 / n
    Gm = -0.5 * J @ (D ** 2) @ J
    w, V = np.linalg.eigh((Gm + Gm.T) / 2.0)
    idx = np.argsort(-w)[:k]
    return V[:, idx] * np.sqrt(np.maximum(w[idx], 0.0))


def balanced_groups(D: np.ndarray, rng) -> np.ndarray:
    """K groups of G anchors from one model's distance matrix: balanced k-means on MDS coordinates,
    farthest-point starts, the tightest of INITS runs."""
    X = mds(D, DIMS)
    n = X.shape[0]
    best = (np.inf, None)
    for _ in range(INITS):
        c = [int(rng.integers(n))]
        for _ in range(K - 1):
            d = np.min(((X[:, None, :] - X[c][None, :, :]) ** 2).sum(-1), axis=1)
            c.append(int(np.argmax(d)))
        cent = X[c]
        lab = None
        for _ in range(ITERS):
            cost = ((X[:, None, :] - cent[None, :, :]) ** 2).sum(-1)
            new = lsa(np.repeat(cost, G, axis=1)) // G            # every centre has G places
            if lab is not None and np.array_equal(new, lab):
                break
            lab = new
            cent = np.stack([X[lab == j].mean(0) for j in range(K)])
        tot = float(((X - cent[lab]) ** 2).sum())
        if tot < best[0]:
            best = (tot, lab.copy())
    return best[1]


def group_means(D: np.ndarray, lab: np.ndarray) -> np.ndarray:
    """K x K table: mean distance between two groups; on the diagonal, the mean distance inside a group."""
    M = np.zeros((K, K))
    off = ~np.eye(G, dtype=bool)
    for a in range(K):
        for b in range(K):
            sub = D[np.ix_(lab == a, lab == b)]
            M[a, b] = sub[off].mean() if a == b else sub.mean()
    return M


def anneal(A, B, init, rng, sweeps=SWEEPS, t0m=T0M, t1m=T1M) -> np.ndarray:
    """Annealing over swaps of two anchors' partners; returns the best dictionary seen. For each anchor in
    turn, one partner swap is drawn with probability proportional to exp(gain / T)."""
    n = A.shape[0]
    ar = np.arange(n)
    pi = np.array(init, dtype=np.int64).copy()
    Bp = B[pi][:, pi]
    F = float((A * Bp).sum())
    best = (F, pi.copy())
    ds = [np.abs(2 * ((A[r][None, :] - A) * (Bp - Bp[r][None, :])).sum(1)) for r in rng.integers(0, n, 20)]
    sc = float(np.median(np.concatenate(ds)))
    T0, T1 = sc * t0m, sc * t1m
    for sw in range(sweeps):
        T = T0 * (T1 / T0) ** (sw / max(1, sweeps - 1))
        for r in rng.permutation(n):
            X = A[r][None, :] - A
            Y = Bp - Bp[r][None, :]
            d = 2 * ((X * Y).sum(1) - X[:, r] * Y[:, r] - X[ar, ar] * Y[ar, ar])
            d[r] = 0.0
            w = np.exp((d - d.max()) / T)
            s = int(rng.choice(n, p=w / w.sum()))
            if s == r:
                continue
            pi[[r, s]] = pi[[s, r]]
            Bp[[r, s], :] = Bp[[s, r], :]
            Bp[:, [r, s]] = Bp[:, [s, r]]
            F += d[s]
            if F > best[0]:
                best = (F, pi.copy())
    return best[1]


def search(DA: np.ndarray, DB: np.ndarray, seed, v0=None) -> dict:
    """The dictionary (sender anchor -> receiver anchor) and how it was chosen."""
    rng = np.random.default_rng(seed)
    A, B = standardise(DA), standardise(DB)
    la, lb = balanced_groups(DA, rng), balanced_groups(DB, rng)
    MA, MB = group_means(DA, la), group_means(DB, lb)
    za = (MA - MA.mean()) / MA.std()
    zb = (MB - MB.mean()) / MB.std()
    sc = np.einsum("ab,pab->p", za, zb[PERMS[:, :, None], PERMS[:, None, :]])
    if v0 is None:
        v0 = translate_v0(DA, DB)
    cands = [("v0", np.asarray(v0, dtype=np.int64))]
    fa = np.stack([DA[:, la == c].mean(1) for c in range(K)], 1)
    for pidx in np.argsort(-sc)[:TOPK]:
        sig = PERMS[pidx]                                         # sender group a <-> receiver group sig[a]
        fb = np.stack([DB[:, lb == sig[c]].mean(1) for c in range(K)], 1)
        pi = np.empty(DA.shape[0], dtype=np.int64)
        for a in range(K):
            ia = np.where(la == a)[0]
            ib = np.where(lb == sig[a])[0]
            cost = ((fa[ia][:, None, :] - fb[ib][None, :, :]) ** 2).sum(-1)
            pi[ia] = ib[lsa(cost)]
        pi = translate_v0(DA, DB, init=pi)
        pi = anneal(A, B, pi, rng)
        pi = translate_v0(DA, DB, init=pi)
        cands.append(("groups", pi))
    scores = [agreement(A, B, p) for _, p in cands]
    j = int(np.argmax(scores))
    return {"pi": cands[j][1], "agreement": scores[j], "agreement_v0": scores[0], "chosen": cands[j][0],
            "chosen_rank": j, "groups_a": la, "groups_b": lb}
