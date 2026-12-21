"""A search for the dictionary between two models that is told nothing about the word set. numpy only.

`telepathy_search.py` was told that the anchors come in 8 groups of 12. This one is told no design: not how
many groups there are, not their sizes, not whether there are groups at all. It reads two n x n distance
matrices.

  1. for each of several group counts k, each model's anchors are split into k groups from that model's own
     distances (plain k-means on coordinates rebuilt from the distance matrix; groups may be of any size);
  2. the two models' groups are paired by the agreement of their two k x k tables of mean distances between
     groups (every pairing for k up to 8; restarts of swap hill-climbing above that), and the best few
     pairings are kept;
  3. the paired groups act as landmarks: every anchor is described by its mean distance to each landmark,
     and the two models' anchors are matched one to one on those descriptions, with no restriction to
     groups; then June's refinement;
  4. the candidates with the highest agreement between the two distance matrices are annealed over swaps
     and refined again; the best of all candidates and June's own dictionary is returned. No choice reads a
     label.
"""
from __future__ import annotations

import itertools

import numpy as np

from telepathy_lib import lsa, translate_v0
from telepathy_search import agreement, anneal, mds, standardise

KS = (4, 6, 8, 12, 16)
TOP_PAIRINGS = 2            # pairings kept per k
ANNEAL_TOP = 2              # candidates annealed
SWEEPS = 300
KM_INITS, KM_ITERS = 8, 50
HILL_STARTS = 200
_PERMS = {}


def _perms(k: int) -> np.ndarray:
    if k not in _PERMS:
        _PERMS[k] = np.array(list(itertools.permutations(range(k))), dtype=np.int64)
    return _PERMS[k]


def kmeans_groups(D: np.ndarray, k: int, rng) -> np.ndarray:
    """k groups, of any sizes, from one model's distance matrix: k-means on MDS coordinates,
    farthest-point starts, the tightest of KM_INITS runs. Empty groups are refilled with the farthest point."""
    X = mds(D, min(2 * k, 32, D.shape[0] - 1))
    n = X.shape[0]
    best = (np.inf, None)
    for _ in range(KM_INITS):
        c = [int(rng.integers(n))]
        for _ in range(k - 1):
            d = np.min(((X[:, None, :] - X[c][None, :, :]) ** 2).sum(-1), axis=1)
            c.append(int(np.argmax(d)))
        cent = X[c].copy()
        lab = None
        for _ in range(KM_ITERS):
            d2 = (X * X).sum(1)[:, None] + (cent * cent).sum(1)[None, :] - 2.0 * X @ cent.T
            new = d2.argmin(1)
            for j in range(k):
                if not np.any(new == j):
                    far = int(np.argmax(d2[np.arange(n), new]))
                    new[far] = j
            if lab is not None and np.array_equal(new, lab):
                break
            lab = new
            cent = np.stack([X[lab == j].mean(0) for j in range(k)])
        tot = float(((X - cent[lab]) ** 2).sum())
        if tot < best[0]:
            best = (tot, lab.copy())
    return best[1]


def group_tables(D: np.ndarray, lab: np.ndarray, k: int) -> np.ndarray:
    """k x k table of mean distances between groups; on the diagonal the mean distance inside the group
    (0 for a group of one)."""
    M = np.zeros((k, k))
    for a in range(k):
        ia = np.where(lab == a)[0]
        for b in range(k):
            ib = np.where(lab == b)[0]
            sub = D[np.ix_(ia, ib)]
            if a == b:
                M[a, b] = sub.sum() / max(1, len(ia) * (len(ia) - 1))
            else:
                M[a, b] = sub.mean()
    return M


def _z(M: np.ndarray) -> np.ndarray:
    return (M - M.mean()) / (M.std() + 1e-12)


def pair_groups(MA: np.ndarray, MB: np.ndarray, rng, top: int = TOP_PAIRINGS) -> list:
    """The best few pairings sigma (group a of the sender <-> group sigma[a] of the receiver) by the
    agreement of the two tables. Exhaustive for k <= 8; above that, restarts of swap hill-climbing."""
    k = MA.shape[0]
    za, zb = _z(MA), _z(MB)
    if k <= 8:
        P = _perms(k)
        sc = np.einsum("ab,pab->p", za, zb[P[:, :, None], P[:, None, :]])
        return [P[i].copy() for i in np.argsort(-sc)[:top]]
    found = {}
    for s in range(HILL_STARTS):
        sig = rng.permutation(k)
        cur = float((za * zb[sig][:, sig]).sum())
        improved = True
        while improved:
            improved = False
            for a in range(k):
                for b in range(a + 1, k):
                    t = sig.copy()
                    t[[a, b]] = t[[b, a]]
                    v = float((za * zb[t][:, t]).sum())
                    if v > cur + 1e-12:
                        sig, cur, improved = t, v, True
        found[tuple(int(x) for x in sig)] = cur
    ranked = sorted(found.items(), key=lambda kv: -kv[1])[:top]
    return [np.array(s, dtype=np.int64) for s, _ in ranked]


def landmark_features(D: np.ndarray, lab: np.ndarray, order) -> np.ndarray:
    """n x k: each anchor's mean distance to each group (itself left out of its own group), z-scored over
    the whole table so two models' tables are comparable."""
    n = D.shape[0]
    F = np.zeros((n, len(order)))
    for j, g in enumerate(order):
        mem = lab == g
        s = D[:, mem].sum(1)
        cnt = np.full(n, float(mem.sum()))
        cnt[mem] -= 1.0                                  # D[i, i] = 0 adds nothing; do not count it
        F[:, j] = s / np.maximum(cnt, 1.0)
    return (F - F.mean()) / (F.std() + 1e-12)


def search(DA: np.ndarray, DB: np.ndarray, seed, v0=None, ks=KS) -> dict:
    """The dictionary (sender anchor -> receiver anchor) and how it was chosen."""
    rng = np.random.default_rng(seed)
    n = DA.shape[0]
    A, B = standardise(DA), standardise(DB)
    if v0 is None:
        v0 = translate_v0(DA, DB)
    cands = [("june", 0, np.asarray(v0, dtype=np.int64))]
    for k in ks:
        if k > n // 4:
            continue
        la, lb = kmeans_groups(DA, k, rng), kmeans_groups(DB, k, rng)
        MA, MB = group_tables(DA, la, k), group_tables(DB, lb, k)
        for sig in pair_groups(MA, MB, rng):
            fa = landmark_features(DA, la, list(range(k)))
            fb = landmark_features(DB, lb, list(sig))
            cost = (fa * fa).sum(1)[:, None] + (fb * fb).sum(1)[None, :] - 2.0 * fa @ fb.T
            pi = translate_v0(DA, DB, init=lsa(cost))
            cands.append(("landmarks", k, pi))
    scores = [agreement(A, B, p) for _, _, p in cands]
    order = np.argsort(-np.array(scores))
    for j in order[:ANNEAL_TOP]:
        p = anneal(A, B, cands[j][2], rng, sweeps=SWEEPS)
        p = translate_v0(DA, DB, init=p)
        cands.append((cands[j][0] + "+anneal", cands[j][1], p))
        scores.append(agreement(A, B, p))
    j = int(np.argmax(scores))
    return {"pi": cands[j][2], "agreement": scores[j], "agreement_june": scores[0],
            "chosen": cands[j][0], "chosen_k": cands[j][1], "n_candidates": len(cands)}
