"""TELEPATHY v1: the functions the study runs. numpy only.

Everything here works on two matrices per model, both built from distances between words inside that one
model: the 96 x 96 distances among its anchor words, and the 96 x 96 distances from each probe word to each
anchor word. No model, tokenizer, scipy or torch is loaded.

Ported, with the source named at each function:
  profiles, decode_scores      papers/mind-instrument/run_telepathy_v0.py (TELEPATHY v0, 2026-06-10)
  translate_v0                 papers/mind-instrument/run_gavagai_v0.py   (the v0 dictionary finder)
The ports replace scipy.optimize.linear_sum_assignment with `lsa` below, so the study runs where scipy is
absent. `run.py` proves the ports by re-deriving every row of the committed v0 receipt.
"""
from __future__ import annotations

import math

import numpy as np

NB = 96                     # anchor words
NP_ = 96                    # probe words
GROUP = 12                  # words per category, anchors and probes alike
MAX_IT = 50                 # v0 refinement cap (run_gavagai_v0.MAX_IT)


# ------------------------------------------------------------------ assignment

def lsa(cost) -> np.ndarray:
    """Minimum-cost assignment of a square matrix. Returns col, with row i assigned to column col[i].

    Shortest augmenting paths with potentials (the Hungarian method, O(n^3)). It returns an optimal
    assignment; where the optimum is unique this is the assignment scipy's linear_sum_assignment returns.
    """
    C = np.asarray(cost, dtype=np.float64)
    if C.ndim != 2 or C.shape[0] != C.shape[1]:
        raise ValueError("lsa needs a square matrix")
    if not np.all(np.isfinite(C)):
        raise ValueError("lsa needs finite costs")
    n = C.shape[0]
    u = np.zeros(n + 1)
    v = np.zeros(n + 1)
    p = np.zeros(n + 1, dtype=np.int64)        # p[j]: the row matched to column j (1-based); 0 is none
    way = np.zeros(n + 1, dtype=np.int64)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n + 1, np.inf)
        used = np.zeros(n + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            cur = C[i0 - 1] - u[i0] - v[1:]
            free = ~used[1:]
            better = free & (cur < minv[1:])
            minv[1:][better] = cur[better]
            way[1:][better] = j0
            cand = np.where(free, minv[1:], np.inf)
            j1 = int(np.argmin(cand)) + 1
            delta = cand[j1 - 1]
            u[p[used]] += delta
            v[used] -= delta
            minv[~used] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
    col = np.empty(n, dtype=np.int64)
    col[p[1:] - 1] = np.arange(n)
    return col


# ------------------------------------------------------------------ v0, ported

def profiles(R: np.ndarray):
    """(anchor distance matrix, probe-to-anchor distances) of one model. run_telepathy_v0.profiles."""
    bat, prob = R[:NB], R[NB:]
    mu = bat.mean(0)

    def prep(X):
        X = X - mu
        return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    b, p = prep(bat), prep(prob)
    bat_rdm = np.sqrt(np.maximum(0.0, ((b[:, None, :] - b[None, :, :]) ** 2).sum(-1)))
    msg = np.sqrt(np.maximum(0.0, ((p[:, None, :] - b[None, :, :]) ** 2).sum(-1)))
    return bat_rdm, msg


def decode_scores(msgA: np.ndarray, profB: np.ndarray, pi: np.ndarray) -> np.ndarray:
    """Score matrix (sent probe, receiver's candidate). run_telepathy_v0.decode_acc, up to its argmax.

    pi maps the sender's anchor i to the receiver's anchor pi[i]. Each message row is correlated with
    each of the receiver's own profiles, read through pi.
    """
    P = profB[:, pi]
    A = msgA - msgA.mean(1, keepdims=True)
    B = P - P.mean(1, keepdims=True)
    num = A @ B.T
    den = np.sqrt((A * A).sum(1))[:, None] * np.sqrt((B * B).sum(1))[None, :] + 1e-12
    return num / den


def read_scores(S: np.ndarray) -> dict:
    """The study's readings of one score matrix.

    top1, top5: v0's 96-way readings. kind: the decoded word is in the sent word's category (chance 1/8).
    within_kind: among the 12 candidates of the sent word's own category, the best-scored one is the sent
    word (chance 1/12). Categories are the 8 blocks of 12 consecutive probe words.
    """
    n = S.shape[0]
    truth = np.arange(n)
    pred = S.argmax(1)
    order = np.argsort(-S, axis=1)
    top5 = float((order[:, :5] == truth[:, None]).any(1).mean())
    blk = truth // GROUP
    own = S.reshape(n, n // GROUP, GROUP)[truth, blk]           # each row's scores inside its own category
    wk = float((blk * GROUP + own.argmax(1) == truth).mean())
    return {"top1": float((pred == truth).mean()), "top5": top5,
            "kind": float((pred // GROUP == blk).mean()), "within_kind": wk}


def translate_v0(DA: np.ndarray, DB: np.ndarray, init=None) -> np.ndarray:
    """The v0 dictionary finder, from two distance matrices alone. run_gavagai_v0.translate.

    With `init` left out this is v0: a start from sorted-distance signatures, then v0's refinement to a
    fixed point. With `init` given, the same refinement runs from that start instead.
    """
    if init is None:
        FA = np.sort(DA, axis=1)
        FB = np.sort(DB, axis=1)
        cost = ((FA[:, None, :] - FB[None, :, :]) ** 2).sum(-1)
        pi = lsa(cost)
    else:
        pi = np.asarray(init, dtype=np.int64)
    for _ in range(MAX_IT):
        DBp = DB[:, pi]
        A = DA - DA.mean(1, keepdims=True)
        B = DBp - DBp.mean(1, keepdims=True)
        num = A @ B.T
        den = np.sqrt((A * A).sum(1))[:, None] * np.sqrt((B * B).sum(1))[None, :] + 1e-12
        new_pi = lsa(-(num / den))
        if np.array_equal(new_pi, pi):
            break
        pi = new_pi
    return pi


# ------------------------------------------------------------------ the network consensus

def net_consensus(pis: dict, names: list, n: int = NB) -> dict:
    """One dictionary per ordered pair, agreed across all the models at once.

    pis[(a, b)] is a pairwise dictionary (index in a -> index in b), every model in its own hidden order.
    The pairwise dictionaries are stacked into one symmetric block matrix; its top n eigenvectors give
    each model's words a shared set of coordinates (permutation synchronisation, Pachauri, Kondor and
    Singh, NeurIPS 2013); each pair is then re-matched in those coordinates. Reads no label.
    """
    m = len(names)
    Z = np.zeros((m * n, m * n))
    ar = np.arange(n)
    for ia, a in enumerate(names):
        Z[ia * n:(ia + 1) * n, ia * n:(ia + 1) * n] = np.eye(n)
        for ib, b in enumerate(names):
            if a == b:
                continue
            P = np.zeros((n, n))
            P[ar, pis[(a, b)]] = 1.0
            Z[ia * n:(ia + 1) * n, ib * n:(ib + 1) * n] += 0.5 * P
            Z[ib * n:(ib + 1) * n, ia * n:(ia + 1) * n] += 0.5 * P.T
    w, V = np.linalg.eigh(Z)
    U = V[:, np.argsort(-w)[:n]]
    out = {}
    for ia, a in enumerate(names):
        Ua = U[ia * n:(ia + 1) * n]
        for ib, b in enumerate(names):
            if a != b:
                out[(a, b)] = lsa(-(Ua @ U[ib * n:(ib + 1) * n].T))
    return out


# ------------------------------------------------------------------ nulls and statistics

def derangement(n: int, rng) -> np.ndarray:
    """A uniformly random permutation with no fixed point."""
    ar = np.arange(n)
    while True:
        d = rng.permutation(n)
        if not np.any(d == ar):
            return d


def kind_scramble(n: int, rng) -> np.ndarray:
    """tau: every anchor goes to another anchor of its own category (a derangement inside each block of
    12). Composed after a dictionary, it keeps which category each anchor is sent to and removes which
    word."""
    tau = np.empty(n, dtype=np.int64)
    for lo in range(0, n, GROUP):
        tau[lo:lo + GROUP] = lo + derangement(GROUP, rng)
    return tau


def null_p(observed: float, null_values) -> float:
    """(1 + the number of null values at or above the observed one) / (1 + the number of null values)."""
    nv = np.asarray(null_values, dtype=np.float64)
    return float((1 + int(np.sum(nv >= observed - 1e-12))) / (1 + len(nv)))


def sign_test_p(wins: int, losses: int) -> float:
    """Two-sided exact sign test; ties are left out by the caller."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n
    return float(min(1.0, 2.0 * tail))
