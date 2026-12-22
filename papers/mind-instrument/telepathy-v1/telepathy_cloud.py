"""A handshake for two models that hold different anchor words: fit one cloud of anchors onto the other.

The told-nothing search (`telepathy_landmarks.search`) looks for a dictionary: a one-to-one pairing of the
sender's anchors with the receiver's that makes the two distance tables agree. When the two sides hold the
same words that pairing exists. When they hold different words it does not, and the score the search climbs
(the agreement of the two tables under a pairing) can prefer a wrong pairing to the best available one.

This module looks for something smaller. Each side turns its own distance table into coordinates (classical
scaling). The handshake is a rotation of the sender's coordinates onto the receiver's, chosen so that the
two clouds of anchors lie on each other. Nothing is paired one to one.

  1. candidates: for several group counts k, each side's anchors are split into k groups from its own
     distances, and the two sides' groups are paired by the agreement of their k x k tables of mean
     distances between groups (`telepathy_landmarks`' own functions, unchanged). The best few pairings each
     give a first rotation: the one that carries the sender's group centres onto the receiver's.
  2. each rotation is refined in a few dimensions and then in more (8, 12, 16, 24, 32): anchors that are
     each other's nearest neighbour under the current rotation are treated as pairs for the next fit.
  3. the candidate whose clouds lie closest on each other in 16 dimensions is kept (mean distance from each
     anchor to the nearest anchor of the other side, both ways). No choice reads a label.
  4. a last fit in 32 dimensions weights every sender anchor's pull toward the receiver's nearby anchors.

A word is sent as before: its distances to the sender's anchors. The receiver, who saw the sender's table in
the handshake, places the word in the sender's coordinates, rotates it into its own, and picks the candidate
of its own that lies in the nearest direction.

numpy only. Reads two n x n distance tables and nothing else.
"""
from __future__ import annotations

import numpy as np

import telepathy_landmarks as lm
from telepathy_lib import lsa

DIMS = (8, 12, 16, 24, 32)      # the dimensions the fit is grown through; the last is the one words cross in
SELECT_DIM = 16                 # candidates are compared by how the clouds lie on each other here
KS = (4, 6, 8, 12, 16)          # group counts
TOP_PAIRINGS = 10               # group pairings kept per k and per grouping
GROUPINGS = 2                   # groupings (k-means runs) per k
ICP_ITERS = 30
SOFT_ITERS = 30


def coordinates(D: np.ndarray, d: int) -> dict:
    """Classical scaling of one side's anchor table, and what is needed to place another word in it."""
    D = np.asarray(D, dtype=np.float64)
    n = D.shape[0]
    J = np.eye(n) - 1.0 / n
    G = -0.5 * J @ (D ** 2) @ J
    w, V = np.linalg.eigh((G + G.T) / 2.0)
    idx = np.argsort(-w)[:d]
    lam = np.maximum(w[idx], 1e-12)
    return {"X": V[:, idx] * np.sqrt(lam), "V": V[:, idx], "lam": lam,
            "col": (D ** 2).mean(0), "all": float((D ** 2).mean())}


def place(M: np.ndarray, c: dict) -> np.ndarray:
    """Coordinates of words given only their distances to the anchors of `c` (rows of M)."""
    M2 = np.asarray(M, dtype=np.float64) ** 2
    b = -0.5 * (M2 - c["col"][None, :] - M2.mean(1, keepdims=True) + c["all"])
    return b @ c["V"] / np.sqrt(c["lam"])


def rotation(XA: np.ndarray, XB: np.ndarray) -> np.ndarray:
    """The orthogonal Q that best carries the rows of XA onto the rows of XB (row i to row i)."""
    U, _, Vt = np.linalg.svd(XA.T @ XB)
    return U @ Vt


def _d2(Y: np.ndarray, XB: np.ndarray) -> np.ndarray:
    return (Y * Y).sum(1)[:, None] + (XB * XB).sum(1)[None, :] - 2.0 * Y @ XB.T


def cloud_distance(XA: np.ndarray, XB: np.ndarray, Q: np.ndarray) -> float:
    """How far the two clouds are from lying on each other: the mean distance from each anchor to the
    nearest anchor of the other side, added over the two directions."""
    d2 = _d2(XA @ Q, XB)
    return float(np.sqrt(np.maximum(d2.min(1), 0.0)).mean() + np.sqrt(np.maximum(d2.min(0), 0.0)).mean())


def _mutual(d2: np.ndarray, need: int):
    f, g = d2.argmin(1), d2.argmin(0)
    m = np.where(g[f] == np.arange(len(f)))[0]
    if len(m) < need:
        m = np.arange(len(f))
    return m, f[m]


def refine(XA: np.ndarray, XB: np.ndarray, Q: np.ndarray, iters: int = ICP_ITERS) -> np.ndarray:
    """Refit the rotation on anchors that are each other's nearest neighbour, until it stops moving."""
    for _ in range(iters):
        m, fm = _mutual(_d2(XA @ Q, XB), XA.shape[1] + 2)
        Qn = rotation(XA[m], XB[fm])
        if np.abs(Qn - Q).max() < 1e-9:
            break
        Q = Qn
    return Q


def grow(XA: np.ndarray, XB: np.ndarray, Q: np.ndarray, d_from: int, d_to: int) -> np.ndarray:
    """Carry a rotation in d_from dimensions to d_to: its mutual nearest neighbours are the first pairs."""
    m, fm = _mutual(_d2(XA[:, :d_from] @ Q, XB[:, :d_from]), d_to + 2)
    return refine(XA[:, :d_to], XB[:, :d_to], rotation(XA[m][:, :d_to], XB[fm][:, :d_to]))


def soften(XA: np.ndarray, XB: np.ndarray, Q: np.ndarray, iters: int = SOFT_ITERS) -> np.ndarray:
    """The last fit: each sender anchor is pulled toward a weighted mean of the receiver's nearby anchors,
    and anchors that already lie close count for more."""
    for _ in range(iters):
        d2 = _d2(XA @ Q, XB)
        near = d2.min(1)
        tau = 0.5 * float(np.median(near)) + 1e-9
        W = np.exp(-(d2 - near[:, None]) / tau)
        W /= W.sum(1, keepdims=True)
        w = 1.0 / (1e-9 + np.maximum(near, 0.0))
        w /= w.mean()
        U, _, Vt = np.linalg.svd((XA * w[:, None]).T @ (W @ XB))
        Qn = U @ Vt
        if np.abs(Qn - Q).max() < 1e-9:
            break
        Q = Qn
    return Q


def align(DA: np.ndarray, DB: np.ndarray, seed) -> dict:
    """The handshake. Returns the rotation in the largest dimension and how it was chosen."""
    rng = np.random.default_rng(seed)
    n = DA.shape[0]
    dims = tuple(d for d in DIMS if d <= n - 2)
    top = dims[-1]
    sel = SELECT_DIM if SELECT_DIM in dims else top
    ca, cb = coordinates(DA, top), coordinates(DB, top)
    XA, XB = ca["X"], cb["X"]
    cands = []
    for k in KS:
        if k > n // 4:
            continue
        for g in range(GROUPINGS):
            la, lb = lm.kmeans_groups(DA, k, rng), lm.kmeans_groups(DB, k, rng)
            TA, TB = lm.group_tables(DA, la, k), lm.group_tables(DB, lb, k)
            size = np.sqrt(np.array([(la == j).sum() for j in range(k)], dtype=np.float64))[:, None]
            for rank, sig in enumerate(lm.pair_groups(TA, TB, rng, top=TOP_PAIRINGS)):
                d = min(k - 1, dims[0])
                CA = np.stack([XA[la == j, :d].mean(0) for j in range(k)])
                CB = np.stack([XB[lb == sig[j], :d].mean(0) for j in range(k)])
                Q = refine(XA[:, :d], XB[:, :d], rotation(CA * size, CB * size))
                fit = {}
                for dn in dims:
                    if dn > d:
                        Q = grow(XA, XB, Q, d, dn)
                        d = dn
                    if dn == d:
                        fit[d] = Q
                cands.append({"k": k, "grouping": g, "rank": rank, "fit": fit,
                              "score": cloud_distance(XA[:, :sel], XB[:, :sel], fit[sel])})
    j = int(np.argmin([c["score"] for c in cands]))
    Q = soften(XA, XB, cands[j]["fit"][top])
    return {"Q": Q, "dim": top, "ca": ca, "cb": cb, "chosen_k": cands[j]["k"], "chosen_rank": cands[j]["rank"],
            "cloud_distance": cands[j]["score"], "cloud_distance_final": cloud_distance(XA, XB, Q),
            "n_candidates": len(cands)}


def scores(MA: np.ndarray, MB: np.ndarray, ca: dict, cb: dict, Q: np.ndarray) -> np.ndarray:
    """Score matrix (sent word x receiver's candidate): the cosine between the sent word, placed in the
    sender's coordinates and rotated, and each candidate placed in the receiver's own."""
    Y = place(MA, ca) @ Q
    P = place(MB, cb)
    Y /= (np.linalg.norm(Y, axis=1, keepdims=True) + 1e-12)
    P /= (np.linalg.norm(P, axis=1, keepdims=True) + 1e-12)
    return Y @ P.T


def pairing(ca: dict, cb: dict, Q: np.ndarray) -> np.ndarray:
    """The one-to-one pairing of anchors this rotation implies (each sender anchor with a receiver anchor,
    least total distance), for reading June's decoder through it."""
    return lsa(_d2(ca["X"] @ Q, cb["X"]))
