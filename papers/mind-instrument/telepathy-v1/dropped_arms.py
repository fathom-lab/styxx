"""Two dictionary finders that were tried and dropped before the seal. Not used by run.py.

Each was meant as a second way to find the dictionary between two models, to be tested against v0's. Each was
run on made-up data only (this file's `main`), never on any model's representations, and neither did better
than v0's finder there, so neither became an arm of the study. They are kept so the made-up-data numbers in
the PREREG can be re-run:

    python papers/mind-instrument/telepathy-v1/dropped_arms.py

  faq            Fast Approximate QAP (Vogelstein et al., PLOS ONE 2015) from the flat start, then v0's
                 refinement.
  discover_wp    Wasserstein-Procrustes on coordinates rebuilt from the distance matrices; a port of
                 papers/disjoint-worlds/styxx_transfer.py `_fit_Q`, the discoverer b34v3 used.

`main` also prints the two made-up-data checks behind the parts of the study that were kept: the network
consensus (telepathy_lib.net_consensus) against the pairwise dictionaries it is built from, and v0's
criterion at the found and at the true dictionary.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from telepathy_lib import NB, lsa, net_consensus, translate_v0  # noqa: E402

GW_EPS, GW_OUTER, GW_SINK = 0.05, 60, 50   # papers/disjoint-worlds/run_disjoint_worlds.py constants


# ------------------------------------------------------------------ relaxed search (FAQ)

def _standardise(D: np.ndarray) -> np.ndarray:
    """Off-diagonal entries to mean 0 and variance 1; the diagonal to 0."""
    D = np.asarray(D, dtype=np.float64)
    n = D.shape[0]
    off = ~np.eye(n, dtype=bool)
    Z = (D - D[off].mean()) / (D[off].std() + 1e-12)
    Z[~off] = 0.0
    return Z


def faq(DA: np.ndarray, DB: np.ndarray, iters: int = 100) -> np.ndarray:
    """A dictionary by the Fast Approximate QAP method (Vogelstein et al., PLOS ONE 2015).

    Maximises sum_ik A[i,k] B[pi(i),pi(k)] over doubly stochastic matrices by Frank-Wolfe with exact line
    search, from the flat start (every entry 1/n), then rounds to a permutation. The flat start favours no
    pairing; nothing here reads a label.
    """
    A, B = _standardise(DA), _standardise(DB)
    n = A.shape[0]
    ar = np.arange(n)
    P = np.full((n, n), 1.0 / n)
    for _ in range(iters):
        APB = A @ P @ B
        col = lsa(-APB)
        Dm = -P.copy()
        Dm[ar, col] += 1.0
        ADB = A @ Dm @ B
        b = float(np.sum(ADB * P) + np.sum(APB * Dm))
        a2 = float(np.sum(ADB * Dm))
        if a2 < 0:
            step = min(1.0, max(0.0, -b / (2.0 * a2)))
        else:
            step = 1.0 if (a2 + b) > 0 else 0.0
        if step <= 1e-9:
            break
        P = P + step * Dm
    return lsa(-P)


def discover_faq(DA: np.ndarray, DB: np.ndarray) -> np.ndarray:
    """The relaxed search for a start, then v0's own refinement from that start."""
    return translate_v0(DA, DB, init=faq(DA, DB))


# ------------------------------------------------------------------ discovery (WP)

def mds_coords(D: np.ndarray, k: int) -> np.ndarray:
    """Coordinates of n points in k dimensions from their Euclidean distance matrix (classical MDS).

    Rows are centred. The coordinates are fixed only up to a rotation, which the discoverer solves for.
    """
    D = np.asarray(D, dtype=np.float64)
    n = D.shape[0]
    J = np.eye(n) - np.ones((n, n)) / n
    G = -0.5 * J @ (D ** 2) @ J
    w, V = np.linalg.eigh((G + G.T) / 2.0)
    idx = np.argsort(-w)[:k]
    return V[:, idx] * np.sqrt(np.maximum(w[idx], 0.0))


def _distmat_norm(E: np.ndarray) -> np.ndarray:
    """run_disjoint_worlds.distmat: centred, row-normalised pairwise distances over their mean."""
    E = E - E.mean(0, keepdims=True)
    E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
    sq = (E * E).sum(1)
    D2 = sq[:, None] + sq[None, :] - 2.0 * (E @ E.T)
    np.fill_diagonal(D2, 0.0)
    D = np.sqrt(np.maximum(D2, 0))
    return D / (D.mean() + 1e-9)


def entropic_gw(D1, D2, eps=GW_EPS, outer=GW_OUTER, sink=GW_SINK):
    """run_disjoint_worlds.entropic_gw with its default uniform start; returns the coupling."""
    n, m = D1.shape[0], D2.shape[0]
    p = np.ones(n) / n
    q = np.ones(m) / m
    Cc = (D1 ** 2 @ p)[:, None] + (D2 ** 2 @ q)[None, :]
    T = np.outer(p, q)
    for _ in range(outer):
        L = Cc - 2 * D1 @ T @ D2
        K = np.exp(-(L - L.min()) / eps)
        u = np.ones(n)
        for _ in range(sink):
            v = q / (K.T @ u + 1e-30)
            u = p / (K @ v + 1e-30)
        T = u[:, None] * K * v[None, :]
    return T


def _sinkhorn(logP, iters=20):
    logP = logP - logP.max()
    for _ in range(iters):
        logP = logP - np.logaddexp.reduce(logP, axis=1, keepdims=True)
        logP = logP - np.logaddexp.reduce(logP, axis=0, keepdims=True)
    return np.exp(logP)


def fit_q(A, B, rng, restarts=20, iters=80):
    """styxx_transfer._fit_Q: an orthogonal Q with A @ Q near B, rows in hidden order.

    Starts: one from a Gromov-Wasserstein coupling, then `restarts` random rotations. No start uses the
    true pairing. The start with the highest matched score is kept; that choice reads no label.
    """
    k = A.shape[1]
    n = A.shape[0]
    inits = []
    try:
        Tgw = entropic_gw(_distmat_norm(A), _distmat_norm(B))
        cgw = lsa(-Tgw)
        U, _, Vt = np.linalg.svd(A.T @ B[cgw])
        inits.append(U @ Vt)
    except Exception:                                     # as in the source: a failed warm start is skipped
        pass
    for _ in range(restarts):
        Qr, _ = np.linalg.qr(rng.standard_normal((k, k)))
        inits.append(Qr)
    best = (np.eye(k), -np.inf)
    for Q0 in inits:
        Q = Q0
        prev = None
        for it in range(iters):
            S = (A @ Q) @ B.T
            eps = max(0.03, 0.5 * (0.85 ** it))
            P = _sinkhorn(S / eps)
            U, _, Vt = np.linalg.svd(A.T @ (P @ B))
            Q = U @ Vt
            col = lsa(-((A @ Q) @ B.T))
            if prev is not None and np.array_equal(col, prev):
                break
            prev = col
        S = (A @ Q) @ B.T
        col = lsa(-S)
        score = float(np.sum(S[np.arange(n), col]))
        if score > best[1]:
            best = (Q, score)
    return best


def discover_wp(DA: np.ndarray, DB: np.ndarray, k: int, seed) -> np.ndarray:
    """A dictionary from two distance matrices: coordinates by MDS, rotation by fit_q, then each
    sender anchor is assigned the receiver anchor nearest to its rotated position (one to one)."""
    A = mds_coords(DA, k)
    B = mds_coords(DB, k)
    A = A / (np.linalg.norm(A) + 1e-9)
    B = B / (np.linalg.norm(B) + 1e-9)
    Q, _ = fit_q(A, B, np.random.default_rng(seed))
    M = A @ Q
    D2 = (M * M).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * (M @ B.T)
    return lsa(D2)


# ------------------------------------------------------------------ the made-up-data comparison

def _dm(X):
    X = X - X.mean(0)
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    return np.sqrt(np.maximum(0, ((X[:, None] - X[None]) ** 2).sum(-1)))


def _world(noise, seed, m):
    """m made-up models: one hidden set of 96 points in 8 clusters of 12; each model a noisy rotation,
    its rows in a hidden order."""
    r = np.random.default_rng(seed)
    cents = r.standard_normal((8, 40))
    Z = np.repeat(cents, 12, 0) + 0.6 * r.standard_normal((96, 40))
    D, order = [], []
    for _ in range(m):
        Q, _ = np.linalg.qr(r.standard_normal((40, 40)))
        s = r.permutation(96)
        D.append(_dm(((Z + noise * r.standard_normal(Z.shape)) @ Q)[s]))
        order.append(s)
    return D, order


def main() -> int:
    if "--criterion-only" in sys.argv:
        criterion_on_made_up_data()
        return 0
    acc = lambda p, sa, sb: float((sb[p] == sa).mean())          # noqa: E731
    print("two made-up models, dictionary accuracy, mean of 4 worlds")
    print("noise   v0     faq    wp_k8  wp_k16 wp_k32")
    for noise in (0.15, 0.25, 0.35):
        row = {k: [] for k in ("v0", "faq", "wp8", "wp16", "wp32")}
        for seed in range(4):
            (DA, DB), (sa, sb) = _world(noise, seed, 2)
            row["v0"].append(acc(translate_v0(DA, DB), sa, sb))
            row["faq"].append(acc(discover_faq(DA, DB), sa, sb))
            for k in (8, 16, 32):
                row[f"wp{k}"].append(acc(discover_wp(DA, DB, k, 0), sa, sb))
        print(f"{noise:<7} " + "  ".join(f"{np.mean(row[k]):.3f}" for k in ("v0", "faq", "wp8", "wp16", "wp32")),
              flush=True)
    print("ten made-up models, mean dictionary accuracy over the 90 ordered pairs, mean of 2 worlds")
    print("noise   v0_pairwise  net_consensus")
    for noise in (0.25, 0.35, 0.45):
        b, n = [], []
        for seed in range(2):
            D, s = _world(noise, seed, 10)
            names = list(range(10))
            pis = {(i, j): translate_v0(D[i], D[j]) for i in names for j in names if i != j}
            net = net_consensus(pis, names)
            b.append(np.mean([acc(pis[k], s[k[0]], s[k[1]]) for k in pis]))
            n.append(np.mean([acc(net[k], s[k[0]], s[k[1]]) for k in net]))
        print(f"{noise:<7} {np.mean(b):.3f}        {np.mean(n):.3f}", flush=True)
    criterion_on_made_up_data()
    return 0


def _criterion(DA, DB, pi):
    DBp = DB[pi][:, pi]
    A = DA - DA.mean(1, keepdims=True)
    B = DBp - DBp.mean(1, keepdims=True)
    return float(np.mean((A * B).sum(1) / (np.sqrt((A * A).sum(1) * (B * B).sum(1)) + 1e-12)))


def criterion_on_made_up_data() -> None:
    """v0's criterion at the truth and at what the search finds; and best-of-33 starts picked by it."""
    print("two made-up models: v0's criterion at the found and at the true dictionary")
    print("noise seed  v0_acc  crit_found  crit_truth  from_truth_acc  best_of_33_acc  best_of_33_crit")
    higher = stay = n = 0
    for noise in (0.2, 0.35, 0.5):
        for seed in range(4):
            (DA, DB), (sa, sb) = _world(noise, seed, 2)
            truth = np.argsort(sb)[sa]
            acc = lambda p: float((p == truth).mean())            # noqa: E731
            p0 = translate_v0(DA, DB)
            pt = translate_v0(DA, DB, init=truth)
            r = np.random.default_rng(1000 + seed)
            best = (_criterion(DA, DB, p0), p0)
            for _ in range(32):
                p = translate_v0(DA, DB, init=r.permutation(NB))
                c = _criterion(DA, DB, p)
                if c > best[0]:
                    best = (c, p)
            ct, cf = _criterion(DA, DB, truth), _criterion(DA, DB, p0)
            higher += int(ct > cf)
            stay += int(acc(pt) == 1.0)
            n += 1
            print(f"{noise:<5} {seed:<5} {acc(p0):.3f}   {cf:.3f}       {ct:.3f}       {acc(pt):.3f}"
                  f"           {acc(best[1]):.3f}           {best[0]:.3f}", flush=True)
    print(f"truth scored higher in {higher} of {n}; refinement started at the truth stayed there in {stay} of {n}")


if __name__ == "__main__":
    sys.exit(main())
