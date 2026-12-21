"""Made-up data behind the network-vote plan: a dropped arm (rerun and compare) and the vote itself.

    python papers/mind-instrument/telepathy-v1/made_up_vote.py     (about twelve minutes on four cores)

No model's arrays are read. Its output on the build machine is made_up_vote.txt. Not used by any runner.

Part 1, dropped: can a pair tell that its dictionary is right by searching again in new hidden orders and
comparing? Part 2: a network of made-up "models" of unequal noise votes on every pair's dictionary.
Part 3: one model of the network is replaced by an impostor holding other points from the same clusters.
"""
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import telepathy_landmarks as lm    # noqa: E402
import telepathy_vote as tv         # noqa: E402

DIM, SPREAD = 40, 0.6
NOISES10 = [0.3, 0.35, 0.4, 0.45, 0.5, 0.3, 0.35, 0.4, 0.45, 0.55]
_D = {}


def dm(X):
    X = X - X.mean(0)
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    return np.sqrt(np.maximum(0, 2 - 2 * X @ X.T)) * (1 - np.eye(len(X)))


def points(cents, sizes, r):
    return np.concatenate([cents[i] + SPREAD * r.standard_normal((s, DIM)) for i, s in enumerate(sizes)])


def model(Z, noise, r):
    Q, _ = np.linalg.qr(r.standard_normal((DIM, DIM)))
    return dm((Z + noise * r.standard_normal(Z.shape)) @ Q)


def one(arg):
    """One dictionary x -> y, both in hidden orders, returned in true order."""
    x, y, seed, DA, DB = arg
    n = len(DA)
    rng = np.random.default_rng(seed)
    sa, sb = rng.permutation(n), rng.permutation(n)
    o = lm.search(DA[sa][:, sa], DB[sb][:, sb], [seed, 1])
    f = np.empty(n, dtype=np.int64)
    f[sa] = sb[o["pi"]]
    return (x, y), f


def part1(pool):
    print("part 1: search again in new hidden orders and compare (dropped)")
    for noise in (0.35, 0.45):
        for null in (False, True):
            r = np.random.default_rng(10)
            cents = r.standard_normal((8, DIM))
            Z = points(cents, [12] * 8, r)
            Z2 = points(cents, [12] * 8, r) if null else Z
            _D.clear()
            _D.update({"a": model(Z, noise, r), "b": model(Z2, noise, r)})
            runs = [f for _, f in pool.map(one, [("a", "b", 100 + k, _D["a"], _D["b"]) for k in range(3)])]
            same = np.mean([(runs[i] == runs[j]).mean() for i in range(3) for j in range(i + 1, 3)])
            acc = np.mean([(f == np.arange(96)).mean() for f in runs])
            print("  noise %.2f, %s: three searches agree with each other on %.3f of anchors; right on %.3f"
                  % (noise, "other points from the same clusters" if null else "the same points", same, acc),
                  flush=True)


def network(name, sizes, noises, pool, impostor_seats=()):
    r = np.random.default_rng(3)
    cents = r.standard_normal((len(sizes), DIM))
    Z = points(cents, sizes, r)
    m, n = len(noises), sum(sizes)
    names = list(range(m))
    _D.clear()
    _D.update({i: model(Z, nz, r) for i, nz in enumerate(noises)})
    P = dict(pool.map(one, [(x, y, 1000 + x * m + y, _D[x], _D[y]) for x in names for y in names if x != y],
                      chunksize=1))
    ident = np.arange(n)
    V = tv.vote(P, names, n)
    acc_s = np.mean([(P[k] == ident).mean() for k in P])
    acc_v = np.mean([(V[k][0] == ident).mean() for k in P])
    print("part 2, %s, %d models, %d anchors: search right on %.4f of anchors, vote on %.4f"
          % (name, m, n, acc_s, acc_v))
    for tau in (0.5, 0.75, 0.9, 1.0):
        got = sum((V[k][1] >= tau).sum() for k in P)
        hit = sum(((V[k][0] == ident) & (V[k][1] >= tau)).sum() for k in P)
        print("    share >= %.2f: %.3f of anchors, right %.4f" % (tau, got / (len(P) * n), hit / max(got, 1)))
    print("    pair mean share against pair accuracy, Spearman %.3f"
          % tv.spearman([V[k][1].mean() for k in P], [(V[k][0] == ident).mean() for k in P]), flush=True)
    real = [V[k][1].mean() for k in P]
    imp = []
    r2 = np.random.default_rng(99)
    Z2 = points(cents, sizes, r2)
    for t in impostor_seats:
        keep = _D[t]
        _D[t] = model(Z2, noises[t], r2)
        jobs = ([(t, y, 5000 + t * m + y, _D[t], _D[y]) for y in names if y != t]
                + [(y, t, 6000 + t * m + y, _D[y], _D[t]) for y in names if y != t])
        P2 = dict(P)
        P2.update(dict(pool.map(one, jobs, chunksize=1)))
        _D[t] = keep
        Vt = tv.vote(P2, names, n, pairs=[k for k in P2 if t in k])
        imp += [Vt[k][1].mean() for k in Vt]
    if imp:
        print("part 3, %s: real pairs' mean share %.3f (lowest %.3f); impostor pairs' %.3f (highest %.3f); "
              "AUC %.4f" % (name, np.mean(real), min(real), np.mean(imp), max(imp), tv.auc(real, imp)), flush=True)


if __name__ == "__main__":
    t0 = time.time()
    with Pool(4) as pool:
        part1(pool)
        network("8 even groups", [12] * 8, NOISES10, pool, impostor_seats=(0, 4, 9))
        network("8 uneven groups", [30, 20, 14, 10, 8, 6, 5, 3], NOISES10, pool, impostor_seats=(0, 4, 9))
        network("8 even groups", [12] * 8, [0.3, 0.4, 0.45, 0.5, 0.55], pool)
    print("%.0f seconds" % (time.time() - t0))
