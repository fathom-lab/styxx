"""Checks run after the sealed words-first run. They gate nothing.

    python papers/mind-instrument/telepathy-v1/checks_after_swap.py      -> checks_after_swap.json

1. The reading on the fresh models, counted again by code written a second time: the sentences from the sender's states
   themselves in place of their distances, every telling written out as a row of features, the full error table inverted,
   and all 26.8 million pairs of words looked at for every message. The names come from the vocabulary study's recount.
   The found dictionaries, the folds and the constants are the plan's; the arithmetic is not shared.
2. What was said in place of a noun that was missed.
"""
from __future__ import annotations

import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent.parent.parent))

import checks_after_sentence as cs  # noqa: E402
import checks_after_vocab as cv     # noqa: E402
import own_pairs as op              # noqa: E402
import run_sentence as rs           # noqa: E402
import run_swap as rw               # noqa: E402
import run_vocab as rv              # noqa: E402
import telepathy_phrase as tp       # noqa: E402
import vocab_set as vs              # noqa: E402

_G = {}


def read_again(a):
    """(entry named first, entry named last, verb, voice) for every message of sender a, over all pairs of its words."""
    g = _G
    S, T, N = g["S"][a], g["T"][a], g["near"][a]
    G = 1.0 - N[vs.anchors()][:192, :192] ** 2 / 2.0
    W = 1.0 - N[g["others"]][:, :192] ** 2 / 2.0
    w, V = np.linalg.eigh(G)
    k = w > 1e-10 * w.max()
    own, words = V[:, k] * np.sqrt(w[k]), W @ V[:, k] / np.sqrt(w[k])      # coordinates with those products
    m = S.mean(0)
    axes = np.linalg.svd(S - m, full_matrices=False)[2][:1500]
    Y, z = (S - m) @ axes.T, (T - m) @ axes.T
    X, f = cs.features(own, g["shared"], "order"), tp.word_folds(192)[g["shared"][:, :2]]
    E = np.zeros_like(Y)
    for i in range(tp.FOLDS):
        out = (f == i).any(1)
        mu, B = cs.fit(X[~out], Y[~out])
        E[out] = Y[out] - mu - X[out] @ B
    C = E.T @ E / len(E)
    w, V = np.linalg.eigh(C + 0.2 * np.trace(C) / len(C) * np.eye(len(C)))
    R = V / np.sqrt(w)
    mu, B = cs.fit(X, Y)
    d, P, z = own.shape[1], B @ R, (z - mu) @ R
    A, L = (words @ P[2 * d:3 * d]).astype(np.float32), (words @ P[3 * d:4 * d]).astype(np.float32)
    rest = {(v, u): cs.features(np.zeros((1, d)), np.array([[0, 0, v, u]]), "order")[0] @ P for v in range(16) for u in (0, 1)}
    # every pair's own part, once; the diagonal is a noun with itself
    base = 2.0 * A @ L.T + (A ** 2).sum(1)[:, None] + (L ** 2).sum(1)[None]
    np.fill_diagonal(base, np.inf)
    out = np.zeros((len(z), 4), dtype=int)
    for i, x in enumerate(z):
        best = (np.inf, None)
        for h, c in rest.items():                                       # the verb and the voice, from the 60 likeliest words
            t = (x - c).astype(np.float32)
            p, q = (A ** 2).sum(1) - 2 * A @ t, (L ** 2).sum(1) - 2 * L @ t
            s, u = np.argsort(p)[:60], np.argsort(q)[:60]
            val = float((base[np.ix_(s, u)] - 2 * (A[s] @ t)[:, None] - 2 * (L[u] @ t)[None]).min() + t @ t)
            if val < best[0]:
                best = (val, h)
        t = (x - rest[best[1]]).astype(np.float32)
        by_first = -2 * (A @ t) + np.concatenate([(base[r:r + 256] - 2 * (L @ t)).min(1) for r in range(0, len(A), 256)])
        n1 = int(by_first.argmin())
        n2 = int((base[n1] - 2 * (L @ t)).argmin())
        v, u = best[1]
        out[i] = (n1, n2, v, u) if u == 0 else (n2, n1, v, u)
    return a, out


def name_again(arg):
    a, b = arg
    A, O, N, pi = vs.anchors(), _G["others"], _G["near"], _G["dict"][(a, b)]
    G, W = 1.0 - N[b][A[pi]][:, pi] ** 2 / 2.0, 1.0 - N[b][O][:, pi] ** 2 / 2.0
    return cv.name_words(N[a][A], N[a][O], G, W)


def main() -> int:
    rec = json.loads((HERE / "receipt_swap.json").read_text(encoding="utf-8"))["result"]
    names, group, near, wl, others, _, _ = rv.load()
    rv._W["near"] = near
    pairs = [(x, y) for x in names for y in names if x != y and group[x] == group[y] and rv.FAMILY[x] != rv.FAMILY[y]]
    fresh = [m for m in names if group[m] == "fresh"]
    todo = [(i, p) for i, p in enumerate(pairs) if group[p[0]] == "fresh"]
    test = rw.test_tellings()
    with np.load(rs.FILES["shared"]) as s, np.load(rs.FILES["test"]) as t:
        S = {m: op.unpack(s[f"{m}|q"], s[f"{m}|lo"], s[f"{m}|step"]) for m in fresh}
        T = {m: op.unpack(*(t[f"test|{m}|{k}"] for k in ("q", "lo", "step"))) for m in fresh}
    with Pool(4) as pool:
        got = pool.map(rv._search, [(*p, s, i) for i, p in todo for s in range(3)], chunksize=1)
    _G.update({"near": near, "others": others, "S": S, "T": T, "shared": rs.tables()[0],
               "dict": {p: np.concatenate([got[3 * j + s] + 96 * s for s in range(3)]) for j, (_, p) in enumerate(todo)}})
    with Pool(4) as pool:
        said = pool.map(name_again, [p for _, p in todo], chunksize=1)
    print("named", flush=True)
    with Pool(3) as pool:
        read = dict(pool.map(read_again, fresh, chunksize=1))
    word = [wl[i] for i in others]
    seal = {(r["a"], p["b"]): p["mean"]["whole"] for r in rec["rows"] for p in r["pairs"]}
    rows, count, nouns = [], {}, set(np.unique(test[:, :2]).tolist())
    for (_, (a, b)), lab in zip(todo, said):
        g = read[a].copy()
        g[:, :2] = lab[g[:, :2]]
        rows.append({"a": a, "b": b, "whole": float((g == test).all(1).mean())})
        for x, y in zip(test[:, :2].ravel(), g[:, :2].ravel()):
            if x != y:
                count[(word[x], word[y], int(y) in nouns)] = count.get((word[x], word[y], int(y) in nouns), 0) + 1
    top = sorted(count.items(), key=lambda x: (-x[1], x[0]))
    n = sum(count.values())
    out = {"n_pairs": len(rows), "recount": round(float(np.mean([r["whole"] for r in rows])), 6),
           "recount_min": round(min(r["whole"] for r in rows), 4), "sealed": rec["fresh"]["whole"],
           "sealed_min": rec["fresh"]["whole_min"],
           "own_names_recount": round(float(np.mean([(read[a] == test).all(1).mean() for a in fresh])), 6),
           "largest_gap_in_one_pair": round(max(abs(r["whole"] - seal[r["a"], r["b"]]) for r in rows), 4),
           "nouns_missed": n, "of": int(len(rows) * test[:, :2].size),
           "missed_for_another_of_the_96": round(sum(c for k, c in count.items() if k[2]) / n, 4),
           "commonest_sent_said_times": [[*k[:2], c] for k, c in top[:25]], "rows": rows}
    (HERE / "checks_after_swap.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
