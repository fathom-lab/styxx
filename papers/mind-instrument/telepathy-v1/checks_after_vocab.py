"""Checks run after the sealed whole-vocabulary run. They gate nothing.

    python papers/mind-instrument/telepathy-v1/checks_after_vocab.py      -> checks_after_vocab.json

The gated readings on the fresh models from one sender, whole and 32-byte messages, counted again by a receiver written a
second time: places by solving for them against the anchors, a fit through the eigenvectors of the anchors' products, and
the full error table inverted in place of its square root. The found dictionaries, the folds, the draws and the constants
are the plan's; the arithmetic is not shared. And, for the misses, which words are said in place of the one sent.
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

import run_vocab as rv              # noqa: E402
import telepathy_phrase as tp       # noqa: E402
import vocab_set as vs              # noqa: E402

_G = {}


def fitted(G, Y):
    """Weights of a ridge fit through the eigenvectors of G, with the plan's ridge: the mean of G's diagonal."""
    w, V = np.linalg.eigh(G)
    return V @ ((V.T @ Y) / (w + np.trace(G) / len(G))[:, None])


def name_words(T, M, G, W):
    n = len(T)
    J = np.eye(n) - 1.0 / n
    B = -0.5 * J @ T ** 2 @ J
    w, V = np.linalg.eigh(B)
    keep = w > 1e-9 * w.max()
    Y = V[:, keep] * np.sqrt(w[keep])
    # |z - y_i|^2 = m_i^2 for every anchor i: linear in z once the mean over the anchors is taken away
    R = (Y ** 2).sum(1)[None] - M ** 2
    Z = np.linalg.lstsq(2.0 * Y, (R - R.mean(1, keepdims=True)).T, rcond=None)[0].T
    f, E = tp.word_folds(n), np.zeros_like(Y)
    for g in range(tp.FOLDS):
        a, b = f == g, f != g
        m = Y[b].mean(0)
        E[a] = Y[a] - m - G[np.ix_(a, b)] @ fitted(G[np.ix_(b, b)], Y[b] - m)
    C = E.T @ E / n
    P = np.linalg.inv(C + 0.2 * np.trace(C) / len(C) * np.eye(len(C)))
    m = Y.mean(0)
    X = m + W @ fitted(G, Y - m)
    XP = X @ P
    d = (XP * X).sum(1)[None] - 2.0 * Z @ XP.T
    return d.argmin(1)


def recount(arg):
    a, b = arg
    A, O, N, pi = vs.anchors(), vs.others(), _G["near"], _G["dict"][(a, b)]
    out = {"a": a, "b": b}
    for kind, part in (("all", np.arange(288)), ("short", vs.short())):
        T, M = N[a][A][np.ix_(part, part)], N[a][O][:, part]
        own = pi[part]
        G, W = 1.0 - N[b][A][np.ix_(own, own)] ** 2 / 2.0, 1.0 - N[b][O][:, own] ** 2 / 2.0
        if kind == "short":
            d = np.sort(T[~np.eye(len(T), dtype=bool)])
            lo, hi = np.quantile(d, [0.005, 0.995])
            step = (hi - lo) / 16
            M = lo + step * (np.minimum(15, np.maximum(0, (M - lo) // step)) + 0.5)
        said = name_words(T, M, G, W)
        out[kind] = float((said == np.arange(len(O))).mean())
        if kind == "all":
            out["misses"] = [[int(i), int(said[i])] for i in np.flatnonzero(said != np.arange(len(O)))]
    return out


def main() -> int:
    rec = json.loads((HERE / "receipt_vocab.json").read_text(encoding="utf-8"))["result"]
    names, group, near, wl, others, _, _ = rv.load()
    rv._W["near"] = near
    all_pairs = [(x, y) for x in names for y in names
                 if x != y and group[x] == group[y] and rv.FAMILY[x] != rv.FAMILY[y]]
    pairs = [p for p in all_pairs if group[p[0]] == "fresh"]
    with Pool(4) as pool:
        got = pool.map(rv._search, [(x, y, s, i) for i, (x, y) in enumerate(all_pairs) if (x, y) in pairs for s in range(3)])
    _G.update({"near": near, "dict": {p: np.concatenate([got[3 * i + s] + 96 * s for s in range(3)])
                                      for i, p in enumerate(pairs)}})
    with Pool(4) as pool:
        rows = pool.map(recount, pairs, chunksize=1)
    seal = {(r["a"], r["b"]): r for r in rec["rows"] if not r["self"]}
    word = [wl[i] for i in others]
    count = {}
    for r in rows:
        for i, j in r.pop("misses"):
            count[(word[i], word[j])] = count.get((word[i], word[j]), 0) + 1
    top = sorted(count.items(), key=lambda x: (-x[1], x[0]))
    out = {"n_pairs": len(rows),
           "recount": {k: round(float(np.mean([r[k] for r in rows])), 6) for k in ("all", "short")},
           "recount_all_min": round(min(r["all"] for r in rows), 4),
           "sealed": {"all": rec["fresh"]["top1"], "all_min": rec["fresh"]["top1_min"], "short": rec["short"]["fresh"]["top1"]},
           "largest_gap_in_one_pair": {k: round(max(abs(r[k] - seal[r["a"], r["b"]][k]["top1"]) for r in rows), 4)
                                       for k in ("all", "short")},
           "n_misses": sum(count.values()), "n_sent": len(rows) * len(word),
           "commonest_misses_sent_said_times": [[a, b, n] for (a, b), n in top[:25]],
           "misses_that_are_the_commonest_100_swaps": round(sum(n for _, n in top[:100]) / max(1, sum(count.values())), 4),
           "rows": rows}
    (HERE / "checks_after_vocab.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
