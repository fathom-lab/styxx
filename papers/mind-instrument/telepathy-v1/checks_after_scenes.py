"""Checks run after the sealed run on new sentences and scenes. They gate nothing.

    python papers/mind-instrument/telepathy-v1/checks_after_scenes.py      -> checks_after_scenes.json

1. The two readings on the fresh models from one sender, counted again by code written a second time. It works from the
   senders' states in place of their distances, writes every sentence out as a row of features and inverts the full error
   table. Two nouns are looked for among all 26.8 million pairs of words (`checks_after_swap.py`), three among every three
   of the 300 nearest words a place. The names come from the vocabulary study's recount. The found dictionaries, the folds
   and the constants are the plan's; the arithmetic is not shared.
2. What was said in place of a noun that was missed, and a few messages as sent and as said, at even steps through the
   list, for the pair of models in the middle.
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
import checks_after_swap as cw      # noqa: E402
import own_pairs as op              # noqa: E402
import run_scenes as rc             # noqa: E402
import run_sentence as rs           # noqa: E402
import run_vocab as rv              # noqa: E402
import scene_set as sc              # noqa: E402
import sentence_set as ss           # noqa: E402
import telepathy_phrase as tp       # noqa: E402
import vocab_set as vs              # noqa: E402

_G = {}


def rows_of(U, x):
    """A scene as features: its three nouns side by side, then the verb and the opening. `x[:, 4]` of -1 is a mean of all."""
    n, d = len(x), U.shape[1]
    X = np.zeros((n, 3 * d + 20))
    for j in range(3):
        X[:, j * d:(j + 1) * d] = U[x[:, j]]
    X[np.arange(n), 3 * d + x[:, 3]] = np.sqrt(0.5)
    X[:, 3 * d + 16:] = np.where(x[:, 4:5] < 0, 0.125, 0.5 * (x[:, 4:5] == np.arange(4)[None]))
    return X


def read_scenes(S, T, G, W, shared, few=40, many=300):
    """(who, whom, near what, verb) for every message, as entries of the sender's list."""
    w, V = np.linalg.eigh(G)
    k = w > 1e-10 * w.max()
    own, words = V[:, k] * np.sqrt(w[k]), W @ V[:, k] / np.sqrt(w[k])
    m = S.mean(0)
    axes = np.linalg.svd(S - m, full_matrices=False)[2][:1500]
    Y, z = (S - m) @ axes.T, (T - m) @ axes.T
    X, f = rows_of(own, shared), tp.word_folds(len(G))[shared[:, :3]]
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
    A = [words @ P[j * d:(j + 1) * d] for j in range(3)]
    size = [(a ** 2).sum(1) for a in A]
    still = [rows_of(np.zeros((1, d)), np.array([[0, 0, 0, v, -1]]))[0] @ P for v in range(16)]

    def nearest(t, n):
        lone = [size[j] - 2 * A[j] @ t for j in range(3)]
        s = [np.argsort(x)[:n] for x in lone]
        M = [2 * A[i][s[i]] @ A[j][s[j]].T + np.where(s[i][:, None] == s[j][None], np.inf, 0) for i, j in ((0, 1), (0, 2), (1, 2))]
        best = (np.inf, None)
        for q, c in enumerate(s[2]):                        # one third noun at a time, every pair of the other two
            D = M[0] + lone[0][s[0]][:, None] + lone[1][s[1]][None] + M[1][:, q][:, None] + M[2][:, q][None] + lone[2][c]
            i = int(D.argmin())
            if D.flat[i] < best[0]:
                best = (float(D.flat[i]), (int(s[0][i // len(s[1])]), int(s[1][i % len(s[1])]), int(c)))
        return best[0] + t @ t, best[1]
    out = np.zeros((len(z), 4), dtype=int)
    for i, x in enumerate(z):
        v = int(np.argmin([nearest(x - c, few)[0] for c in still]))
        out[i] = (*nearest(x - still[v], many)[1], v)
    return out


def again(a):
    g = _G
    N = g["near"][a]
    G, W = 1.0 - N[vs.anchors()][:192, :192] ** 2 / 2.0, 1.0 - N[g["others"]][:, :192] ** 2 / 2.0
    return a, cw.read_again(a)[1], read_scenes(g["scene_S"][a], g["scene_T"][a], G, W, sc.scenes()[0])


def main() -> int:
    rec = json.loads((HERE / "receipt_scenes.json").read_text(encoding="utf-8"))["result"]
    group, near, wl, others, _, _ = rv.load()[1:]
    names = [m for m in group if m in json.loads(rc.FILES[2].read_text(encoding="utf-8"))["models"]]
    rv._W["near"] = near
    pairs = [(x, y) for x in names for y in names if x != y and group[x] == group[y] and rv.FAMILY[x] != rv.FAMILY[y]]
    fresh = [m for m in names if group[m] == "fresh"]
    todo = [(i, p) for i, p in enumerate(pairs) if group[p[0]] == "fresh"]

    def of(z, key):
        return op.unpack(z[f"{key}|q"], z[f"{key}|lo"], z[f"{key}|step"])
    with np.load(rs.FILES["shared"]) as o, np.load(rc.FILES[0]) as s, np.load(rc.FILES[1]) as t:
        world = {"S": {m: of(o, m) for m in fresh}, "T": {m: of(t, f"new|{m}") for m in fresh},
                 "scene_S": {m: of(s, m) for m in fresh}, "scene_T": {m: of(t, f"scene|{m}") for m in fresh}}
    with Pool(4) as pool:
        got = pool.map(rv._search, [(*p, s, i) for i, p in todo for s in range(3)], chunksize=1)
    world.update(near=near, others=others, shared=rs.tables()[0],
                 dict={p: np.concatenate([got[3 * j + s] + 96 * s for s in range(3)]) for j, (_, p) in enumerate(todo)})
    _G.update(world)
    cw._G.update(world)
    with Pool(4) as pool:
        lab = dict(zip([p for _, p in todo], pool.map(cw.name_again, [p for _, p in todo], chunksize=1)))
    with Pool(3) as pool:
        read = {a: (e, s) for a, e, s in pool.map(again, fresh, chunksize=1)}
    word = [wl[i] for i in others]
    test = {"new": rc.in_vocabulary(ss.tellings(sc.events()), 2), "scenes": rc.in_vocabulary(sc.scenes()[1], 3)[:, :4]}
    out = {}
    for h, (part, slots) in enumerate((("new", 2), ("scenes", 3))):
        t = test[part]
        seal = {(r["a"], p["b"]): p["mean"]["whole"] for r in rec[part]["rows"] for p in r["pairs"]}
        rows, count, said = [], {}, {}
        for (a, b), n in lab.items():
            g = read[a][h].copy()
            g[:, :slots] = n[g[:, :slots]]
            said[a, b] = g
            rows.append({"a": a, "b": b, "whole": float((g == t).all(1).mean())})
            for x, y in zip(t[:, :slots].ravel(), g[:, :slots].ravel()):
                if x != y:
                    count[word[x], word[y]] = count.get((word[x], word[y]), 0) + 1
        mid = sorted(rows, key=lambda r: r["whole"])[len(rows) // 2]
        g = said[mid["a"], mid["b"]]

        def text(r):
            if part == "scenes":
                return sc.scene_text(word[r[0]], ss.VERBS[r[3]], word[r[1]], word[r[2]], 0)
            return ss.texts(word[r[0]], ss.VERBS[r[2]], word[r[1]], int(r[3]))[0]
        out[part] = {"n_pairs": len(rows), "recount": round(float(np.mean([r["whole"] for r in rows])), 6),
                     "recount_min": round(min(r["whole"] for r in rows), 4), "sealed": rec[part]["fresh"]["whole"],
                     "largest_gap_in_one_pair": round(max(abs(r["whole"] - seal[r["a"], r["b"]]) for r in rows), 4),
                     "commonest_sent_said_times": [[*k, c] for k, c in sorted(count.items(), key=lambda x: (-x[1], x[0]))[:25]],
                     "middle_pair": mid, "middle_pair_sent_and_said": [[text(t[i]), text(g[i])] for i in range(0, len(t), len(t) // 24)],
                     "rows": rows}
    (HERE / "checks_after_scenes.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({p: {k: v for k, v in o.items() if k != "rows"} for p, o in out.items()}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
