"""After the phrase receiver's sealed run: is the reading on the set-aside models real, and what carries it?

    python papers/mind-instrument/telepathy-v1/checks_after_phrase.py     -> checks_after_phrase.json

Not sealed and not gated. Written and run after `receipt_phrase.json` existed, so nothing here can move a pass line.
numpy only, from the committed arrays. Every reading is on the 28 cross-family ordered pairs among the six set-aside
models and the sealed 288 test phrases, with the state on " together".

  recount       the receiver written again from the plan's words, with none of `telepathy_phrase`: the sender's
                products come from the distances by the textbook centring matrix, nothing is cut to a rank, the two
                word maps are fitted in the receiver's own coordinates, errors are measured on other folds and in
                products instead of coordinates, and every pair's score is worked out in products.
  parts         what the reading loses without its parts: errors not weighed; only the first or only the second word
                let vary; the map fitted from states to words, as the two-word study did, but at the receiver.
  phrases       the same receiver given 144, 288 and 432 of the 576 phrases.
  misses        when a word is missed, is the word named in its place of the same hand-written kind?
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

import own_pairs as op              # noqa: E402
import run_forward as rf            # noqa: E402
import run_nolist as nl             # noqa: E402
import telepathy_phrase as tp       # noqa: E402

SEED = 20270116
_G = {}


def r(x, nd=4):
    return round(float(x), nd)


def unit(X):
    return X / np.sqrt((X ** 2).sum(1))[:, None]


def dist(X, Y):
    return np.sqrt(np.maximum(((X ** 2).sum(1)[:, None] - 2 * X @ Y.T + (Y ** 2).sum(1)[None]), 0))


def ridge_map(X, Y, k):
    """Y from X by ridge in X's own coordinates, with a constant; the strength is relative to the mean row."""
    mx, my = X.mean(0) * 0, Y.mean(0)
    A = X.T @ X + k * (X ** 2).sum(1).mean() * np.eye(X.shape[1])
    return np.linalg.solve(A, X.T @ (Y - my)), mx, my


def recount(D, M, own, words, ph, folds):
    """Everything in products with the phrases' own centred places (P = J D^2 J / -2), rank and all."""
    n = len(D)
    J = np.eye(n) - 1.0 / n
    P = -0.5 * J @ (D ** 2) @ J                         # products among the sender's phrase places
    B = -0.5 * (M ** 2 - (D ** 2).mean(0)) @ J          # products of each message with them
    X = np.concatenate([own[ph[:, 0]], own[ph[:, 1]]], axis=1)       # first word's coordinates, then the second's
    w, V = np.linalg.eigh(P)
    top = w > 1e-7 * w.max()
    Y, Z = V[:, top] * np.sqrt(w[top]), B @ V[:, top] / np.sqrt(w[top])
    if X.shape[1] > n:                                  # the same span in fewer coordinates
        q, _ = np.linalg.qr(X.T)
        X, back = X @ q, q
    else:
        back = np.eye(X.shape[1])
    E = np.empty_like(Y)
    for g in range(folds.max() + 1):
        out = (folds[ph] == g).any(1)
        A, _, m = ridge_map(X[~out], Y[~out], 1.0)
        E[out] = Y[out] - X[out] @ A - m
    S = np.cov(E.T, bias=True) + np.outer(E.mean(0), E.mean(0))
    S += 0.2 * S.diagonal().mean() * np.eye(len(S))
    A, _, m = ridge_map(X, Y, 1.0)
    d = own.shape[1]
    F, L = words @ back[:d] @ A, words @ back[d:] @ A    # where the first and the second word would put it
    Si = np.linalg.inv(S)
    zF, zL = (Z - m) @ Si @ F.T, (Z - m) @ Si @ L.T
    c = np.einsum("ij,jk,ik->i", F, Si, F)[:, None] + np.einsum("ij,jk,ik->i", L, Si, L)[None] + 2 * F @ Si @ L.T
    np.fill_diagonal(c, np.inf)
    out = []
    for i in range(len(Z)):
        k = int((c - 2 * (zF[i][:, None] + zL[i][None])).argmin())
        out.append(divmod(k, len(words)))
    return np.array(out)


def job(arg):
    a, b, i = arg
    g = _G
    rng = np.random.default_rng([SEED, i])
    Ab, Wb = g["unit"][b]
    pi = g["dict_of"](0, a, b)
    own, ph, sets = Ab[pi], g["cal"], g["sets"]
    S, Q = g["state"][a]
    D, M = dist(S, S), dist(Q, S)
    np.fill_diagonal(D, 0.0)
    f = np.empty(288, dtype=int)
    f[rng.permutation(288)] = np.arange(288) % 6
    out = {"recount": recount(D, M, own, Wb, ph, f)}
    Y, z = tp.embed(D, M)
    m = tp.learn(Y, own, ph)
    out["the receiver"] = tp.best(tp.read(m, z, Wb))
    flat = dict(tp.learn(Y, own, ph, shrink=1e9))       # every direction trusted the same
    out["errors not weighed"] = tp.best(tp.read(flat, z, Wb))
    # each word named by itself, the other left at its mean over the anchors
    alone = []
    for key, other in (("first", "second"), ("second", "first")):
        p = Wb @ m[key] + (own @ m[other]).mean(0)
        t = (z - m["mean"]) @ m["L"]
        alone.append((2 * t @ p.T - (p ** 2).sum(1)[None]).argmax(1))
    out["each word by itself"] = np.stack(alone, 1)
    # the two-word study's direction: one map from states to each word's own state, fitted at the receiver
    K, Kq = Y @ Y.T, z @ Y.T
    back = []
    for j in (0, 1):
        T = own[ph[:, j]]
        p = Kq @ np.linalg.solve(K + 0.1 * np.trace(K) / len(K) * np.eye(len(K)), T - T.mean(0)) + T.mean(0)
        back.append((unit(p) @ Wb.T).argmax(1))
    out["from states to words"] = np.stack(back, 1)
    for n in (144, 288, 432):
        s = np.sort(rng.permutation(len(ph))[:n])
        Y, z = tp.embed(D[np.ix_(s, s)], M[:, s], n - 16)
        out[f"{n} phrases"] = tp.best(tp.read(tp.learn(Y, own, ph[s]), z, Wb))
    kd, p = g["kinds"], out["the receiver"]
    wrong = (p != sets) & (kd[sets] >= 0)
    same = [int((wrong & (kd[p] == kd[sets]))[:, j].sum()) for j in (0, 1)]
    return {k: tp.marks(v, sets) for k, v in out.items()}, [int(v) for v in wrong.sum(0)], same


def main() -> int:
    receipt = json.loads((HERE / "receipt_phrase.json").read_text(encoding="utf-8"))["result"]
    held = receipt["held_out_models"]
    _, R, anchors, words, kinds, dict_of, _ = nl.fresh_world(False)
    z = np.load(HERE / "pairs_own_after.npz")
    cal, test = op.pairs()
    assert not set(cal.ravel().tolist()) & set(test.ravel().tolist())       # no test word in a shared phrase
    at, wt = {int(i): n for n, i in enumerate(anchors)}, {int(i): n for n, i in enumerate(words)}
    st, un = {}, {}
    for m in held:
        X = z[f"{m}|q"].astype(np.float64) * z[f"{m}|step"].astype(np.float64) + z[f"{m}|lo"].astype(np.float64)
        st[m] = X[:len(cal)], X[len(cal):]
        U = np.asarray(R[m], dtype=np.float64)
        U = unit(U - U[anchors].mean(0))
        un[m] = U[anchors], U[words]
    _G.update(state=st, unit=un, dict_of=dict_of, kinds=kinds, cal=np.array([[at[int(x)], at[int(y)]] for x, y in cal]),
              sets=np.array([[wt[int(x)], wt[int(y)]] for x, y in test]))
    pairs = [(a, b) for a in held for b in held if rf.FAMILY[a] != rf.FAMILY[b]]
    with Pool(4) as pool:
        got = pool.map(job, [(a, b, i) for i, (a, b) in enumerate(pairs)], chunksize=1)

    def cell(k):
        v = [g[0][k] for g in got]
        return {q: r(np.mean([x[q] for x in v])) for q in ("first", "second", "whole", "swapped")} | {
            "lowest_whole": r(min(x["whole"] for x in v))}
    W, S = np.array([g[1] for g in got]).sum(0), np.array([g[2] for g in got]).sum(0)
    H = receipt["held_out"]["after"]
    kd = kinds[_G["sets"]]
    n_kinds = np.bincount(kinds[kinds >= 0])
    out = {"note": "run after the sealed receipt existed; nothing here is a pass line", "seed": SEED, "pairs": len(pairs),
           "recount": cell("recount"), "receipt": {k: H[k] for k in ("first", "second", "whole", "swapped", "whole_min")},
           "parts": {k: cell(k) for k in ("the receiver", "errors not weighed", "each word by itself", "from states to words")},
           "phrases": {k: cell(k) for k in ("144 phrases", "288 phrases", "432 phrases")},
           "misses": {"first_words_of_a_kind_missed": int(W[0]), "named_one_of_the_same_kind": r(S[0] / W[0]),
                      "second_words_of_a_kind_missed": int(W[1]), "named_one_of_the_same_kind_second": r(S[1] / W[1]),
                      "chance_of_the_same_kind": r((n_kinds[kd[kd >= 0]] - 1).mean() / 287)}}
    (HERE / "checks_after_phrase.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
