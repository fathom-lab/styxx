"""Checks written and run AFTER receipt_tuned.json existed. They gate nothing.

    python papers/mind-instrument/telepathy-v1/checks_after_tuned.py      -> checks_after_tuned.json

On the 28 ordered cross-family pairs of the six set-aside models, with new messages under another seed:

  recount    the receiver written again from the plan's words, with no function of telepathy_tuned.py: every
             anchor left out by deleting it and solving afresh, whitening by a Cholesky factor in place of an
             eigenvalue root, the best set looked for from several starts, the count rule by a plain loop.
  scrambled  the same messages through a random dictionary.
  parts      what each part of the receiver adds, at four words, on the same messages.
  words      four-word recall by the kind of word: drawn words, and words of a hand-written kind.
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

import run_blend as rb              # noqa: E402
import run_nolist as nl             # noqa: E402
import telepathy_tuned as tt        # noqa: E402

SEED = 20270109
T = 60
_W = {}


def unit(X):
    return X / np.linalg.norm(X, axis=-1, keepdims=True)


def setup(a, b, pi):
    """The receiver from the plan's words: (map from a message's cosines, own words, both weighed; the same unweighed)."""
    R, anc, wrd = _W["R"], _W["anchors"], _W["words"]
    A = unit(np.asarray(R[a], float)[anc] - np.asarray(R[a], float)[anc].mean(0))
    mu = np.asarray(R[b], float)[anc].mean(0)
    B, V = unit(np.asarray(R[b], float)[anc] - mu), unit(np.asarray(R[b], float)[wrd] - mu)
    Q = np.linalg.qr(B.T)[0][:, :287] if B.shape[1] >= 288 else np.eye(B.shape[1])
    if B.shape[1] >= 288:                                   # the anchors' mean is zero: 287 directions hold them
        Q = np.linalg.svd(B, full_matrices=False)[2][:287].T
    X, W = (B @ Q)[pi], V @ Q
    GA, GB, n = A @ A.T, X @ X.T, len(X)
    lam = 0.3 * np.eye(n)

    def left_out(G):
        out = np.empty_like(X)
        for i in range(n):
            keep = np.arange(n) != i
            out[i] = np.linalg.solve(G[np.ix_(keep, keep)] + lam[1:, 1:], G[keep, i]) @ X[keep]
        return out
    E = left_out(GA) - left_out(GB)
    S = E.T @ E / n
    S = S + np.trace(S) / len(S) * np.eye(len(S))
    H = np.linalg.inv(np.linalg.cholesky(S)).T              # any root of the inverse gives the same cosines
    read, lens = np.linalg.solve(GA + lam, X), W @ X.T @ np.linalg.solve(GB + lam, X)
    return A, read @ H, unit(lens @ H), read, unit(lens), unit(W)


def unit_own(b, words=False):
    """The receiver's unit anchors, or its unit words, in its full space (the earlier receiver's arrays)."""
    R, anc = np.asarray(_W["R"][b], float), _W["anchors"]
    return unit(R[_W["words"] if words else anc] - R[anc].mean(0))


def messages(a, A, sets):
    R, anc, wrd = _W["R"], _W["anchors"], _W["words"]
    V = unit(np.asarray(R[a], float)[wrd] - np.asarray(R[a], float)[anc].mean(0))
    return unit(V[sets].mean(1)) @ A.T


def score(z, W, s):
    v = W[list(s)].sum(0)
    return float(v @ z / np.linalg.norm(v))


def best_set(z, W, k, rng):
    """Single exchanges until none helps, from the k nearest words and from three starts among the 20 nearest."""
    near = np.argsort(-(W @ z))
    starts = [near[:k]] + [rng.permutation(near[:20])[:k] for _ in range(3)]
    best = (-2.0, None)
    for s in starts:
        s, cur = [int(i) for i in s], score(z, W, s)
        while True:
            top = (cur, None)
            for i in range(k):
                rest = W[s[:i] + s[i + 1:]].sum(0) if k > 1 else np.zeros(W.shape[1])
                M = W + rest
                v = M @ z / np.maximum(np.linalg.norm(M, axis=1), 1e-9)
                v[s] = -2
                j = int(v.argmax())
                if v[j] > top[0] + 1e-9:
                    top = (float(v[j]), (i, j))
            if top[1] is None:
                break
            s[top[1][0]], cur = top[1][1], top[0]
        if cur > best[0]:
            best = (cur, s)
    return best


def one(arg):
    a, b, idx = arg
    rng = np.random.default_rng([SEED, idx])
    kinds = _W["kinds"]
    pi = _W["dict_of"](0, a, b)
    A, read, words, plain, lens, raw = setup(a, b, pi)
    beta = tt.count_rule([_W["tuned"](a, b)], np.random.default_rng([SEED, 1, idx]))[0]
    out = {"a": a, "b": b}
    count, whole = [], []
    for k in (1, 2, 3, 4):
        sets = np.stack([rng.permutation(288)[:k] for _ in range(T // 2 if k < 4 else T)])
        z = unit(messages(a, A, sets) @ read)
        for x, s in zip(z[: T // 2], sets):
            P = [best_set(x, words, m, rng) for m in range(1, 7)]       # up to 6 words here; the runner allows 8
            crit = [np.log(max(1 - c * c, 1e-6)) + beta * (m + 1) for m, (c, _) in enumerate(P)]
            m = int(np.argmin(crit)) + 1
            count.append(m == k)
            whole.append(m == k and set(P[m - 1][1]) == set(s.tolist()))
        if k == 4:
            got = [set(best_set(x, words, 4, rng)[1]) for x in z]
            hit = np.array([[w in g for w in s] for g, s in zip(got, sets)])
            out["four"] = float(hit.mean())
            kd = kinds[sets]
            out["drawn"], out["kinds"] = [int(hit[kd < 0].sum()), int((kd < 0).sum())], [int(hit[kd >= 0].sum()), int((kd >= 0).sum())]
            C = messages(a, A, sets)
            y = unit(C @ plain)
            rec = lambda S: float(np.mean([len(set(g) & set(s.tolist())) / 4 for g, s in zip(S, sets)]))   # noqa: E731
            t = _W["tuned"](a, b)
            zt, Wt, Gt = tt.hear([t], [C])
            out["runner"] = rec([tt.path(x, Wt, Gt, 4)[0][3] for x in zt])
            old = rb.rebuilder(np.sqrt(np.maximum(0.0, 2.0 - 2.0 * A @ A.T)), (unit_own(b))[pi])
            out["parts"] = {"the earlier receiver": rec([rb.peel(x, unit_own(b, True), 4) for x in old(np.sqrt(np.maximum(0.0, 2.0 - 2.0 * C)))]),
                            "its peel, on points rebuilt with the fixed ridge": rec([rb.peel(x, raw, 4) for x in y]),
                            "the same, scored as an equal mix, with exchanges": rec([best_set(x, raw, 4, rng)[1] for x in y]),
                            "peel, own words through the same blur": rec([rb.peel(x, lens, 4) for x in y]),
                            "the same blur, scored as an equal mix, with exchanges": rec([best_set(x, lens, 4, rng)[1] for x in y]),
                            "and directions weighed by the measured error": out["four"]}
            wrong = setup(a, b, rng.permutation(288))
            zz = unit(C @ wrong[1])
            out["scrambled"] = rec([best_set(x, wrong[2], 4, rng)[1] for x in zz[:20]] + [[] for _ in sets[20:]]) * len(sets) / 20
    out["count"], out["whole"] = float(np.mean(count)), float(np.mean(whole))
    return out


def main() -> int:
    import run_tuned as ru
    names, R, anchors, words, kinds, dict_of, _ = nl.fresh_world(False)
    F = {"reps": R, "anchors_of": [anchors], "words_of": [words], "dict_of": dict_of}
    _W.update(R=R, anchors=anchors, words=words, kinds=kinds, dict_of=dict_of,
              tuned=lambda a, b: ru.receiver(F, 0, a, b)[0])
    jobs = [(a, b) for a in rb.HELD for b in rb.HELD if rb.FAMILY[a] != rb.FAMILY[b]]
    with Pool(4) as pool:
        rows = pool.map(one, [(a, b, i) for i, (a, b) in enumerate(jobs)], chunksize=1)
    m = lambda f: round(float(np.mean([f(r) for r in rows])), 4)                                           # noqa: E731
    out = {"after": "receipt_tuned.json", "gates_nothing": True, "seed": SEED, "n_pairs": len(rows),
           "messages_a_pair": {"four words": T, "each length, untold": T // 2},
           "recount": {"four_word_recall_told": m(lambda r: r["four"]), "lowest_pair": round(min(r["four"] for r in rows), 4),
                       "four_word_recall_by_the_runners_own_receiver_on_the_same_messages": m(lambda r: r["runner"]),
                       "count_right_untold": m(lambda r: r["count"]), "whole_untold": m(lambda r: r["whole"])},
           "scrambled": {"four_word_recall_through_a_random_dictionary": m(lambda r: r["scrambled"]), "chance": round(4 / 288, 4)},
           "parts_four_words": {k: m(lambda r: r["parts"][k]) for k in rows[0]["parts"]},
           "four_word_recall_by_word": {f: round(sum(r[f][0] for r in rows) / sum(r[f][1] for r in rows), 4) for f in ("drawn", "kinds")},
           "rows": [{k: r[k] for k in ("a", "b", "four", "count", "whole")} for r in rows]}
    (HERE / "checks_after_tuned.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
