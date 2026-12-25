"""Checks run after the sealed sentence run. They gate nothing.

    python papers/mind-instrument/telepathy-v1/checks_after_sentence.py      -> checks_after_sentence.json

1. The gated readings on the fresh models, counted again by a receiver written a second time: it works from the sender's
   states themselves in place of their distances, writes every telling out as a row of features, and fits those. The
   words' places, the found dictionaries, the folds and the constants are the plan's; the arithmetic is not shared.
2. What a receiver that finds the two nouns and guesses the roles would read, for the same messages.
3. The same readings with the true dictionary in place of the found one, to see how much of the loss is the dictionary's.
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
import run_sentence as rs           # noqa: E402
import sentence_set as ss           # noqa: E402
import telepathy_phrase as tp       # noqa: E402

SHARE = {"apart": (0, 0, 1), "roles": (1, 0, 0), "order": (0, 1, 0), "mixed": (1 / 3, 1 / 3, 1 / 3)}
_G = {}


def features(U, t, form):
    """One row a telling: the nouns in the slots the form allows, then verb, voice and verb-in-voice."""
    by_role, by_place, by_both = (np.sqrt(x) for x in SHARE[form])
    n, d = len(t), U.shape[1]
    who, whom, verb, passive = U[t[:, 0]], U[t[:, 1]], t[:, 2], t[:, 3] == 1
    first, last = np.where(passive[:, None], whom, who), np.where(passive[:, None], who, whom)
    X = np.zeros((n, 8 * d + 16 + 2 + 32))
    X[:, :d], X[:, d:2 * d] = by_role * who, by_role * whom
    X[:, 2 * d:3 * d], X[:, 3 * d:4 * d] = by_place * first, by_place * last
    X[~passive, 4 * d:5 * d], X[~passive, 5 * d:6 * d] = by_both * who[~passive], by_both * whom[~passive]
    X[passive, 6 * d:7 * d], X[passive, 7 * d:8 * d] = by_both * who[passive], by_both * whom[passive]
    i, k = np.arange(n), 8 * d
    X[i, k + verb] = np.sqrt(0.5)
    X[i, k + 16 + t[:, 3]] = np.sqrt(0.5)
    X[i, k + 18 + 2 * verb + t[:, 3]] = 0.5
    return X


def fit(X, Y):
    K = X @ X.T
    m = Y.mean(0)
    return m, X.T @ np.linalg.solve(K + np.trace(K) / len(K) * np.eye(len(K)), Y - m)


def recount(arg):
    a, b, form, true = arg
    g = _G
    S, T = g["S"][a], g["T"][a]
    m = S.mean(0)
    axes = np.linalg.svd(S - m, full_matrices=False)[2][:1500]
    Y, z = (S - m) @ axes.T, (T - m) @ axes.T
    R = np.asarray(g["reps"][b], dtype=np.float64)
    R = R - R[op.anchors()].mean(0)
    R /= np.linalg.norm(R, axis=1, keepdims=True)
    own, words = R[ss.shared_nouns()], R[ss.vocabulary()]
    if not true:
        own = own[g["dict"][(a, b)]]
    # the receiver's nouns in the few directions its own nouns span: products stay the same
    turn = np.linalg.svd(own, full_matrices=False)[2]
    own, words = own @ turn.T, words @ turn.T
    X, f = features(own, g["shared"], form), g["folds"][g["shared"][:, :2]]
    E = np.zeros_like(Y)
    for k in range(tp.FOLDS):
        out = (f == k).any(1)
        mu, B = fit(X[~out], Y[~out])
        E[out] = Y[out] - mu - X[out] @ B
    C = E.T @ E / len(E)
    C += 0.2 * np.trace(C) / len(C) * np.eye(len(C))
    w, V = np.linalg.eigh(C)
    W = V / np.sqrt(w)                                       # another square root of the same weights
    mu, B = fit(X, Y)
    n, zero = len(words), np.zeros((1, words.shape[1]))
    P, z = B @ W, (z - mu) @ W
    U = np.concatenate([words, zero])                        # row n: no noun
    best, got = np.full(len(z), np.inf), np.zeros((len(z), 4), dtype=int)
    for voice in (0, 1):
        for verb in range(16):
            row = np.full((n, 4), n)
            row[:, 2:] = verb, voice
            alone = features(U, row[:1], form) @ P           # verb and voice with no noun
            row[:, 0] = np.arange(n)
            p = features(U, row, form) @ P - alone           # each word as the one who acts
            row[:, 0], row[:, 1] = n, np.arange(n)
            q = features(U, row, form) @ P - alone           # and as the one acted on
            t = z - alone
            base = 2 * p @ q.T + (p ** 2).sum(1)[:, None] + (q ** 2).sum(1)[None]
            np.fill_diagonal(base, np.inf)
            tp_, tq = t @ p.T, t @ q.T
            t2 = (t ** 2).sum(1)
            for i in range(len(z)):
                D = base - 2 * tp_[i][:, None] - 2 * tq[i][None]
                j = int(D.argmin())
                v = D.flat[j] + t2[i]
                if v < best[i]:
                    best[i], got[i] = v, (j // n, j % n, verb, voice)
    s = g["test"]
    a_, b_ = got[:, 0] == s[:, 0], got[:, 1] == s[:, 1]
    turned = (got[:, 0] == s[:, 1]) & (got[:, 1] == s[:, 0])
    pas = s[:, 3] == 1
    found = (a_ & b_) | turned
    return {"a": a, "b": b, "true_dictionary": true, "dictionary_right": float((g["dict"][(a, b)] == np.arange(192)).mean()),
            "both": float((a_ & b_).mean()), "verb": float((got[:, 2] == s[:, 2]).mean()),
            "both_nouns_either_way": float(found.mean()),
            "passive_right_way": float((a_ & b_)[pas].sum() / found[pas].sum()) if found[pas].any() else None}


def main() -> int:
    rec = json.loads((HERE / "receipt_sentence.json").read_text(encoding="utf-8"))["result"]
    names, group, reps, _, _, _, _ = rs.load()
    fresh = [m for m in names if group[m] == "fresh"]
    shared, test = rs.tables()
    with np.load(rs.FILES["shared"]) as s, np.load(rs.FILES["test"]) as t:
        S = {m: op.unpack(s[f"{m}|q"], s[f"{m}|lo"], s[f"{m}|step"]) for m in fresh}
        T = {m: op.unpack(*(t[f"test|{m}|{k}"] for k in ("q", "lo", "step"))) for m in fresh}
    _G.update({"reps": reps, "S": S, "T": T, "shared": shared, "test": test, "dict": rs.find(fresh, reps, 4),
               "folds": tp.word_folds(len(ss.shared_nouns()))})
    form = rec["form_kept_on_practice_models"]
    pairs = [(a, b, form, true) for true in (False, True) for a in fresh for b in fresh if a != b]
    with Pool(4) as pool:
        both = pool.map(recount, pairs, chunksize=1)
    rows = [r for r in both if not r["true_dictionary"]]
    seal = {(r["a"], r["b"]): r["forms"][form] for r in rec["rows"] if not r["self"]}
    gap = {k: max(abs(r[k] - seal[r["a"], r["b"]][k]) for r in rows) for k in ("both", "verb")}
    out = {"form": form, "n_pairs": len(rows),
           "recount": {k: round(float(np.mean([r[k] for r in rows if r[k] is not None])), 6)
                       for k in ("both", "verb", "both_nouns_either_way", "passive_right_way")},
           "recount_both_min": round(min(r["both"] for r in rows), 4),
           "sealed": {k: rec["fresh"][k] for k in ("both", "both_min", "verb", "passive_right_way")},
           "largest_gap_in_one_pair": {k: round(v, 4) for k, v in gap.items()},
           "find_both_nouns_and_guess_the_roles": round(float(np.mean([r["both_nouns_either_way"] for r in rows])) / 2, 6),
           "with_the_true_dictionary": {
               "both": round(float(np.mean([r["both"] for r in both if r["true_dictionary"]])), 6),
               "both_min": round(min(r["both"] for r in both if r["true_dictionary"]), 4)},
           "rows": both}
    (HERE / "checks_after_sentence.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
