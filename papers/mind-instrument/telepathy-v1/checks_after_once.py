"""Checks run after the sealed run with every event told once. They gate nothing.

    python papers/mind-instrument/telepathy-v1/checks_after_once.py      -> checks_after_once.json

1. Asked of the sentences as text: no sentence and no event is on both lists, and no list tells an event twice.
2. The labels the receivers gave the senders' lists, as the run stored them, counted again.
3. Every eighth message read again from the odds the run stored, by separate code: from states in place of distances, from a
   fit on rows of numbers in place of products, and over all 26.8 million pairs of words.
4. What the method rests on, looked at directly in every sender by a plain regression that is told every label: how alike a
   noun's mark on a sentence is when it stands first and when it stands last, beside the same for two different nouns.
5. A few messages as sent and as said, at even steps through the list, for the pair of models in the middle.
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
import run_once as ro               # noqa: E402
import run_scenes as rc             # noqa: E402
import run_sentence as rs           # noqa: E402
import run_unexplained as ru        # noqa: E402
import scene_set as sc              # noqa: E402
import sentence_set as ss           # noqa: E402
import telepathy_phrase as tp       # noqa: E402
import vocab_set as vs              # noqa: E402

STEP = 8
BOTH, EITHER = np.sqrt(0.75), np.sqrt(0.25)             # weights of what the two places of a noun share and do not, for 0.5 alike
_G = {}


def rows_of(first, last, verb, voice, own):
    """One row of numbers a sentence, from the odds of its parts: the two nouns added, and one less the other."""
    vo = (verb[:, :, None] * voice[:, None]).reshape(len(verb), -1)
    return np.concatenate([BOTH * (first + last) @ own, EITHER * (first - last) @ own, np.sqrt(0.5) * verb, np.sqrt(0.5) * voice,
                           0.5 * vo], 1)


def read_from(S, T, N, others, odds):
    """(who, whom, verb, voice) of every message, over all pairs of the sender's words."""
    last, verb, voice, first = np.split((odds / 255.0) ** 2, [192, 208, 210], axis=1)
    last, verb, voice, first = (x / x.sum(1, keepdims=True) for x in (last, verb, voice, first))
    A = vs.anchors()[:192]
    w, V = np.linalg.eigh(1.0 - N[A][:, :192] ** 2 / 2.0)
    k = w > 1e-10 * w.max()
    own, words = V[:, k] * np.sqrt(w[k]), (1.0 - N[others][:, :192] ** 2 / 2.0) @ V[:, k] / np.sqrt(w[k])
    m = S.mean(0)
    axes = np.linalg.svd(S - m, full_matrices=False)[2][:1500]
    Y, z = (S - m) @ axes.T, (T - m) @ axes.T
    X, f = rows_of(first, last, verb, voice, own), tp.word_folds(192)[np.column_stack([first.argmax(1), last.argmax(1)])]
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
    F = (words @ (BOTH * P[:d] + EITHER * P[d:2 * d])).astype(np.float32)
    L = (words @ (BOTH * P[:d] - EITHER * P[d:2 * d])).astype(np.float32)
    none = np.zeros((1, 192))
    rest = {(v, u): (rows_of(none, none, np.eye(16)[[v]], np.eye(2)[[u]], own) @ P)[0] for v in range(16) for u in (0, 1)}
    base = 2.0 * F @ L.T + (F ** 2).sum(1)[:, None] + (L ** 2).sum(1)[None]
    np.fill_diagonal(base, np.inf)
    got = np.zeros((len(z), 4), dtype=int)
    for i, x in enumerate(z):
        best = (np.inf, None)
        for h, c in rest.items():                           # the verb and the voice, from the 60 likeliest words
            t = (x - c).astype(np.float32)
            p, q = (F ** 2).sum(1) - 2 * F @ t, (L ** 2).sum(1) - 2 * L @ t
            s, u = np.argsort(p)[:60], np.argsort(q)[:60]
            val = float((base[np.ix_(s, u)] - 2 * (F[s] @ t)[:, None] - 2 * (L[u] @ t)[None]).min() + t @ t)
            if val < best[0]:
                best = (val, h)
        t = (x - rest[best[1]]).astype(np.float32)
        by_first = -2 * (F @ t) + np.concatenate([(base[r:r + 256] - 2 * (L @ t)).min(1) for r in range(0, len(F), 256)])
        n1 = int(by_first.argmin())
        n2 = int((base[n1] - 2 * (L @ t)).argmin())
        v, u = best[1]
        got[i] = (n1, n2, v, u) if u == 0 else (n2, n1, v, u)
    return got


def again(p):
    a, b = p
    g = _G
    rows = ro.lists(a, b)[0]
    return read_from(g["state"][a]["shared"][rows], g["state"][a]["new"][::STEP], g["near"][a], g["others"],
                     g["said"][f"odds|{a}|{b}"].astype(np.float64))


def alike(a):
    """The cosine between a noun's mark as the first and as the last noun, over the 192 nouns, and between two nouns' marks."""
    t, X = rs.tables()[0], _G["state"][a]["shared"]
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    first, last = np.where(t[:, 3] == 0, t[:, 0], t[:, 1]), np.where(t[:, 3] == 0, t[:, 1], t[:, 0])
    D = np.concatenate([np.eye(192)[first], np.eye(192)[last], np.eye(16)[t[:, 2]], np.eye(2)[t[:, 3]]], 1)
    D, Y = D - D.mean(0), X - X.mean(0)
    B = np.linalg.solve(D.T @ D + np.eye(D.shape[1]), D.T @ Y)
    F, L = (x - x.mean(0) for x in (B[:192], B[192:384]))
    F, L = (x / np.linalg.norm(x, axis=1, keepdims=True) for x in (F, L))
    C = F @ L.T
    return {"same_noun": round(float(np.diag(C).mean()), 4), "two_nouns": round(float((C.sum() - np.trace(C)) / (192 * 191)), 4),
            "nearest_is_itself": round(float((C.argmax(1) == np.arange(192)).mean()), 4)}


def main() -> int:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "receipt_once.json"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "checks_after_once.json"
    rec = json.loads(src.read_text(encoding="utf-8"))
    names, near, others, state, _, _ = ru.load(rec["group"])
    shared, test = rs.tables()[0], rc.in_vocabulary(ss.tellings(sc.events()), 2)
    ro._W.update(names=names, shared=shared)
    with np.load(src.with_name(src.stem + "_said.npz")) as z:
        said = {k: z[k] for k in z.files}
    _G.update(near=near, others=others, state=state, said=said)
    rows, noun = rec["result"]["rows"], [vs.words()[i] for i in vs.anchors()[:192]]
    text = [ss.texts(noun[x[0]], ss.VERBS[x[2]], noun[x[1]], x[3])[0] for x in shared]
    told = [f"{noun[x[0]]} {ss.VERBS[x[2]]} {noun[x[1]]}" for x in shared]
    common, q = {"sentences": 0, "events": 0, "told_twice": 0}, []
    for r in rows:
        ia, ib = ro.lists(r["a"], r["b"])
        common["sentences"] += len({text[i] for i in ia} & {text[i] for i in ib})
        common["events"] += len({told[i] for i in ia} & {told[i] for i in ib})
        common["told_twice"] += sum(len(x) - len({told[i] for i in x}) for x in (ia, ib))
        g, t = said[f"list|{r['a']}|{r['b']}"].astype(int), shared[ia]
        q.append([(g == t).all(1).mean(), (g[:, :2] == t[:, :2]).mean(), (g[:, 2] == t[:, 2]).mean(), (g[:, 3] == t[:, 3]).mean(),
                  ((g[:, :2] != t[:, :2]).sum(1) == 1).mean(), np.where(t[:, 3] == 0, g[:, 0] == t[:, 0], g[:, 1] == t[:, 1]).mean(),
                  np.where(t[:, 3] == 0, g[:, 1] == t[:, 1], g[:, 0] == t[:, 0]).mean()])
    keys = ("whole", "nouns", "verb", "voice", "one_noun_wrong", "first_noun", "last_noun")
    res = {"over_all_pairs": common, "sentences": [int(len(x)) for x in ro.lists(rows[0]["a"], rows[0]["b"])],
           "labels": dict(zip(keys, (round(float(x), 4) for x in np.mean(q, 0))))}
    pairs = [(r["a"], r["b"]) for r in rows]
    one, two, same = [], [], []
    with Pool(4) as pool:
        res["first_and_last_marks"] = dict(zip(names, pool.map(alike, names)))
        for i, g in enumerate(pool.imap(again, pairs, chunksize=1)):
            # the run says the receiver's names for what it heard, this reader the sender's own words, which are never misnamed
            h, t = said[f"messages|{'|'.join(pairs[i])}"].astype(int)[::STEP], test[::STEP]
            x, y = (h == t).all(1), (g == t).all(1)
            one.append(x.mean())
            two.append(y.mean())
            same.append((x == y).mean())
            print(i + 1, *pairs[i], round(float(x.mean()), 3), round(float(y.mean()), 3), flush=True)
    res["every_eighth_message"] = {"run": round(float(np.mean(one)), 4), "again": round(float(np.mean(two)), 4),
                                   "same_verdict": round(float(np.mean(same)), 4)}
    word = [vs.words()[i] for i in others]
    R = sorted(rows, key=lambda r: r["read_anyway"]["whole"])
    r = R[len(R) // 2]
    h = said[f"messages|{r['a']}|{r['b']}"].astype(int)

    def write(x):
        return f"the {word[x[0]]} {ss.VERBS[x[2]]} the {word[x[1]]}" + (" (passive)" if x[3] else "")
    res["middle_pair"] = {"a": r["a"], "b": r["b"], "whole": r["read_anyway"]["whole"]}
    res["middle_pair_sent_and_said"] = [[write(test[i]), write(h[i])] for i in range(0, len(test), 16)]
    out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
