"""TELEPATHY v1, a whole vocabulary: a model reads one of 5,175 words and sends its distances to 288 shared anchors.
Another model says which of the 5,175 it was.

    python papers/mind-instrument/telepathy-v1/run_vocab.py           the sealed run -> receipt_vocab.json
    python papers/mind-instrument/telepathy-v1/run_vocab.py --smoke   made-up models, code check only

The words are `vocab_set.py`, the distances were read by `extract_vocab.py`, the receiver is `telepathy_vocab.py`. The
dictionaries of anchors are found here, for every pair, from each model's own table of distances, both in hidden orders,
with the forward test's search. The gates are read on six models that no telepathy study had read before the sentence
study. The six set aside by the earlier studies are read too and gate nothing.

Everything is numpy, from committed arrays. Plan: PREREG_telepathy_v1_vocab_2026_12_25.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from math import lgamma
from multiprocessing import Pool
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(REPO))

import extract_vocab as xv          # noqa: E402
import run_forward as rf            # noqa: E402
import run_sentence as rs           # noqa: E402
import telepathy_vocab as tv        # noqa: E402
import vocab_set as vs              # noqa: E402

PREREG = "papers/mind-instrument/telepathy-v1/PREREG_telepathy_v1_vocab_2026_12_25.md"
SEED = 20270126
FAMILY = rs.FAMILY
NB = 96
GROUPS = ("fresh", "set_aside")
MIN_FRESH = 5
SIZES = (288, 1000, 2500)           # shorter candidate lists, for the reported curve
FEWER = (16, 32, 64, 96, 192)       # fewer anchors, full numbers, for the reported curve
LOCKED = ("run_vocab.py", "telepathy_vocab.py", "vocab_set.py", "extract_vocab.py", "telepathy_phrase.py",
          "run_sentence.py", "telepathy_sentence.py", "sentence_set.py", "extract_sentences.py", "extract_pairs_own.py",
          "extract_reps_clean.py", "own_pairs.py", "fresh_words.py", "run_blend.py", "run_nolist.py", "run_interpreter.py",
          "run_forward.py", "telepathy_landmarks.py", "run_landmarks.py", "telepathy_search.py", "telepathy_lib.py",
          "run.py")
_W = {}


def _r(x, nd=4):
    return round(float(x), nd)


def letters(wl: list) -> np.ndarray:
    """Every word's distances to the anchors as if a word were its letters: counts of the runs of one, two and three
    letters in " word ", centred on the anchors and made unit length."""
    runs = [[f" {w.lower()} "[i:i + n] for n in (1, 2, 3) for i in range(len(w) + 3 - n)] for w in wl]
    at = {g: i for i, g in enumerate(sorted({g for x in runs for g in x}))}
    X = np.zeros((len(runs), len(at)), dtype=np.float32)
    for i, x in enumerate(runs):
        for g in x:
            X[i, at[g]] += 1
    A = vs.anchors()
    U = X - X[A].mean(0)
    U /= np.linalg.norm(U, axis=1, keepdims=True) + 1e-12
    return np.sqrt(np.maximum(0.0, 2.0 - 2.0 * (U @ U[A].T).astype(np.float64)))


def _search(arg):
    a, b, s, idx = arg
    A, B = (_W["near"][m][vs.anchors()][NB * s:NB * (s + 1), NB * s:NB * (s + 1)] for m in (a, b))
    return rf._hidden(A, B, [SEED, s, idx], True)


def model_of(a, b, pi, part=None, near=None):
    """Receiver b's model of sender a: which of b's anchors each of a's is (`pi`), and the anchors in use (`part`)."""
    N = _W["near"][b] if near is None else near
    A, O = vs.anchors(), _W["others"]
    part = np.arange(len(A)) if part is None else part
    G, V = N[A][:, pi[part]][pi[part]], N[O][:, pi[part]]
    return tv.learn(_W["near"][a][A][np.ix_(part, part)], tv.products(G), tv.products(V))


def sent(a, part=None):
    M = _W["near"][a][_W["others"]]
    return M if part is None else M[:, part]


def list_curve(rank, n_all, sizes):
    """The share right with a shorter list: the chance that none of the words that beat the one sent is among a random
    draw of size - 1 of the others."""
    def lc(x, y):
        return lgamma(x + 1) - lgamma(y + 1) - lgamma(x - y + 1) if x >= y else -np.inf
    v, c = np.unique(rank, return_counts=True)
    out = {}
    for n in sizes:
        if n < n_all:
            p = [np.exp(lc(n_all - 1 - k, n - 1) - lc(n_all - 1, n - 1)) for k in v.tolist()]
            out[str(n)] = _r(np.dot(p, c) / c.sum())
    return out


def marks(S):
    k = tv.ranks(S)
    out = {"top1": _r((k == 0).mean()), "top10": _r((k < 10).mean()), "median_rank": int(np.median(k)) + 1}
    return k, out


def pair_row(arg):
    a, b, idx = arg
    w, I = _W, np.arange(len(vs.anchors()))
    pi = I if a == b else w["dict"][(a, b)]
    row = {"a": a, "b": b, "self": a == b, "group": w["group"][b], "dictionary_right": _r((pi == I).mean())}
    m = model_of(a, b, pi)
    S = tv.scores(m, sent(a))
    k, row["all"] = marks(S)
    row["all"]["explained_left_out"] = _r(m["explained_left_out"])
    if a == b:
        return row
    row["list_curve"] = list_curve(k, len(k), SIZES)
    row["by_group"] = {g: _r((k[i] == 0).mean()) for g, i in w["word_groups"].items() if len(i)}
    miss = np.flatnonzero(k > 0)
    said = S[miss].argmax(1)
    wl = [w["words"][i].lower() for i in w["others"]]
    row["misses_same_first_four"] = _r(np.mean([wl[i][:4] == wl[j][:4] for i, j in zip(miss, said)])) if len(miss) else None
    r = np.random.default_rng([SEED, 7, idx])
    row["wrong_dictionary"] = marks(tv.scores(model_of(a, b, r.permutation(len(I))), sent(a)))[1]
    row["true_dictionary"] = marks(tv.scores(model_of(a, b, I), sent(a)))[1]
    row["spelling"] = marks(tv.scores(model_of(a, b, I, near=w["letters"]), sent(a)))[1]
    s = vs.short()
    m = model_of(a, b, pi, s)
    row["short"] = marks(tv.scores(m, tv.short(m["table"], sent(a, s), vs.BITS)))[1]
    per = np.random.default_rng([SEED, 8]).permutation(len(I))
    row["fewer_anchors"] = {str(n): marks(tv.scores(model_of(a, b, pi, np.sort(per[:n])), sent(a, np.sort(per[:n]))))[1]["top1"]
                            for n in FEWER}
    return row


def chorus_row(arg):
    b, senders = arg
    S = sum(tv.scores(model_of(a, b, _W["dict"][(a, b)]), sent(a)) for a in senders)
    return {"b": b, "group": _W["group"][b], "senders": senders, **marks(S)[1]}


def chorus_jobs(names):
    out = []
    for g in GROUPS:
        pool = [m for m in names if _W["group"][m] == g]
        for b in pool:
            s, seen = [], {FAMILY[b]}
            for a in pool:
                if FAMILY[a] not in seen:
                    seen.add(FAMILY[a])
                    s.append(a)
            if s:
                out.append((b, s))
    return out


def mean_of(cells, key="top1"):
    if not cells:
        return None
    out = {"n_rows": len(cells)}
    for k in cells[0]:
        v = [c[k] for c in cells if c[k] is not None]
        out[k] = _r(np.mean(v), 6) if v else None
        if k == key:
            out[f"{k}_min"] = _r(min(v))
    return out


def load():
    fresh = [f[0] for f in xv.xs.FRESH]
    meta = json.loads((HERE / xv.META).read_text(encoding="utf-8"))
    names = [m for m in [*fresh, *xv.SET_ASIDE] if m in meta["models"]]
    near, stamp = {}, {xv.META: hashlib.sha256((HERE / xv.META).read_bytes()).hexdigest()}
    for m in names:
        p = HERE / f"vocab_{m}.npz"
        with np.load(p) as z:
            near[m] = xv.unpack(z["near"])
        stamp[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    ok = {k: int(all(v[k]["ok"] for v in meta["models"].values() if k in v))
          for k in ("together_against_alone", "against_stored_words")}
    ctrl = {"set_is_the_plans": int(meta["set_sha256"] == vs.sha() and meta["n_words"] == len(vs.words())),
            "models_present": names, "models_missing": [m for m in [*fresh, *xv.SET_ASIDE] if m not in names], **ok,
            "shapes_ok": int(all(v.shape == (len(vs.words()), len(vs.anchors())) for v in near.values()))}
    return names, {m: "fresh" if m in fresh else "set_aside" for m in names}, near, vs.words(), vs.others(), ctrl, stamp


def made_up(seed=51, n_others=1200, d=60):
    """Made-up models: one shared space of kinds and words, each model seeing it turned, with noise of its own."""
    r = np.random.default_rng(seed)
    names = [f[0] for f in xv.xs.FRESH][:4] + list(xv.SET_ASIDE)[:3]
    n = 576 + n_others
    Z = r.standard_normal((60, d))[r.integers(60, size=n)] + 0.9 * r.standard_normal((n, d))
    near = {m: xv.unpack(xv.pack(xv.near((Z + 0.45 * r.standard_normal(Z.shape)) @ np.linalg.qr(r.standard_normal((d, d)))[0])))
            for m in names}
    o = vs.others()
    ctrl = {"set_is_the_plans": 1, "models_present": names, "models_missing": [], "together_against_alone": 1,
            "against_stored_words": 1, "shapes_ok": 1}
    return names, {m: "fresh" if i < 4 else "set_aside" for i, m in enumerate(names)}, near, vs.words()[:n], o[o < n], ctrl, None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    t0 = time.time()
    out = Path(a.out) if a.out else HERE / ("receipt_vocab_smoke.json" if a.smoke else "receipt_vocab.json")
    if out.exists() and not a.smoke:
        print(f"run_vocab.py: {out} exists; a committed receipt is not rewritten. Pass --out.", file=sys.stderr)
        return 2
    names, group, near, wl, others, ctrl, stamp = made_up() if a.smoke else load()
    n = {g: sum(v == g for v in group.values()) for g in GROUPS}
    ctrl.update({f"n_{g}": v for g, v in n.items()})
    ok = bool(ctrl["set_is_the_plans"] and ctrl["together_against_alone"] and ctrl["against_stored_words"]
              and ctrl["shapes_ok"] and (a.smoke or n["fresh"] >= MIN_FRESH))
    zero = {"top1": 0.0, "top1_min": 0.0, "top10": 0.0}
    res = {"fresh": zero, "short": {"fresh": zero}, "chorus": {"fresh": zero}, "above_spelling": 0.0,
           "note": "the inputs fail the control"}
    if ok:
        _W.update({"near": near, "group": group, "words": wl, "others": others, "letters": letters(wl),
                   "word_groups": {g: i[i < len(others)] for g, i in vs.groups().items()}})
        pairs = [(x, y) for x in names for y in names if x != y and group[x] == group[y] and FAMILY[x] != FAMILY[y]]
        with Pool(a.procs) as pool:                         # the workers are forked copies of _W
            got = pool.map(_search, [(x, y, s, i) for i, (x, y) in enumerate(pairs) for s in range(3)], chunksize=1)
        _W["dict"] = {p: np.concatenate([got[3 * i + s] + NB * s for s in range(3)]) for i, p in enumerate(pairs)}
        with Pool(a.procs) as pool:
            H = pool.map(pair_row, [(x, y, i) for i, (x, y) in enumerate(pairs + [(m, m) for m in names])], chunksize=1)
            C = pool.map(chorus_row, chorus_jobs(names), chunksize=1)
        X = {g: [r for r in H if r["group"] == g and not r["self"]] for g in GROUPS}
        X = {g: v for g, v in X.items() if v}
        res = {"n_words": len(others), "chance": _r(1 / len(others), 6), **{g: mean_of([r["all"] for r in X[g]]) for g in X},
               "same_model": mean_of([r["all"] for r in H if r["self"]])}
        for k in ("short", "spelling", "wrong_dictionary", "true_dictionary"):
            res[k] = {g: mean_of([r[k] for r in X[g]]) for g in X}
        for k in ("list_curve", "fewer_anchors", "by_group"):
            res[k] = {g: {c: _r(np.mean([r[k][c] for r in X[g]])) for c in X[g][0][k]} for g in X}
        res["chorus"] = {g: mean_of([{k: c[k] for k in ("top1", "top10", "median_rank")} for c in C if c["group"] == g])
                         for g in X}
        res["dictionary_right"] = {g: _r(np.mean([r["dictionary_right"] for r in X[g]])) for g in X}
        res["above_spelling"] = _r(res["fresh"]["top1"] - res["spelling"]["fresh"]["top1"])
        res.update(rows=H, chorus_rows=C)
        ctrl["wrong_dictionary_top1"] = res["wrong_dictionary"]["fresh"]["top1"]
        ctrl["same_model_top1_min"] = res["same_model"]["top1_min"]
        ok = ctrl["wrong_dictionary_top1"] <= 0.01 and ctrl["same_model_top1_min"] >= 0.95
    ctrl["ok"] = int(ok)
    res["control"] = ctrl
    from styxx.prereg_ci import rescore
    rec = {"prereg": PREREG, "smoke": bool(a.smoke), "seed": SEED, "arrays_sha256": stamp,
           "locked_sha256": {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in LOCKED},
           "versions": {"python": platform.python_version(), "numpy": np.__version__},
           "seconds": round(time.time() - t0, 1), "result": res}
    sc = rescore((REPO / PREREG).read_text(encoding="utf-8"), rec)
    if sc["code"] is not None:
        print(f"run_vocab.py: the plan's table does not score this run: {sc['code']} {sc['detail']}", file=sys.stderr)
        return 2
    rec.update(verdict=sc["verdict"], gates=sc["gates"], gates_sha256=sc["gates_sha256"])
    out.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k not in ("rows", "chorus_rows")}, indent=1))
    print(f"{rec['seconds']} s  verdict: {sc['verdict']}  gates {sc['gates']}  -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
