"""TELEPATHY v1, words first, then sentences. Two models swap their words one at a time, unlabelled. Then one reads who
did what to whom and sends the state it formed, and the other says who acted, what they did and to whom, choosing each
noun from 5,175 words.

    python papers/mind-instrument/telepathy-v1/run_swap.py           the sealed run -> receipt_swap.json
    python papers/mind-instrument/telepathy-v1/run_swap.py --smoke   the six older models only, a rehearsal

The messages are the sentence study's (`sentence_test.npz`), the words are the vocabulary study's (`vocab_<model>.npz`),
and nothing new was read for this. The receiver is `telepathy_swap.py`. The dictionaries of the 288 anchors are found
here for every pair, from two tables of distances in hidden orders, with the forward test's search. A sender's list of
words reaches the receiver in an order drawn by seed.

The gates are read on the six models that were new in the sentence study. The older six are read too and gate nothing.

Everything is numpy, from committed arrays. Plan: PREREG_telepathy_v1_swap_2026_12_25.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from multiprocessing import Pool
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(REPO))

import own_pairs as op              # noqa: E402
import run_sentence as rs           # noqa: E402
import run_vocab as rv              # noqa: E402
import sentence_set as ss           # noqa: E402
import telepathy_phrase as tp       # noqa: E402
import telepathy_sentence as ts     # noqa: E402
import telepathy_swap as sw         # noqa: E402
import telepathy_vocab as tv        # noqa: E402
import vocab_set as vs              # noqa: E402

PREREG = "papers/mind-instrument/telepathy-v1/PREREG_telepathy_v1_swap_2026_12_25.md"
SEED = 20270127
GROUPS = rv.GROUPS                  # "fresh" gates, "set_aside" is reported
N_NOUNS = 192                       # the anchors that are in the shared tellings: the first 192 of the 288
MIN_FRESH = 5
LOCKED = ("run_swap.py", "telepathy_swap.py", *rv.LOCKED)
_W = {}
_r = rv._r


def marks(got, sent):
    """`ts.marks`, with `whole`: both nouns in their roles, the verb and the voice, all right."""
    out = ts.marks(got, sent)
    out["whole"] = float((got == sent).all(1).mean())
    return {k: _r(v) for k, v in out.items()}


def test_tellings():
    """The test tellings, with nouns as positions among the 5,175 words that are not anchors."""
    at = {int(p): i for i, p in enumerate(vs.others())}
    voc = ss.vocabulary()
    t = rs.tables()[1].copy()
    t[:, :2] = [[at[int(voc[a])], at[int(voc[b])]] for a, b in t[:, :2]]
    return t


def fit(a, tellings=None, words=None):
    """What a receiver learns of sender a's sentences, with the words told by `words`: products (anchor nouns with each
    other, words with anchor nouns). By default the sender's own, in the order of its list."""
    w = _W
    if words is None:
        N = w["near"][a]
        words = (tv.products(N[vs.anchors()][:N_NOUNS, :N_NOUNS]), tv.products(N[w["others"]][w["list"][a]][:, :N_NOUNS]))
    Y = w["place"][a]["table"]
    return sw.learn(Y, *words, w["shared"] if tellings is None else tellings, len(ss.VERBS))


def names(a, b, pi, near=None):
    """Receiver b's scores for its words (columns) on the entries of sender a's list (rows)."""
    return tv.scores(rv.model_of(a, b, pi, near=near), rv.sent(a)[_W["list"][a]])


def said(got, lab):
    """The entries a message was read as, by the names the receiver gave them."""
    out = got.copy()
    out[:, :2] = lab[got[:, :2]]
    return out


def sender_row(a):
    """Everything about sender a: the fit once, then each receiver's names for what was read."""
    w, I = _W, np.arange(len(vs.anchors()))
    q, t, z = w["list"][a], w["test"], w["place"][a]
    m = fit(a)
    got = {k: sw.read([m], [z[k]]) for k in ("mean", "one")}
    row = {"a": a, "group": w["group"][a], "explained_left_out": _r(m["explained_left_out"]),
           "own_names": {k: marks(said(g, q), t) for k, g in got.items()}, "pairs": []}
    nouns = np.unique(t[:, :2])
    at = np.argsort(q)                                              # entry of the list that carries word i
    r = np.random.default_rng([SEED, 5, w["names"].index(a)])
    bad = w["shared"].copy()
    bad[:, :2] = bad[r.permutation(len(bad)), :2]
    wrong = sw.read([fit(a, bad)], [z["mean"]])
    for b in w["names"]:
        if (a, b) not in w["dict"]:
            continue
        pi = w["dict"][(a, b)]
        lab = names(a, b, pi).argmax(1)
        p = {"b": b, "dictionary_right": _r((pi == I).mean()), "names_right": _r((lab == q).mean()),
             "noun_names_right": _r((lab[at[nouns]] == nouns).mean()),
             **{k: marks(said(g, lab), t) for k, g in got.items()},
             "wrong_tellings": marks(said(wrong, lab), t),
             "wrong_dictionary": marks(said(got["mean"], names(a, b, r.permutation(len(I))).argmax(1)), t),
             "spelling": marks(said(got["mean"], names(a, b, I, near=w["letters"]).argmax(1)), t),
             "true_dictionary": marks(said(got["mean"], names(a, b, I).argmax(1)), t)}
        N = w["near"][b]                                            # the sentence study's way: b's own words throughout
        A = vs.anchors()[pi[:N_NOUNS]]
        own = fit(a, words=(tv.products(N[A][:, pi[:N_NOUNS]]), tv.products(N[w["others"]][:, pi[:N_NOUNS]])))
        p["without_the_swap"] = marks(sw.read([own], [z["mean"]]), t)
        row["pairs"].append(p)
    return row


def chorus_row(arg):
    b, senders = arg
    w = _W
    models, orders = [], []
    for a in senders:
        models.append(fit(a))
        orders.append(names(a, b, w["dict"][(a, b)]).argmax(0))     # for each of b's words, the entry most like it
    got = sw.read(models, [w["place"][a]["mean"] for a in senders], orders)
    return {"b": b, "group": w["group"][b], "senders": senders, "read": marks(got, w["test"])}


def mean_of(cells):
    if not cells:
        return None
    out = {"n_rows": len(cells), **{k: _r(np.mean([c[k] for c in cells]), 6) for k in cells[0]}}
    out["whole_min"], out["both_min"] = (_r(min(c[k] for c in cells)) for k in ("whole", "both"))
    return out


def _embed(a):
    s = _W["sent"][a]
    out = {"table": tp.embed(s["table"], s["table"][:1], rs.RANK)[0]}
    for k in ("mean", "one"):
        out[k] = tp.embed(s["table"], s[k], rs.RANK)[1]
    return out


def load(smoke):
    group, near, wl, others, ctrl, stamp = rv.load()[1:]
    if smoke:
        group = {m: g for m, g in group.items() if g != "fresh"}
    names_ = list(group)
    meta = json.loads(rs.META.read_text(encoding="utf-8"))
    sent = {}
    with np.load(rs.FILES["shared"]) as s, np.load(rs.FILES["test"]) as t:
        for m in names_:
            S, T, O = (op.unpack(z[f"{p}{m}|q"], z[f"{p}{m}|lo"], z[f"{p}{m}|step"])
                       for z, p in ((s, ""), (t, "test|"), (t, "one|")))
            sent[m] = {"table": tp.distances(S, S), "mean": tp.distances(T, S), "one": tp.distances(O, S)}
    ctrl["set_is_the_plans"] = int(ctrl["set_is_the_plans"] and meta["set_sha256"] == ss.sha()
                                   and bool((vs.anchors()[:N_NOUNS] == ss.shared_nouns()).all()))
    stamp.update({p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (rs.FILES["shared"], rs.FILES["test"], rs.META)})
    return names_, group, near, wl, others, sent, ctrl, stamp


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    t0 = time.time()
    out = Path(a.out) if a.out else HERE / ("receipt_swap_smoke.json" if a.smoke else "receipt_swap.json")
    if out.exists() and not a.smoke:
        print(f"run_swap.py: {out} exists; a committed receipt is not rewritten. Pass --out.", file=sys.stderr)
        return 2
    names_, group, near, wl, others, sent, ctrl, stamp = load(a.smoke)
    n = {g: sum(v == g for v in group.values()) for g in GROUPS}
    ctrl.update({f"n_{g}": v for g, v in n.items()})
    ok = bool(ctrl["set_is_the_plans"] and ctrl["together_against_alone"] and ctrl["against_stored_words"]
              and ctrl["shapes_ok"] and (a.smoke or n["fresh"] >= MIN_FRESH))
    zero = {"whole": 0.0, "whole_min": 0.0}
    res = {"fresh": zero, "one_pass": {"fresh": zero}, "chorus": {"fresh": zero}, "above_spelling": 0.0, "above_no_swap": 0.0,
           "note": "the inputs fail the control"}
    if ok:
        _W.update({"near": near, "group": group, "others": others, "names": names_, "sent": sent, "shared": rs.tables()[0],
                   "test": test_tellings(), "letters": rv.letters(wl),
                   "list": {m: np.random.default_rng([SEED, 1, i]).permutation(len(others)) for i, m in enumerate(names_)}})
        rv._W.update(near=near, others=others)
        pairs = [(x, y) for x in names_ for y in names_
                 if x != y and group[x] == group[y] and rv.FAMILY[x] != rv.FAMILY[y]]
        with Pool(a.procs) as pool:                         # the workers are forked copies of _W
            got = pool.map(rv._search, [(x, y, s, i) for i, (x, y) in enumerate(pairs) for s in range(3)], chunksize=1)
            _W["place"] = dict(zip(names_, pool.map(_embed, names_, chunksize=1)))
        _W["dict"] = {p: np.concatenate([got[3 * i + s] + rv.NB * s for s in range(3)]) for i, p in enumerate(pairs)}
        rv._W["group"] = group
        with Pool(a.procs) as pool:
            H = pool.map(sender_row, names_, chunksize=1)
            C = pool.map(chorus_row, rv_jobs(names_, group), chunksize=1)
        X = {g: [dict(p, a=r["a"]) for r in H if r["group"] == g for p in r["pairs"]] for g in GROUPS}
        X = {g: v for g, v in X.items() if v}
        res = {"n_words": len(others), "n_sentences": len(others) * (len(others) - 1) * 2 * len(ss.VERBS),
               **{g: mean_of([p["mean"] for p in X[g]]) for g in X}, "one_pass": {g: mean_of([p["one"] for p in X[g]]) for g in X},
               **{k: {g: mean_of([p[k] for p in X[g]]) for g in X} for k in
                  ("without_the_swap", "spelling", "true_dictionary", "wrong_tellings", "wrong_dictionary")},
               "own_names": {g: mean_of([r["own_names"]["mean"] for r in H if r["group"] == g]) for g in X},
               **{k: {g: _r(np.mean([p[k] for p in X[g]])) for g in X} for k in
                  ("dictionary_right", "names_right", "noun_names_right")},
               "chorus": {g: mean_of([c["read"] for c in C if c["group"] == g]) for g in X}, "rows": H, "chorus_rows": C}
        g = "set_aside" if a.smoke else "fresh"
        res["fresh"] = res[g]
        res["above_spelling"] = _r(res[g]["whole"] - res["spelling"][g]["whole"])
        res["above_no_swap"] = _r(res[g]["whole"] - res["without_the_swap"][g]["whole"])
        for k in ("one_pass", "chorus"):
            res[k]["fresh"] = res[k][g]                     # a rehearsal scores the older six in the test's place
        ctrl["wrong_handshake_whole"] = max(res[k][g]["whole"] for k in ("wrong_tellings", "wrong_dictionary"))
        ok = ctrl["wrong_handshake_whole"] <= 0.01
    ctrl["ok"] = int(ok)
    res["control"] = ctrl
    from styxx.prereg_ci import rescore
    rec = {"prereg": PREREG, "smoke": bool(a.smoke), "seed": SEED, "arrays_sha256": stamp,
           "locked_sha256": {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in LOCKED},
           "versions": {"python": platform.python_version(), "numpy": np.__version__},
           "seconds": round(time.time() - t0, 1), "result": res}
    if a.smoke and not (REPO / PREREG).exists():
        sc = {"code": None, "verdict": "no plan yet", "gates": {}, "gates_sha256": None}
    else:
        sc = rescore((REPO / PREREG).read_text(encoding="utf-8"), rec)
    if sc["code"] is not None:
        print(f"run_swap.py: the plan's table does not score this run: {sc['code']} {sc['detail']}", file=sys.stderr)
        return 2
    rec.update(verdict=sc["verdict"], gates=sc["gates"], gates_sha256=sc["gates_sha256"])
    out.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k not in ("rows", "chorus_rows")}, indent=1))
    print(f"{rec['seconds']} s  verdict: {sc['verdict']}  gates {sc['gates']}  -> {out}")
    return 0


def rv_jobs(names_, group):
    """One sender of each other family for every receiver, as in the vocabulary study."""
    rv._W["group"] = group
    return rv.chorus_jobs(names_)


if __name__ == "__main__":
    sys.exit(main())
