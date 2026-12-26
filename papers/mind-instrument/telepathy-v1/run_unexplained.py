"""TELEPATHY v1, nothing explained: does one model read another's new sentences when no sentence was ever explained to it?

    python papers/mind-instrument/telepathy-v1/run_unexplained.py           the sealed run -> receipt_unexplained.json
    python papers/mind-instrument/telepathy-v1/run_unexplained.py --older   the same on the older six, gates nothing

Both models have read a list of sentences and swapped their words. Three pairs of lists, cut from the sentence study's 1,536
shared sentences: the same list in two hidden orders; 1,024 each with 512 in common; 1,024 and 768 with 256 in common.
Nobody says which are in common, or what any of the sender's says. The messages are the scenes study's 384 new events.

The words are read by `telepathy_vocab.py`, the messages by `telepathy_swap.py`, both unchanged. What is new is
`telepathy_unexplained.py`, which gives the sender's sentences their labels. `told` is the same reading with the labels
given, as in every study before.

Everything is numpy, from committed arrays. Plan: PREREG_telepathy_v1_unexplained_2026_12_25.md.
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
import run_scenes as rc             # noqa: E402
import run_sentence as rs           # noqa: E402
import run_swap as rw               # noqa: E402
import run_vocab as rv              # noqa: E402
import scene_set as sc              # noqa: E402
import sentence_set as ss           # noqa: E402
import telepathy_phrase as tp       # noqa: E402
import telepathy_swap as sw         # noqa: E402
import telepathy_unexplained as tu  # noqa: E402
import telepathy_vocab as tv        # noqa: E402
import vocab_set as vs              # noqa: E402

PREREG = "papers/mind-instrument/telepathy-v1/PREREG_telepathy_v1_unexplained_2026_12_25.md"
SEED = 20270311
LISTS = {"same": (1536, 1536, 1536), "half": (1024, 1024, 512), "quarter": (1024, 768, 256), "none": (768, 768, 0)}
READ = ("same", "half", "quarter")                      # the last pair of lists has nothing in common: a control
MIN_FRESH = 5
LOCKED = ("run_unexplained.py", "telepathy_unexplained.py", *rc.LOCKED)
N_VERBS = len(ss.VERBS)
_W = {}
_r = rv._r


def lists(kind, a, b):
    """Which shared sentences the sender has read, in its order, and which the receiver has, in its own."""
    n, m, both = LISTS[kind]
    names = _W["names"]
    p = np.random.default_rng([SEED, 2, READ.index(kind) if kind in READ else 9, names.index(a)]).permutation(2 * ss.N_SHARED)
    r = np.random.default_rng([SEED, 3, READ.index(kind) if kind in READ else 9, names.index(a), names.index(b)])
    return p[:n], r.permutation(np.concatenate([p[:both], p[n:n + m - both]]))


def places(a, rows):
    """The sender's sentences and the messages, placed by the distances among the sentences it has sent."""
    S = _W["state"][a]["shared"][rows]
    D = tp.distances(S, S)
    A, z = tp.embed(D, tp.distances(_W["state"][a]["new"], S), min(rs.RANK, len(rows) - 24))
    return D, A, z


def label(a, b, kind, pi, seed=0):
    """What receiver b takes sender a's sentences to say, in a's anchors; and how that compares with what they say."""
    w, d = _W, tp.distances
    ia, ib = lists(kind, a, b)
    D, A, _ = places(a, ia)
    Sb, Aa, Ab = w["state"][b]["shared"][ib], w["state"][a]["anchors"], w["state"][b]["anchors"]
    Db = d(Sb, Sb)
    B = tp.embed(Db, Db[:1], tu.TURN)[0]
    G = tv.products(w["near"][a][vs.anchors()][:rw.N_NOUNS, :rw.N_NOUNS])
    of = np.argsort(pi)                                     # b's anchor j is a's anchor of[j]
    tell = w["shared"][ib].copy()
    tell[:, :2] = np.minimum(of[tell[:, :2]], rw.N_NOUNS - 1)
    rng = np.random.default_rng([SEED, 4, seed, w["names"].index(a), w["names"].index(b)])
    to, sure, seeds = tu.match(tu.towards(D, d(Aa, Aa), d(w["state"][a]["shared"][ia], Aa)),
                               tu.towards(Db, d(Ab, Ab), d(Sb, Ab))[:, pi], A, B, G, tell, N_VERBS, rng)
    got, keep = tu.teach(A, G, tell[to], sure > -9, seeds, N_VERBS, rng)
    true, common = w["shared"][ia], np.isin(ia, ib)
    right = ib[to] == ia
    whole = (got == true).all(1)
    return got, {"found": _r(right[common].mean()) if common.any() else 0.0, "kept": int(keep.sum()),
                 "kept_right": _r(right[keep].mean()) if keep.any() else 0.0,
                 "common_kept": _r((keep & right)[common].mean()) if common.any() else 0.0,
                 "labels_right": _r(whole.mean()),
                 "never_read_right": _r(whole[~common].mean()) if (~common).any() else 0.0}


def reader(a, rows, labels):
    N, w = _W["near"][a], _W
    G = tv.products(N[vs.anchors()][:rw.N_NOUNS, :rw.N_NOUNS])
    W = tv.products(N[w["others"]][w["list"][a]][:, :rw.N_NOUNS])
    _, A, z = places(a, rows)
    return sw.learn(A, G, W, labels, N_VERBS), z


def mended(pair):
    """The dictionary of anchors after `mend`, and the receiver's scores for the sender's list with it."""
    (a, b), w = pair, _W
    pi = tu.mend(lambda p: rw.names(a, b, p), rv.sent(a)[w["list"][a]], w["near"][b][w["others"]], w["dict"][pair])
    S = rw.names(a, b, pi)
    return pi, S.argmax(1), S.argmax(0)


def told_row(arg):
    a, kind = arg
    rows = lists(kind, a, a)[0]                             # the sender's list does not depend on the receiver
    m, z = reader(a, rows, _W["shared"][rows])
    return sw.read([m], [z])


def pair_row(arg):
    (a, b), kind = arg
    w, t = _W, _W["test"]
    pi, lab, _ = w["mended"][(a, b)]
    rows = lists(kind, a, b)[0]
    got, about = label(a, b, kind, pi)
    m, z = reader(a, rows, got)
    heard = rw.said(sw.read([m], [z]), lab)
    return got, heard, {"a": a, "b": b, "lists": kind, **about, "read": rw.marks(heard, t),
                        "told": rw.marks(rw.said(w["told"][(a, kind)], lab), t)}


def control_row(arg):
    """The same list with the anchors dealt at random, and two lists with nothing in common: nothing may be read."""
    (a, b), kind = arg
    w = _W
    pi, lab, _ = w["mended"][(a, b)]
    if kind == "same":
        pi = np.random.default_rng([SEED, 6, w["names"].index(a)]).permutation(len(pi))
    got, about = label(a, b, kind, pi, seed=1)
    m, z = reader(a, lists(kind, a, b)[0], got)
    return {"a": a, "b": b, "lists": kind, **about, "whole": rw.marks(rw.said(sw.read([m], [z]), lab), w["test"])["whole"]}


def chorus_row(arg):
    b, senders, kind = arg
    w, models, z, orders = _W, [], [], []
    for a in senders:
        m, x = reader(a, lists(kind, a, b)[0], w["labels"][(a, b, kind)])
        models.append(m)
        z.append(x)
        orders.append(w["mended"][(a, b)][2])
    return {"b": b, "lists": kind, "senders": senders, "read": rw.marks(sw.read(models, z, orders), w["test"])}


def load(group):
    """The words, sentences and controls of the scenes study, for one group of models, with the states they came from."""
    names, groups, near, _, others, _, ctrl, stamp = rc.load()
    names = [m for m in names if groups[m] == group]
    reps = rs.load()[2]
    state = {}
    with np.load(rs.FILES["shared"]) as s, np.load(rc.FILES[1]) as t:
        for m in names:
            state[m] = {k: np.asarray(op.unpack(z[f"{p}{m}|q"], z[f"{p}{m}|lo"], z[f"{p}{m}|step"]), dtype=np.float64)
                        for k, z, p in (("shared", s, ""), ("new", t, "new|"))}
            state[m]["anchors"] = np.asarray(reps[m], dtype=np.float64)[op.anchors()]
    stamp.update({p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in rs.FILES.values()})
    return names, near, others, state, ctrl, stamp


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--older", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    t0 = time.time()
    out = Path(a.out) if a.out else HERE / ("practice_unexplained.json" if a.older else "receipt_unexplained.json")
    if out.exists():
        print(f"run_unexplained.py: {out} exists; a receipt is not rewritten. Pass --out.", file=sys.stderr)
        return 2
    group = "set_aside" if a.older else "fresh"
    names, near, others, state, ctrl, stamp = load(group)
    ctrl.update(models_read=names, n_models=len(names))
    ok = bool(ctrl["set_is_the_plans"] and ctrl["together_against_alone"] and ctrl["against_stored_words"]
              and ctrl["shapes_ok"] and ctrl["read_again_as_before"] and len(names) >= MIN_FRESH)
    zero = {"read": {"whole": 0.0, "whole_min": 0.0}, "short_of_told": 1.0, "kept_right": 0.0, "never_read_right": 0.0,
            "chorus": {"whole": 0.0}}
    res = {k: zero for k in READ}
    if ok:
        world = {"near": near, "others": others, "names": names, "group": {m: group for m in names},
                 "list": {m: np.random.default_rng([SEED, 1, i]).permutation(len(others)) for i, m in enumerate(names)}}
        _W.update(world, state=state, shared=rs.tables()[0], test=rc.in_vocabulary(ss.tellings(sc.events()), 2))
        rv._W.update(world)
        rw._W.update(world)
        pairs = [(x, y) for x in names for y in names if x != y and rv.FAMILY[x] != rv.FAMILY[y]]
        jobs = rv.chorus_jobs(names)
        first = {}
        for p in pairs:
            first.setdefault(p[0], p)
        with Pool(a.procs) as pool:                         # the workers are forked copies of _W
            got = pool.map(rv._search, [(x, y, s, i) for i, (x, y) in enumerate(pairs) for s in range(3)], chunksize=1)
        _W["dict"] = {p: np.concatenate([got[3 * i + s] + rv.NB * s for s in range(3)]) for i, p in enumerate(pairs)}
        with Pool(a.procs) as pool:
            _W["mended"] = dict(zip(pairs, pool.map(mended, pairs, chunksize=1)))
            tj = [(m, k) for k in READ for m in names]
            _W["told"] = dict(zip(tj, pool.map(told_row, tj, chunksize=1)))
        print(f"words and told: {time.time() - t0:.0f} s", flush=True)
        todo = [(p, k) for k in READ for p in pairs]
        with Pool(a.procs) as pool:
            rows = pool.map(pair_row, todo, chunksize=1)
            C = pool.map(control_row, [(p, k) for k in ("same", "none") for p in first.values()], chunksize=1)
        print(f"pairs: {time.time() - t0:.0f} s", flush=True)
        _W["labels"] = {(*p, k): g for (p, k), (g, _, _) in zip(todo, rows)}
        said_ = out.with_name(out.stem + "_said.npz")       # what each receiver took the sender's list, and the messages, to say
        np.savez_compressed(said_, **{f"list|{'|'.join(p)}|{k}": g.astype(np.uint8) for (p, k), (g, _, _) in zip(todo, rows)},
                            **{f"messages|{'|'.join(p)}|{k}": h.astype(np.uint16) for (p, k), (_, h, _) in zip(todo, rows)})
        rows = [r for _, _, r in rows]
        with Pool(a.procs) as pool:
            X = pool.map(chorus_row, [(b, s, k) for k in READ for b, s in jobs], chunksize=1)
        I = np.arange(len(vs.anchors()))
        res = {"n_words": len(others), "dictionary": {
            "found": _r(np.mean([(_W["dict"][p] == I).mean() for p in pairs])),
            "mended": _r(np.mean([(_W["mended"][p][0] == I).mean() for p in pairs])),
            "mended_min": _r(min((_W["mended"][p][0] == I).mean() for p in pairs)),
            "names_right": _r(np.mean([(_W["mended"][p][1] == _W["list"][p[0]]).mean() for p in pairs]))}}
        for k in READ:
            R = [r for r in rows if r["lists"] == k]
            q = {"read": rw.mean_of([r["read"] for r in R]), "told": rw.mean_of([r["told"] for r in R]),
                 **{x: _r(np.mean([r[x] for r in R])) for x in ("found", "kept_right", "common_kept", "labels_right", "never_read_right")},
                 "found_min": min(r["found"] for r in R),
                 "chorus": rw.mean_of([x["read"] for x in X if x["lists"] == k]), "rows": R,
                 "chorus_rows": [x for x in X if x["lists"] == k]}
            q["short_of_told"] = _r(q["told"]["whole"] - q["read"]["whole"])
            res[k] = q
        res["control_rows"] = C
        ctrl.update({f"{n}_whole": max(c["whole"] for c in C if c["lists"] == k)
                     for n, k in (("anchors_dealt_at_random", "same"), ("nothing_in_common", "none"))})
        ok = max(ctrl["anchors_dealt_at_random_whole"], ctrl["nothing_in_common_whole"]) <= 0.02
    ctrl["ok"] = int(ok)
    res["control"] = ctrl
    from styxx.prereg_ci import rescore
    rec = {"prereg": PREREG, "smoke": bool(a.older), "group": group, "said_sha256":
           hashlib.sha256(said_.read_bytes()).hexdigest() if "rows" in res["same"] else None, "seed": SEED, "arrays_sha256": stamp,
           "locked_sha256": {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in LOCKED},
           "versions": {"python": platform.python_version(), "numpy": np.__version__},
           "seconds": round(time.time() - t0, 1), "result": res}
    if (REPO / PREREG).exists():
        s = rescore((REPO / PREREG).read_text(encoding="utf-8"), rec)
        if s["code"] is not None:
            print(f"run_unexplained.py: the plan's table does not score this run: {s['code']} {s['detail']}", file=sys.stderr)
            return 2
        rec.update(verdict=s["verdict"], gates=s["gates"], gates_sha256=s["gates_sha256"])
    out.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: {x: y for x, y in v.items() if "rows" not in x} for k, v in res.items() if isinstance(v, dict)}, indent=1))
    print(f"{rec['seconds']} s  verdict: {rec.get('verdict')}  gates {rec.get('gates')}  -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
