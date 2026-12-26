"""TELEPATHY v1, a receiver that knows when it has understood: whole scenes of three nouns, nothing explained.

    python papers/mind-instrument/telepathy-v1/run_retry.py           the sealed run -> receipt_retry.json
    python papers/mind-instrument/telepathy-v1/run_retry.py --older   the same on the older six, gates nothing

As in `run_unexplained.py`, but with the scenes study's 3,072 shared scenes, "the painter pushed the bottle near the temple
today", in place of the shared sentences, 1,536 a list, and with `telepathy_retry.py`: the receiver makes several attempts
and says whether it has understood. Where it says that it has not, it reads nothing, and that counts as nothing read. The
messages are that study's 192 new scenes. A receiver that hears several senders listens to those it has understood.

Everything is numpy, from committed arrays. Plan: PREREG_telepathy_v1_retry_2026_12_25.md.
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
import run_unexplained as ru        # noqa: E402
import run_vocab as rv              # noqa: E402
import scene_set as sc              # noqa: E402
import sentence_set as ss           # noqa: E402
import telepathy_phrase as tp       # noqa: E402
import telepathy_retry as tr        # noqa: E402
import telepathy_scene as tc        # noqa: E402
import telepathy_unexplained as tu  # noqa: E402
import telepathy_vocab as tv        # noqa: E402
import vocab_set as vs              # noqa: E402

PREREG = "papers/mind-instrument/telepathy-v1/PREREG_telepathy_v1_retry_2026_12_25.md"
SEED = 20270419
EACH = 1536
LISTS = {"same": 1536, "half": 768, "quarter": 384, "none": 0}      # how many of each side's 1,536 scenes are common
READ = ("same", "half", "quarter")
FOUND = 0.5                                             # the match is right if it finds at least this share of the common ones
MIN_FRESH = 5
LOCKED = ("run_retry.py", "telepathy_retry.py", *ru.LOCKED)
N_VERBS = len(ss.VERBS)
_W = {}
_r = rv._r


def lists(kind, a, b):
    """Which shared scenes the sender has read, in its order, and which the receiver has, in its own."""
    k, both, names = list(LISTS).index(kind), LISTS[kind], _W["names"]
    p = np.random.default_rng([SEED, 2, k, names.index(a)]).permutation(len(_W["shared"]))
    r = np.random.default_rng([SEED, 3, k, names.index(a), names.index(b)])
    return p[:EACH], r.permutation(np.concatenate([p[:both], p[EACH:2 * EACH - both]]))


def places(a, rows):
    S = _W["state"][a]["scenes"][rows]
    D = tp.distances(S, S)
    A, z = tp.embed(D, tp.distances(_W["state"][a]["test"], S), rs.RANK)
    return D, A, z


def understand(a, b, kind):
    """Receiver b's labels for sender a's list, or None if it says that it has not understood; and how that compares."""
    w, d = _W, tp.distances
    pi = w["mended"][(a, b)][0]
    ia, ib = lists(kind, a, b)
    D, A, _ = places(a, ia)
    Sa, Sb, Aa, Ab = w["state"][a]["scenes"][ia], w["state"][b]["scenes"][ib], w["state"][a]["anchors"], w["state"][b]["anchors"][pi]
    Db = d(Sb, Sb)
    B = tp.embed(Db, Db[:1], tu.TURN)[0]
    G = tv.products(w["near"][a][vs.anchors()][:rw.N_NOUNS, :rw.N_NOUNS])
    tell = w["shared"][ib].copy()
    tell[:, :tc.SLOTS] = np.minimum(np.argsort(pi)[tell[:, :tc.SLOTS]], rw.N_NOUNS - 1)
    seed = SEED + 100 * w["names"].index(a) + w["names"].index(b)
    best, agreed, got_it, tried = tr.attempts((D, d(Aa, Aa), d(Sa, Aa)), (Db, d(Ab, Ab), d(Sb, Ab)), A, B, G, tell, N_VERBS, seed)
    true, common = w["shared"][ia][:, :4], np.isin(ia, ib)

    def found(x):
        return _r((ib[x["to"]] == ia)[common].mean()) if common.any() else 0.0
    row = {"a": a, "b": b, "lists": kind, "attempts": len(tried), "agreed": _r(agreed), "understood": int(got_it),
           "found": found(best), "found_first": found(tried[0]), "found_most": max(found(x) for x in tried),
           "sense": [_r(x["sense"]) for x in tried]}
    row["right_about_itself"] = int(got_it == (row["found"] >= FOUND))
    if not got_it:
        return None, {**row, "labels_right": 0.0, "never_read_right": 0.0}
    got, keep = tr.teach(A, B, G, tell, best["to"], best["sure"], best["seeds"], N_VERBS, seed)
    ok = (got[:, :4] == true).all(1)
    return got, {**row, "labels_right": _r(ok.mean()), "kept": int(keep.sum()), "kept_common": _r(common[keep].mean()),
                 "never_read_right": _r(ok[~common].mean()) if (~common).any() else 0.0}


def reader(a, rows, labels):
    N, w = _W["near"][a], _W
    G = tv.products(N[vs.anchors()][:rw.N_NOUNS, :rw.N_NOUNS])
    W = tv.products(N[w["others"]][w["list"][a]][:, :rw.N_NOUNS])
    _, A, z = places(a, rows)
    return tc.learn(A, G, W, labels, N_VERBS), z


def told_row(arg):
    a, kind = arg
    rows = lists(kind, a, a)[0]
    m, z = reader(a, rows, _W["shared"][rows])
    return tc.read([m], [z])


def pair_row(arg):
    (a, b), kind = arg
    w, t = _W, _W["test"]
    lab = w["mended"][(a, b)][1]
    got, row = understand(a, b, kind)
    if kind not in READ:
        return got, None, row
    row["told"] = rc.marks(rc.said(w["told"][(a, kind)], lab), t)
    if got is None:
        return None, None, {**row, "read": {k: 0.0 for k in row["told"]}}
    m, z = reader(a, lists(kind, a, b)[0], got)
    heard = rc.said(tc.read([m], [z]), lab)
    return got, heard, {**row, "read": rc.marks(heard, t)}


def dealt_row(p):
    """The same list with the receiver's anchors dealt at random: it must say that it has not understood."""
    keep = _W["mended"][p]
    _W["mended"][p] = (np.random.default_rng([SEED, 6, _W["names"].index(p[0])]).permutation(len(keep[0])), *keep[1:])
    got, row = understand(*p, "same")
    _W["mended"][p] = keep
    return row


def chorus_row(arg):
    b, senders, kind = arg
    w = _W
    heard = [a for a in senders if w["labels"][(a, b, kind)] is not None]
    row = {"b": b, "lists": kind, "senders": senders, "understood": heard}
    if not heard:
        return {**row, "read": {"whole": 0.0}}
    R = [reader(a, lists(kind, a, b)[0], w["labels"][(a, b, kind)]) for a in heard]
    got = tc.read([m for m, _ in R], [z for _, z in R], orders=[w["mended"][(a, b)][2] for a in heard])
    return {**row, "read": rc.marks(got, w["test"])}


def load(group):
    names, near, others, state, ctrl, stamp = ru.load(group)
    with np.load(rc.FILES[0]) as s, np.load(rc.FILES[1]) as t:
        for m in names:
            for k, z, p in (("scenes", s, ""), ("test", t, "scene|")):
                state[m][k] = np.asarray(op.unpack(z[f"{p}{m}|q"], z[f"{p}{m}|lo"], z[f"{p}{m}|step"]), dtype=np.float64)
    return names, near, others, state, ctrl, stamp


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--older", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    t0 = time.time()
    out = Path(a.out) if a.out else HERE / ("practice_retry.json" if a.older else "receipt_retry.json")
    if out.exists():
        print(f"run_retry.py: {out} exists; a receipt is not rewritten. Pass --out.", file=sys.stderr)
        return 2
    group = "set_aside" if a.older else "fresh"
    names, near, others, state, ctrl, stamp = load(group)
    ctrl.update(models_read=names, n_models=len(names))
    if not (ctrl["set_is_the_plans"] and ctrl["together_against_alone"] and ctrl["against_stored_words"]
            and ctrl["shapes_ok"] and ctrl["read_again_as_before"] and len(names) >= MIN_FRESH):
        print("run_retry.py: the inputs fail the control", file=sys.stderr)
        return 2
    world = {"near": near, "others": others, "names": names, "group": {m: group for m in names},
             "list": {m: np.random.default_rng([SEED, 1, i]).permutation(len(others)) for i, m in enumerate(names)}}
    shared, test = sc.scenes()
    _W.update(world, state=state, shared=shared, test=rc.in_vocabulary(test, tc.SLOTS))
    for module in (rv, rw, ru):
        module._W.update(world)
    pairs = [(x, y) for x in names for y in names if x != y and rv.FAMILY[x] != rv.FAMILY[y]]
    first = {}
    for p in pairs:
        first.setdefault(p[0], p)
    with Pool(a.procs) as pool:                             # the workers are forked copies of _W
        got = pool.map(rv._search, [(x, y, s, i) for i, (x, y) in enumerate(pairs) for s in range(3)], chunksize=1)
    ru._W["dict"] = {p: np.concatenate([got[3 * i + s] + rv.NB * s for s in range(3)]) for i, p in enumerate(pairs)}
    with Pool(a.procs) as pool:
        _W["mended"] = dict(zip(pairs, pool.map(ru.mended, pairs, chunksize=1)))
        tj = [(m, k) for k in READ for m in names]
        _W["told"] = dict(zip(tj, pool.map(told_row, tj, chunksize=1)))
    print(f"words and told: {time.time() - t0:.0f} s", flush=True)
    todo = [(p, k) for k in LISTS for p in pairs]
    rows = []
    with Pool(a.procs) as pool:
        for x in pool.imap(pair_row, todo, chunksize=1):
            rows.append(x)
            r = x[2]
            print(len(rows), r["a"], r["b"], r["lists"], "attempts", r["attempts"], "agreed", r["agreed"], "found", r["found"],
                  "labels", r["labels_right"], "read", r.get("read", {}).get("whole"), flush=True)
        dealt = pool.map(dealt_row, list(first.values()), chunksize=1)
    _W["labels"] = {(*p, k): g for (p, k), (g, _, _) in zip(todo, rows)}
    said = out.with_name(out.stem + "_said.npz")            # what each receiver took the sender's list, and the messages, to say
    np.savez_compressed(said, **{f"list|{'|'.join(p)}|{k}": g.astype(np.uint8) for (p, k), (g, _, _) in zip(todo, rows) if g is not None},
                        **{f"messages|{'|'.join(p)}|{k}": h.astype(np.uint16) for (p, k), (_, h, _) in zip(todo, rows) if h is not None})
    rows = [r for _, _, r in rows]
    with Pool(a.procs) as pool:
        X = pool.map(chorus_row, [(b, s, k) for k in READ for b, s in rv.chorus_jobs(names)], chunksize=1)
    I = np.arange(len(vs.anchors()))
    res = {"n_words": len(others), "rows": rows, "chorus_rows": X, "dealt_rows": dealt,
           "dictionary": {"found": _r(np.mean([(ru._W["dict"][p] == I).mean() for p in pairs])),
                          "mended": _r(np.mean([(_W["mended"][p][0] == I).mean() for p in pairs]))},
           "right_about_itself": _r(np.mean([r["right_about_itself"] for r in rows])),
           "claimed_and_wrong": int(sum(r["understood"] and r["found"] < FOUND for r in rows)),
           "understood_and_silent": int(sum(not r["understood"] and r["found"] >= FOUND for r in rows)),
           "agreed_least_when_right": min((r["agreed"] for r in rows if r["found"] >= FOUND), default=0.0),
           "agreed_most_when_wrong": max((r["agreed"] for r in rows if r["found"] < FOUND), default=0.0)}
    for k in LISTS:
        R = [r for r in rows if r["lists"] == k]
        U = [r for r in R if r["understood"]]
        q = {"n_pairs": len(R), "understood": _r(len(U) / len(R)), "attempts": _r(np.mean([r["attempts"] for r in R]))}
        if k in READ:
            C = [x["read"]["whole"] for x in X if x["lists"] == k]
            q.update(read=rc.mean_of([r["read"] for r in R]), told=rc.mean_of([r["told"] for r in R]),
                     found_first=_r(np.mean([r["found_first"] for r in R])), found=_r(np.mean([r["found"] for r in R])),
                     never_read_right=_r(np.mean([r["never_read_right"] for r in U])) if U else 0.0,
                     labels_right=_r(np.mean([r["labels_right"] for r in U])) if U else 0.0,
                     chorus={"whole": _r(np.mean(C), 6), "whole_min": _r(min(C))})
        res[k] = q
    ctrl["dealt_understood"] = int(sum(r["understood"] for r in dealt))
    ctrl["ok"] = int(ctrl["dealt_understood"] == 0)
    res["control"] = ctrl
    from styxx.prereg_ci import rescore
    rec = {"prereg": PREREG, "smoke": bool(a.older), "group": group, "seed": SEED, "arrays_sha256": stamp,
           "said_sha256": hashlib.sha256(said.read_bytes()).hexdigest(),
           "locked_sha256": {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in LOCKED},
           "versions": {"python": platform.python_version(), "numpy": np.__version__},
           "seconds": round(time.time() - t0, 1), "result": res}
    if a.older:
        rec = {"note": "the older six models only, run before the seal; not a receipt", **{k: v for k, v in rec.items() if k != "prereg"}}
    else:
        s = rescore((REPO / PREREG).read_text(encoding="utf-8"), rec)
        if s["code"] is not None:
            print(f"run_retry.py: the plan's table does not score this run: {s['code']} {s['detail']}", file=sys.stderr)
            return 2
        rec.update(verdict=s["verdict"], gates=s["gates"], gates_sha256=s["gates_sha256"])
    out.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if "rows" not in k}, indent=1))
    print(f"{rec['seconds']} s  verdict: {rec.get('verdict')}  gates {rec.get('gates')}  -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
