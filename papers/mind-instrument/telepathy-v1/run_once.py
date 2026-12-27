"""TELEPATHY v1, told once: no sentence and no event in common, nothing explained, and every event told only once.

    python papers/mind-instrument/telepathy-v1/run_once.py           the sealed run -> receipt_once.json
    python papers/mind-instrument/telepathy-v1/run_once.py --older   the same on the older six, gates nothing

The shared sentences tell 767 different events, each in both voices. Here the events are dealt, 576 to the sender and the
other 191 to the receiver, and each is told once, half of them in the active and half in the passive. The words and the
dictionary of anchors are found and mended as in `run_unexplained.py`, and `telepathy_once.py` has to work out what the
sender's list says.

It reads each list eight times, each time with one half of the anchors: the anchors are parted four times, by chance. If two
halves that share no anchor name the same last nouns often enough, the receiver says that it has understood (`AGREE`). It
goes on from the mean of the eight, stage by stage. If it has not understood it reads nothing, and that counts as nothing
read. The messages are the words-first study's 384 new sentences. Everything is numpy, from committed arrays.
Plan: PREREG_telepathy_v1_once_2026_12_26.md.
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

import run_scenes as rc              # noqa: E402
import run_sentence as rs            # noqa: E402
import run_strangers as rg           # noqa: E402
import run_swap as rw                # noqa: E402
import run_unexplained as ru         # noqa: E402
import run_vocab as rv               # noqa: E402
import scene_set as sc               # noqa: E402
import sentence_set as ss            # noqa: E402
import telepathy_once as to          # noqa: E402
import telepathy_phrase as tp        # noqa: E402
import telepathy_strangers as st     # noqa: E402
import telepathy_swap as sw          # noqa: E402
import telepathy_vocab as tv         # noqa: E402
import vocab_set as vs               # noqa: E402

PREREG = "papers/mind-instrument/telepathy-v1/PREREG_telepathy_v1_once_2026_12_26.md"
SEED = 20270603
TOLD = 576                                              # events on the sender's list; the receiver has the others
READINGS = 8                                            # of each list: both halves of the anchors, parted four times
AGREE = 0.2                                             # the share of last nouns that two halves of the anchors must name alike
RIGHT = 0.3                                             # a list is understood if at least this share of its nouns is right
MIN_FRESH = 5
LOCKED = ("run_once.py", "telepathy_once.py", *rg.LOCKED)
N_VERBS = len(ss.VERBS)
_W = {}
_r = rv._r


def lists(a, b):
    """The rows of the shared sentences that the sender has read, and those that the receiver has: other events, each once."""
    names, T = _W["names"], _W["shared"]
    ev = np.unique(T[:, :3], axis=0, return_inverse=True)[1].ravel()
    at = {}
    for r, (e, v) in enumerate(zip(ev, T[:, 3])):
        at.setdefault((int(e), int(v)), r)
    p = np.random.default_rng([SEED, 2, names.index(a)]).permutation(ev.max() + 1)

    def once(events, seed):
        r = np.random.default_rng(seed)
        return r.permutation([at[(int(e), i % 2)] for i, e in enumerate(r.permutation(events))])
    return once(p[:TOLD], [SEED, 3, names.index(a)]), once(p[TOLD:], [SEED, 4, names.index(a), names.index(b)])


def set_up(a, b, use, dealt):
    """What `understand` is given: both lists, the anchors `use`, the sender's products, what the receiver's own list says."""
    w = _W
    pi = rg.dictionary(a, b, dealt)
    ia, ib = lists(a, b)
    G = tv.products(w["near"][a][vs.anchors()][:rw.N_NOUNS, :rw.N_NOUNS])
    tell = w["shared"][ib].copy()
    tell[:, :2] = np.minimum(np.argsort(pi)[tell[:, :2]], rw.N_NOUNS - 1)
    return rg.side(a, ia, use), rg.side(b, ib, pi[use]), G, tell


def work_out(arg):
    """Receiver b's odds for sender a's list from one half of the anchors: parts 0 and 1 are the halves of one parting, 2 and
    3 of the next, and so on. `start`: the odds to go on from, for one stage; if there are none, it begins."""
    a, b, part, dealt, start, stage = arg
    n, i, j = len(vs.anchors()), _W["names"].index(a), _W["names"].index(b)
    use = np.sort(np.random.default_rng([SEED, 5, i, j, part // 2]).permutation(n)[part % 2::2])
    given = (*set_up(a, b, use, dealt), N_VERBS, [SEED, 7, i, j, part, 0 if start is None else stage + 1])
    Q, about = to.begin(*given) if start is None else (to.go_on(*given, start, stage), {})
    return {c: x.astype(np.float32) for c, x in Q.items()}, about


def settle(arg):
    """What the readings of a's list found at first, put together with all the anchors."""
    a, b, dealt, got = arg
    seed = [SEED, 9, _W["names"].index(a), _W["names"].index(b)]
    return to.settle(*set_up(a, b, np.arange(len(vs.anchors())), dealt), N_VERBS, seed, got)


def as_before(p):
    """What `telepathy_strangers.py`, which leans on the other telling, makes of the same list, with all the anchors."""
    i, j = (_W["names"].index(x) for x in p)
    Q, _ = st.understand(*set_up(*p, np.arange(len(vs.anchors())), False), N_VERBS, [SEED, 8, i, j])
    return rg.score(rg.named(Q, rg.dictionary(*p)), _W["shared"][lists(*p)[0]])


def about_itself(p, got, end, dealt=False):
    """The readings of one list: how right they are, how far the halves agree, and whether that is enough. `end`: the mean
    after the last stage, which is what counts."""
    true, pi = _W["shared"][lists(*p)[0]], rg.dictionary(*p, dealt)
    lab = [Q["last"].argmax(1) for Q, _ in got]
    agreed = float(np.mean([(lab[k] == lab[k + 1]).mean() for k in range(0, READINGS, 2)]))
    row = {"a": p[0], "b": p[1], "labels": rg.score(rg.named(end, pi), true),
           "last_at_first": [_r((pi[x] == np.where(true[:, 3] == 0, true[:, 1], true[:, 0])).mean()) for x in lab],
           "agreed": _r(agreed), "understood": int(agreed >= AGREE),
           "voice_clues": [_r(about["sum"]) for _, about in got]}
    row["right_about_itself"] = int(bool(row["understood"]) == (row["labels"]["nouns"] >= RIGHT))
    return row


def reader(a, b, Q):
    N, w = _W["near"][a], _W
    G = tv.products(N[vs.anchors()][:rw.N_NOUNS, :rw.N_NOUNS])
    W = tv.products(N[w["others"]][w["list"][a]][:, :rw.N_NOUNS])
    S = w["state"][a]["shared"][lists(a, b)[0]]
    A, z = tp.embed(tp.distances(S, S), tp.distances(w["state"][a]["new"], S), rs.RANK)
    return to.learn(A, G, W, Q, N_VERBS), z


def told(a):
    """The same reading from the same list with every label given."""
    b = next(y for x, y in _W["mended"] if x == a)
    m, z = reader(a, b, st.known(_W["shared"][lists(a, b)[0]], rw.N_NOUNS, N_VERBS))
    return sw.read([m], [z])


def pair_row(p):
    w, t, lab = _W, _W["test"], _W["mended"][p][1]
    row = dict(w["about"][p])
    row["told"] = rw.marks(rw.said(w["told"][p[0]], lab), t)
    m, z = reader(*p, w["odds"][p])
    heard = rw.said(sw.read([m], [z]), lab)
    row["read_anyway"] = rw.marks(heard, t)
    row["read"] = row["read_anyway"] if row["understood"] else {k: 0.0 for k in row["told"]}
    return heard, row


def chorus_row(arg):
    b, senders = arg
    w = _W
    heard = [a for a in senders if w["about"][(a, b)]["understood"]]
    row = {"b": b, "senders": senders, "understood": heard}
    if not heard:
        return {**row, "read": {"whole": 0.0}}
    R = [reader(a, b, w["odds"][(a, b)]) for a in heard]
    got = sw.read([m for m, _ in R], [z for _, z in R], [w["mended"][(a, b)][2] for a in heard])
    return {**row, "read": rw.marks(got, w["test"])}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--older", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    t0 = time.time()
    out = Path(a.out) if a.out else HERE / ("practice_once.json" if a.older else "receipt_once.json")
    if out.exists():
        print(f"run_once.py: {out} exists; a receipt is not rewritten. Pass --out.", file=sys.stderr)
        return 2
    if not a.older and not (REPO / PREREG).exists():
        print("run_once.py: there is no plan yet", file=sys.stderr)
        return 2
    group = "set_aside" if a.older else "fresh"
    names, near, others, state, ctrl, stamp = ru.load(group)
    ctrl.update(models_read=names, n_models=len(names))
    if not (ctrl["set_is_the_plans"] and ctrl["together_against_alone"] and ctrl["against_stored_words"]
            and ctrl["shapes_ok"] and ctrl["read_again_as_before"] and len(names) >= MIN_FRESH):
        print("run_once.py: the inputs fail the control", file=sys.stderr)
        return 2
    world = {"near": near, "others": others, "names": names, "group": {m: group for m in names},
             "list": {m: np.random.default_rng([SEED, 1, i]).permutation(len(others)) for i, m in enumerate(names)}}
    _W.update(world, state=state, shared=rs.tables()[0], test=rc.in_vocabulary(ss.tellings(sc.events()), 2))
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
    rg._W.update(_W)
    print(f"words: {time.time() - t0:.0f} s", flush=True)
    ends, abouts = [], []
    with Pool(a.procs) as pool:
        for i, (p, d) in enumerate([(p, False) for p in pairs] + [(p, True) for p in first.values()]):
            got = pool.map(work_out, [(*p, k, d, None, 0) for k in range(READINGS)], chunksize=1)
            end = pool.apply(settle, ((*p, d, got),))
            for stage in range(len(to.STAGES)):
                jobs = [(*p, k, d, end, stage) for k in range(READINGS)]
                end = st.together([Q for Q, _ in pool.map(work_out, jobs, chunksize=1)])
            r = about_itself(p, got, end, d)
            ends.append(end)
            abouts.append(r)
            print(i + 1, "of", len(pairs) + len(first), *p, "dealt" if d else "", "agreed", r["agreed"], "labels",
                  r["labels"]["whole"], "nouns", r["labels"]["nouns"], f"{time.time() - t0:.0f} s", flush=True)
        before = pool.map(as_before, pairs, chunksize=1)
    print(f"the method before: {time.time() - t0:.0f} s", flush=True)
    _W["about"], _W["odds"] = dict(zip(pairs, abouts)), dict(zip(pairs, ends))
    dealt = abouts[len(pairs):]
    with Pool(a.procs) as pool:
        _W["told"] = dict(zip(names, pool.map(told, names, chunksize=1)))
    with Pool(a.procs) as pool:
        rows = pool.map(pair_row, pairs, chunksize=1)
        X = pool.map(chorus_row, rv.chorus_jobs(names), chunksize=1)
    said = out.with_name(out.stem + "_said.npz")            # what each receiver took the sender's list, and the messages, to say
    np.savez_compressed(said, **{f"odds|{'|'.join(p)}": np.rint(255 * np.sqrt(np.concatenate([_W["odds"][p][c] for c in st.PARTS], 1)))
                                 .astype(np.uint8) for p in pairs},
                        **{f"list|{'|'.join(p)}": rg.named(_W["odds"][p], rg.dictionary(*p)).astype(np.uint16) for p in pairs},
                        **{f"messages|{'|'.join(p)}": h.astype(np.uint16) for p, (h, _) in zip(pairs, rows)})
    rows = [{**r, "as_before": x} for (_, r), x in zip(rows, before)]
    I = np.arange(len(vs.anchors()))
    U, whole = [r for r in rows if r["understood"]], [x["read"]["whole"] for x in X]

    def told_of(rows_):
        return [tuple(int(x) for x in e) for e in _W["shared"][rows_, :3]]
    both = [(told_of(x), told_of(y)) for x, y in (lists(*p) for p in pairs)]
    ctrl.update(events_in_common=max(len(set(x) & set(y)) for x, y in both),
                events_told_twice=max(len(z) - len(set(z)) for x_y in both for z in x_y),
                dealt_understood=int(sum(r["understood"] for r in dealt)), dealt_whole=max(r["labels"]["whole"] for r in dealt))
    ctrl["ok"] = int(ctrl["dealt_understood"] == 0 and ctrl["events_in_common"] == 0 and ctrl["events_told_twice"] == 0)
    res = {"n_words": len(others), "n_pairs": len(rows), "rows": rows, "chorus_rows": X, "dealt_rows": dealt,
           "dictionary": {"found": _r(np.mean([(ru._W["dict"][p] == I).mean() for p in pairs])),
                          "mended": _r(np.mean([(_W["mended"][p][0] == I).mean() for p in pairs]))},
           "understood": _r(len(U) / len(rows)),
           "right_about_itself": _r(np.mean([r["right_about_itself"] for r in rows + dealt])),
           "claimed_and_wrong": int(sum(r["understood"] and r["labels"]["nouns"] < RIGHT for r in rows + dealt)),
           "voice_settled": _r(np.mean([r["labels"]["voice"] > 0.5 for r in rows])),
           **{k: {x: _r(np.mean([r[k][x] for r in rows])) for x in rows[0][k]} for k in ("labels", "as_before")},
           "labels_whole_min": min(r["labels"]["whole"] for r in rows),
           "read": rw.mean_of([r["read"] for r in rows]),
           "read_anyway": rw.mean_of([r["read_anyway"] for r in rows]), "told": rw.mean_of([r["told"] for r in rows]),
           "chorus": {"whole": _r(np.mean(whole), 6), "whole_min": _r(min(whole))}, "control": ctrl}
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
            print(f"run_once.py: the plan's table does not score this run: {s['code']} {s['detail']}", file=sys.stderr)
            return 2
        rec.update(verdict=s["verdict"], gates=s["gates"], gates_sha256=s["gates_sha256"])
    out.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if "rows" not in k}, indent=1))
    print(f"{rec['seconds']} s  verdict: {rec.get('verdict')}  gates {rec.get('gates')}  -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
