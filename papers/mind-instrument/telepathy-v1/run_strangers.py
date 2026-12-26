"""TELEPATHY v1, two strangers: no sentence in common, and nothing explained.

    python papers/mind-instrument/telepathy-v1/run_strangers.py           the sealed run -> receipt_strangers.json
    python papers/mind-instrument/telepathy-v1/run_strangers.py --older   the same on the older six, gates nothing

The 1,536 shared sentences tell 768 events, each in both voices. The events are dealt into two halves. The sender has read
one half, the receiver the other, so about 768 sentences a side and not one event in common. The words and the dictionary of anchors are found and mended
as in `run_unexplained.py`, and `telepathy_strangers.py` has to work out what the sender's list says.

It works each list out four times, each time with one half of the anchors: the anchors are parted twice, by chance. If two
halves that share no anchor name the same nouns often enough, the receiver says that it has understood (`AGREE`), and goes on
with the mean of the four. If not, it reads nothing, and that counts as nothing read. The messages are the words-first study's 384 new sentences. Everything is numpy, from committed arrays.
Plan: PREREG_telepathy_v1_strangers_2026_12_26.md.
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

import run_retry as rt               # noqa: E402
import run_scenes as rc              # noqa: E402
import run_sentence as rs            # noqa: E402
import run_swap as rw                # noqa: E402
import run_unexplained as ru         # noqa: E402
import run_vocab as rv               # noqa: E402
import scene_set as sc               # noqa: E402
import sentence_set as ss            # noqa: E402
import telepathy_phrase as tp        # noqa: E402
import telepathy_strangers as st     # noqa: E402
import telepathy_swap as sw          # noqa: E402
import telepathy_unexplained as tu   # noqa: E402
import telepathy_vocab as tv         # noqa: E402
import vocab_set as vs               # noqa: E402

PREREG = "papers/mind-instrument/telepathy-v1/PREREG_telepathy_v1_strangers_2026_12_26.md"
SEED = 20270527
READINGS = 4                                            # of each list: both halves of the anchors, parted twice
AGREE = 0.2                                             # the share of nouns that two halves of the anchors must name alike
RIGHT = 0.3                                             # a list is understood if at least this share of its nouns is right
PLACES = 700
MIN_FRESH = 5
LOCKED = ("run_strangers.py", "telepathy_strangers.py", *rt.LOCKED)
N_VERBS = len(ss.VERBS)
_W = {}
_r = rv._r


def lists(a, b):
    """The rows of the shared sentences that the sender has read, and those that the receiver has, each in its own order."""
    names, T = _W["names"], _W["shared"]
    ev = np.unique(T[:, :3], axis=0, return_inverse=True)[1].ravel()
    p = np.random.default_rng([SEED, 2, names.index(a)]).permutation(ev.max() + 1)
    mine = np.isin(ev, p[:len(p) // 2])
    return (np.random.default_rng([SEED, 3, names.index(a)]).permutation(np.flatnonzero(mine)),
            np.random.default_rng([SEED, 4, names.index(a), names.index(b)]).permutation(np.flatnonzero(~mine)))


def side(m, rows, anchors):
    """A list as the method gets it: places by the distances inside it, places among the anchors, distances to them."""
    S, X = _W["state"][m]["shared"][rows], _W["state"][m]["anchors"][anchors]
    D, far = tp.distances(S, S), tp.distances(S, X)
    return tp.embed(D, D[:1], PLACES)[0], tu.towards(D, tp.distances(X, X), far), far


def dictionary(a, b, dealt=False):
    """Which of b's anchors b takes each of a's for: as mended, or dealt at random for the control."""
    if dealt:
        return np.random.default_rng([SEED, 6, _W["names"].index(a)]).permutation(len(vs.anchors()))
    return _W["mended"][(a, b)][0]


def work_out(arg):
    """Receiver b's odds for sender a's list, from one half of the anchors: `part` 0 and 1 are the halves of one parting, 2
    and 3 of another."""
    a, b, part, dealt = arg
    w = _W
    n, i, j = len(vs.anchors()), w["names"].index(a), w["names"].index(b)
    pi = dictionary(a, b, dealt)
    ia, ib = lists(a, b)
    use = np.sort(np.random.default_rng([SEED, 5, i, j, part // 2]).permutation(n)[part % 2::2])
    G = tv.products(w["near"][a][vs.anchors()][:rw.N_NOUNS, :rw.N_NOUNS])
    tell = w["shared"][ib].copy()
    tell[:, :2] = np.minimum(np.argsort(pi)[tell[:, :2]], rw.N_NOUNS - 1)
    Q, about = st.understand(side(a, ia, use), side(b, ib, pi[use]), G, tell, N_VERBS, [SEED, 7, i, j, part])
    return {c: x.astype(np.float32) for c, x in Q.items()}, about


def named(Q, pi):
    """What the receiver takes the list to say, in its own words: the sender's words by the receiver's dictionary."""
    lab = st.labels(Q)
    lab[:, :2] = pi[lab[:, :2]]
    return lab


def score(lab, true):
    ok = lab == true
    return {"nouns": _r(ok[:, :2].mean()), "who": _r(ok[:, 0].mean()), "whom": _r(ok[:, 1].mean()), "verb": _r(ok[:, 2].mean()),
            "voice": _r(ok[:, 3].mean()), "whole": _r(ok.all(1).mean())}


def about_itself(p, got, dealt=False):
    """The readings of one list: how right their mean and each of them is, how far the halves agree, and whether that is enough."""
    true, pi = _W["shared"][lists(*p)[0]], dictionary(*p, dealt)
    lab = [st.labels(Q)[:, :2] for Q, _ in got]
    agreed = float(np.mean([(lab[k] == lab[k + 1]).mean() for k in range(0, READINGS, 2)]))
    row = {"a": p[0], "b": p[1], "labels": score(named(st.together([Q for Q, _ in got]), pi), true),
           "readings": [score(named(Q, pi), true) for Q, _ in got], "agreed": _r(agreed), "understood": int(agreed >= AGREE),
           "voice_clues": [{k: _r(v) for k, v in about.items()} for _, about in got]}
    row["right_about_itself"] = int(bool(row["understood"]) == (row["labels"]["nouns"] >= RIGHT))
    return row


def reader(a, b, Q):
    N, w = _W["near"][a], _W
    G = tv.products(N[vs.anchors()][:rw.N_NOUNS, :rw.N_NOUNS])
    W = tv.products(N[w["others"]][w["list"][a]][:, :rw.N_NOUNS])
    S = w["state"][a]["shared"][lists(a, b)[0]]
    A, z = tp.embed(tp.distances(S, S), tp.distances(w["state"][a]["new"], S), rs.RANK)
    return st.learn(A, G, W, Q, N_VERBS), z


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
    out = Path(a.out) if a.out else HERE / ("practice_strangers.json" if a.older else "receipt_strangers.json")
    if out.exists():
        print(f"run_strangers.py: {out} exists; a receipt is not rewritten. Pass --out.", file=sys.stderr)
        return 2
    group = "set_aside" if a.older else "fresh"
    names, near, others, state, ctrl, stamp = ru.load(group)
    ctrl.update(models_read=names, n_models=len(names))
    if not (ctrl["set_is_the_plans"] and ctrl["together_against_alone"] and ctrl["against_stored_words"]
            and ctrl["shapes_ok"] and ctrl["read_again_as_before"] and len(names) >= MIN_FRESH):
        print("run_strangers.py: the inputs fail the control", file=sys.stderr)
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
    print(f"words: {time.time() - t0:.0f} s", flush=True)
    jobs = [(*p, part, False) for p in pairs for part in range(READINGS)] + [
        (*p, part, True) for p in first.values() for part in range(READINGS)]
    done = []
    with Pool(a.procs) as pool:
        for x in pool.imap(work_out, jobs, chunksize=1):
            done.append(x)
            if len(done) % READINGS == 0:
                j = jobs[len(done) - 1]
                r = about_itself(j[:2], done[-READINGS:], j[3])
                print(len(done) // READINGS, "of", len(jobs) // READINGS, *j[:2], "dealt" if j[3] else "", "agreed", r["agreed"], "labels",
                      r["labels"]["whole"], "nouns", r["labels"]["nouns"], f"{time.time() - t0:.0f} s", flush=True)
    lists_ = [done[i:i + READINGS] for i in range(0, len(done), READINGS)]
    _W["about"] = {p: about_itself(p, g) for p, g in zip(pairs, lists_)}
    _W["odds"] = {p: st.together([Q for Q, _ in g]) for p, g in zip(pairs, lists_)}
    dealt = [about_itself(p, g, True) for p, g in zip(first.values(), lists_[len(pairs):])]
    with Pool(a.procs) as pool:
        _W["told"] = dict(zip(names, pool.map(told, names, chunksize=1)))
    with Pool(a.procs) as pool:
        rows = pool.map(pair_row, pairs, chunksize=1)
        X = pool.map(chorus_row, rv.chorus_jobs(names), chunksize=1)
    said = out.with_name(out.stem + "_said.npz")            # what each receiver took the sender's list, and the messages, to say
    np.savez_compressed(said, **{f"odds|{'|'.join(p)}": np.rint(255 * np.sqrt(np.concatenate([_W["odds"][p][c] for c in st.PARTS], 1)))
                                 .astype(np.uint8) for p in pairs},
                        **{f"list|{'|'.join(p)}": named(_W["odds"][p], dictionary(*p)).astype(np.uint16) for p in pairs},
                        **{f"messages|{'|'.join(p)}": h.astype(np.uint16) for p, (h, _) in zip(pairs, rows)})
    rows = [r for _, r in rows]
    I = np.arange(len(vs.anchors()))
    U, whole = [r for r in rows if r["understood"]], [x["read"]["whole"] for x in X]
    ctrl.update(events_in_common=int(max(len(set(map(tuple, _W["shared"][lists(*p)[0], :3])) & set(map(tuple, _W["shared"][lists(*p)[1], :3])))
                                         for p in pairs)),
                dealt_understood=int(sum(r["understood"] for r in dealt)), dealt_whole=max(r["labels"]["whole"] for r in dealt))
    ctrl["ok"] = int(ctrl["dealt_understood"] == 0 and ctrl["events_in_common"] == 0)
    res = {"n_words": len(others), "n_pairs": len(rows), "rows": rows, "chorus_rows": X, "dealt_rows": dealt,
           "dictionary": {"found": _r(np.mean([(ru._W["dict"][p] == I).mean() for p in pairs])),
                          "mended": _r(np.mean([(_W["mended"][p][0] == I).mean() for p in pairs]))},
           "understood": _r(len(U) / len(rows)),
           "right_about_itself": _r(np.mean([r["right_about_itself"] for r in rows + dealt])),
           "claimed_and_wrong": int(sum(r["understood"] and r["labels"]["nouns"] < RIGHT for r in rows + dealt)),
           "voice_settled": _r(np.mean([r["labels"]["voice"] > 0.5 for r in rows])),
           "labels": {k: _r(np.mean([r["labels"][k] for r in rows])) for k in rows[0]["labels"]},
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
            print(f"run_strangers.py: the plan's table does not score this run: {s['code']} {s['detail']}", file=sys.stderr)
            return 2
        rec.update(verdict=s["verdict"], gates=s["gates"], gates_sha256=s["gates_sha256"])
    out.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if "rows" not in k}, indent=1))
    print(f"{rec['seconds']} s  verdict: {rec.get('verdict')}  gates {rec.get('gates')}  -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
