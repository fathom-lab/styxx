"""TELEPATHY v1, what: "the what?" The receiver asks for the one word it did not get.

    python papers/mind-instrument/telepathy-v1/run_what.py        the sealed run -> receipt_what.json, after run_sure.py
    python papers/mind-instrument/telepathy-v1/run_what.py --older --lists DIR/practice_sure.json     gates nothing

It goes on from `run_sure.py`: the same lists, and one talk for every list that is claimed there. Two strangers talk by themselves.
Every one of the 192 new events is said once, in a voice drawn at random. Where the receiver doubts a noun it asks for that
noun and gets the one word (`telepathy_what.ask`). A word is where the sender has it among its words, as the vocabulary study read
it, and the receiver makes of it what its dictionary says, right or wrong.

Two things to hold it against: as many words said at random, unasked, and the same words after the wrong sentence. Everything
is numpy, from committed arrays. Plan: PREREG_telepathy_v1_what_2026_12_28.md.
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

import run_once as ro                # noqa: E402
import run_scenes as rc              # noqa: E402
import run_sentence as rs            # noqa: E402
import run_strangers as rg           # noqa: E402
import run_sure as rn                # noqa: E402
import run_swap as rw                # noqa: E402
import run_trust as rt               # noqa: E402
import run_unexplained as ru         # noqa: E402
import run_vocab as rv               # noqa: E402
import scene_set as sc               # noqa: E402
import sentence_set as ss            # noqa: E402
import telepathy_what as tw          # noqa: E402

PREREG = "papers/mind-instrument/telepathy-v1/PREREG_telepathy_v1_what_2026_12_28.md"
SEED = 20270921                                         # the voice each event is said in, and the words said at random
LOCKED = ("run_what.py", "telepathy_what.py", *rn.LOCKED)
_W = {}
_r = rv._r


def said_in(test, k):
    """For deal k, the row in which each event is said."""
    ev = np.unique(test[:, :3], axis=0, return_inverse=True)[1].ravel()
    at = np.stack([[np.flatnonzero((ev == e) & (test[:, 3] == v))[0] for v in (0, 1)] for e in range(ev.max() + 1)])
    return at[np.arange(len(at)), np.random.default_rng([SEED, k]).integers(2, size=len(at))]


def talk(arg):
    """All 192 events said to one receiver by one stranger."""
    k, a, b = arg
    m, z = rt.reader((k, a, b, _W["odds"][(k, a, b)]))
    _, label, order = _W["mended"][(a, b)]
    rows = said_in(_W["test"], k)
    t = _W["test"][rows]
    of = np.empty(len(label), dtype=int)
    of[_W["list"][a]] = np.arange(len(label))               # where the sender's words stand on its own list
    word = label[of[t[:, :2]]]                              # what the receiver makes of each word if it is said by itself
    H, n = tw.Heard(m, z[rows], order), len(t)
    r = np.random.default_rng([SEED, k, _W["names"].index(a), _W["names"].index(b)])
    got = [tw.ask(H, s, word[s]) for s in range(n)]
    end, first = (np.array([x[c] for x in got]) for c in (0, 1))
    asked = np.array([[c in x[2] for c in (0, 1)] for x in got])
    blind = np.zeros(2 * n, dtype=bool)                     # as many words, said unasked: any noun of any event
    blind[r.permutation(2 * n)[:asked.sum()]] = True
    blind = blind.reshape(n, 2)
    unasked = np.array([tw.given(H, s, word[s], np.flatnonzero(blind[s])) for s in range(n)])
    p = np.roll(np.arange(n), 1)[np.argsort(r.permutation(n))]
    p = np.where(p == np.arange(n), (p + 1) % n, p)         # the sentence of another event, and the right words for this one
    other = np.array([tw.ask(H, int(p[s]), word[s])[0] for s in range(n)])
    return {"end": end, "first": first, "asked": asked, "blind": blind, "unasked": unasked, "other": other, "other_of": p, "word": word}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--older", action="store_true")
    ap.add_argument("--lists", default=str(HERE / "receipt_sure.json"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    t0 = time.time()
    out = Path(a.out) if a.out else HERE / ("practice_what.json" if a.older else "receipt_what.json")
    if out.exists():
        print(f"run_what.py: {out} exists; a receipt is not rewritten. Pass --out.", file=sys.stderr)
        return 2
    if not a.older and not (REPO / PREREG).exists():
        print("run_what.py: there is no plan yet", file=sys.stderr)
        return 2
    src = Path(a.lists)
    before = json.loads(src.read_text(encoding="utf-8"))
    group = "set_aside" if a.older else "fresh"
    if before["group"] != group or before["smoke"] != a.older or not before["result"]["control"]["ok"]:
        print("run_what.py: those are not the lists of this run, or their controls failed", file=sys.stderr)
        return 2
    seeds = before["seeds"]
    rt.SEEDS = tuple(seeds)
    names, near, others, state, ctrl, stamp = ru.load(group)
    if stamp != before["arrays_sha256"]:
        print("run_what.py: the arrays are not those the lists were read from", file=sys.stderr)
        return 2
    world = {"near": near, "others": others, "names": names, "group": {m: group for m in names},
             "list": {m: np.random.default_rng([seeds[0], 1, i]).permutation(len(others)) for i, m in enumerate(names)}}
    _W.update(world, state=state, shared=rs.tables()[0], test=rc.in_vocabulary(ss.tellings(sc.events()), 2), odds={})
    for module in (rv, rw, ru):
        module._W.update(world)
    talks, files = [(r["deal"], r["a"], r["b"]) for r in before["result"]["rows"] if r["claimed"]], {}
    kept = src.with_name(src.stem + "_so_far")
    for q in talks:
        f = kept / ("_".join(map(str, q)) + ".npz")
        files[f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
        _W["odds"][q] = rn._load(f)[2]
    pairs = sorted({q[1:] for q in talks})
    where = {p: i for i, p in enumerate([(x, y) for x in names for y in names if x != y and rv.FAMILY[x] != rv.FAMILY[y]])}
    with Pool(a.procs) as pool:                             # only the dictionaries of the pairs that are needed
        got = pool.map(rv._search, [(*p, s, where[p]) for p in pairs for s in range(3)], chunksize=1)
    ru._W["dict"] = {p: np.concatenate([got[3 * i + s] + rv.NB * s for s in range(3)]) for i, p in enumerate(pairs)}
    with Pool(a.procs) as pool:
        _W["mended"] = dict(zip(pairs, pool.map(ru.mended, pairs, chunksize=1)))
    for module in (rg, ro, rt, rn):
        module._W.update(_W)
    with Pool(a.procs) as pool:
        got = pool.map(talk, talks, chunksize=1)
    rows, store = [], {}
    for q, x in zip(talks, got):
        t = _W["test"][said_in(_W["test"], q[0])]
        ok = {c: (x[c] == t).all(1) for c in ("first", "end", "unasked", "other")}
        w = x["asked"].sum(1)
        rows.append({"deal": q[0], "a": q[1], "b": q[2], "events": len(t), "words": int(w.sum()), "words_an_event": _r(w.mean()),
                     "asked_for": [int((w == c).sum()) for c in (0, 1, 2)],
                     "right_by_words_asked": [int(ok["end"][w == c].sum()) for c in (0, 1, 2)],
                     "whole_at_first": _r(ok["first"].mean()), "whole_in_the_end": _r(ok["end"].mean()),
                     "whole_if_said_at_random": _r(ok["unasked"].mean()), "whole_after_another_sentence": _r(ok["other"].mean()),
                     "words_understood": _r((x["word"] == t[:, :2]).mean())})
        store.update({f"{c}|{'|'.join(map(str, q))}": v.astype(bool if c in ("asked", "blind") else np.uint16) for c, v in x.items()})

    def mean(x):
        return _r(np.mean([r[x] for r in rows])) if rows else 0.0
    res = {"n_words": len(others), "talks": len(rows), "events": sum(r["events"] for r in rows), "rows": rows,
           "whole": {"at_first": mean("whole_at_first"), "in_the_end": mean("whole_in_the_end"),
                     "if_said_at_random": mean("whole_if_said_at_random"),
                     "after_another_sentence": mean("whole_after_another_sentence")},
           "words_an_event": mean("words_an_event") if rows else 2.0,
           "one_word": {"events": sum(r["asked_for"][1] for r in rows), "right": sum(r["right_by_words_asked"][1] for r in rows)},
           "none": {"events": sum(r["asked_for"][0] for r in rows), "right": sum(r["right_by_words_asked"][0] for r in rows)}}
    res["whole"]["asking_over_random"] = _r(res["whole"]["in_the_end"] - res["whole"]["if_said_at_random"])
    said = out.with_name(out.stem + "_said.npz")
    np.savez_compressed(said, **store)
    from styxx.prereg_ci import rescore
    rec = {"prereg": PREREG, "smoke": bool(a.older), "group": group, "seed": SEED, "seeds": seeds, "arrays_sha256": stamp,
           "lists_from": {"file": src.name, "sha256": hashlib.sha256(src.read_bytes()).hexdigest(), "lists_sha256": files},
           "said_sha256": hashlib.sha256(said.read_bytes()).hexdigest(),
           "locked_sha256": {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in LOCKED},
           "versions": {"python": platform.python_version(), "numpy": np.__version__},
           "seconds": round(time.time() - t0, 1), "result": res}
    if a.older:
        rec = {"note": "the older six models only, run before the seal; not a receipt",
               **{k: v for k, v in rec.items() if k != "prereg"}}
    else:
        s = rescore((REPO / PREREG).read_text(encoding="utf-8"), rec)
        if s["code"] is not None:
            print(f"run_what.py: the plan's table does not score this run: {s['code']} {s['detail']}", file=sys.stderr)
            return 2
        rec.update(verdict=s["verdict"], gates=s["gates"], gates_sha256=s["gates_sha256"])
    out.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=1))
    print(f"{rec['seconds']} s  verdict: {rec.get('verdict')}  gates {rec.get('gates')}  -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
