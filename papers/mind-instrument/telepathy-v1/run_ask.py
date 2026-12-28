"""TELEPATHY v1, ask: "say that again?" The receiver asks for the other telling of what it is not sure of.

    python papers/mind-instrument/telepathy-v1/run_ask.py        the sealed run -> receipt_ask.json, after run_sure.py
    python papers/mind-instrument/telepathy-v1/run_ask.py --older --lists DIR/practice_sure.json     gates nothing

It goes on from `run_sure.py`: the same lists, worked out there and kept one to a file, and the same claims. The 384 new messages
are 192 events, each in both voices. Here every event is said once, in a voice that is drawn at random, to every receiver that
has claimed two strangers or more. It is sure of it, or it asks for the other voice and is sure then, or it is not
(`telepathy_ask.talk`).

Control: the same with the answers dealt at random, so that each belongs to another question; a receiver that is as sure of those
does not listen. Everything is numpy, from committed arrays. Plan: PREREG_telepathy_v1_ask_2026_12_28.md.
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
import telepathy_ask as ta           # noqa: E402
import telepathy_trust as tt         # noqa: E402

PREREG = "papers/mind-instrument/telepathy-v1/PREREG_telepathy_v1_ask_2026_12_28.md"
SEED = 20270911                                         # the voice each event is first said in, and the answers of the control
LOCKED = ("run_ask.py", "telepathy_ask.py", *rn.LOCKED)
_W = {}
_r = rv._r


def tellings(test, k):
    """For deal k: the row in which each event is first said, the row of its other telling, and an answer to another question."""
    ev = np.unique(test[:, :3], axis=0, return_inverse=True)[1].ravel()
    at = np.stack([[np.flatnonzero((ev == e) & (test[:, 3] == v))[0] for v in (0, 1)] for e in range(ev.max() + 1)])
    r = np.random.default_rng([SEED, k])
    v = r.integers(2, size=len(at))
    i, p = np.arange(len(at)), r.permutation(len(at))
    wrong = np.empty(len(at), dtype=int)
    wrong[p] = np.roll(p, 1)                                # nobody gets their own
    return at[i, v], at[i, 1 - v], at[wrong, 1 - v]


def conversation(arg):
    """All 192 events said to one receiver by the strangers whose lists it claims."""
    k, b, senders = arg
    R = [rn.readers((k, a, b, False))[0] for a in senders]
    order = [_W["mended"][(a, b)][2] for a in senders]
    first, other, wrong = tellings(_W["test"], k)

    def by(answers=None):
        read = tt.read_sure if answers is None else ta.read_twice

        def one(rows, v):
            m = [x[v][0] for x in rows]
            z = [[x[v][1][i] for x in rows] for i in ((first,) if answers is None else (first, answers))]
            return m, z
        (m, z), n = one(R, 0), len(R)
        (G, clear), halves = read(m, *z, order), []
        for v in (1, 2):
            m, z = one(R, v)
            halves.append(read(m, *z, order)[0])
        singles = []
        for i in range(n):
            m, z = one([R[i]], 0)
            singles.append(read(m, *z, [order[i]])[0])
        return G, clear, halves, singles
    once = by()
    return once, by(other), by(wrong)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--older", action="store_true")
    ap.add_argument("--lists", default=str(HERE / "receipt_sure.json"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    t0 = time.time()
    out = Path(a.out) if a.out else HERE / ("practice_ask.json" if a.older else "receipt_ask.json")
    if out.exists():
        print(f"run_ask.py: {out} exists; a receipt is not rewritten. Pass --out.", file=sys.stderr)
        return 2
    if not a.older and not (REPO / PREREG).exists():
        print("run_ask.py: there is no plan yet", file=sys.stderr)
        return 2
    src = Path(a.lists)
    before = json.loads(src.read_text(encoding="utf-8"))
    group = "set_aside" if a.older else "fresh"
    if before["group"] != group or before["smoke"] != a.older or not before["result"]["control"]["ok"]:
        print("run_ask.py: those are not the lists of this run, or their controls failed", file=sys.stderr)
        return 2
    seeds = before["seeds"]
    rt.SEEDS = tuple(seeds)
    names, near, others, state, ctrl, stamp = ru.load(group)
    if stamp != before["arrays_sha256"]:
        print("run_ask.py: the arrays are not those the lists were read from", file=sys.stderr)
        return 2
    world = {"near": near, "others": others, "names": names, "group": {m: group for m in names},
             "list": {m: np.random.default_rng([seeds[0], 1, i]).permutation(len(others)) for i, m in enumerate(names)}}
    _W.update(world, state=state, shared=rs.tables()[0], test=rc.in_vocabulary(ss.tellings(sc.events()), 2), odds={})
    for module in (rv, rw, ru):
        module._W.update(world)
    groups, files = [], {}
    for k in range(len(seeds)):
        for b in names:
            s = [r["a"] for r in before["result"]["rows"] if (r["deal"], r["b"]) == (k, b) and r["claimed"]]
            if len(s) > 1:
                groups.append((k, b, s))
    kept = src.with_name(src.stem + "_so_far")
    for k, b, s in groups:
        for x in s:
            f = kept / f"{k}_{x}_{b}.npz"
            row, _, end, lone = rn._load(f)
            files[f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
            _W["odds"][(k, x, b, False)] = (end, lone)
    pairs = sorted({(x, b) for _, b, s in groups for x in s})
    where = {p: i for i, p in enumerate([(x, y) for x in names for y in names if x != y and rv.FAMILY[x] != rv.FAMILY[y]])}
    with Pool(a.procs) as pool:                             # only the dictionaries of the pairs that are needed
        got = pool.map(rv._search, [(*p, s, where[p]) for p in pairs for s in range(3)], chunksize=1)
    ru._W["dict"] = {p: np.concatenate([got[3 * i + s] + rv.NB * s for s in range(3)]) for i, p in enumerate(pairs)}
    with Pool(a.procs) as pool:
        _W["mended"] = dict(zip(pairs, pool.map(ru.mended, pairs, chunksize=1)))
    for module in (rg, ro, rt, rn):
        module._W.update(_W)
    with Pool(a.procs) as pool:
        talks = pool.map(conversation, groups, chunksize=1)
    rows, store = [], {}
    for (k, b, s), (once, twice, dealt) in zip(groups, talks):
        t = _W["test"][tellings(_W["test"], k)[0]]
        said, at_once, after = ta.talk(once, twice)
        no, _, fooled = ta.talk(once, dealt)
        ok, ok1, okd = ((x == t).all(1) for x in (said, once[0], no))
        rows.append({"deal": k, "b": b, "senders": s, "events": len(t), "sure_at_once": int(at_once.sum()),
                     "sure_at_once_right": int((at_once & ok).sum()), "sure_after": int(after.sum()),
                     "sure_after_right": int((after & ok).sum()), "whole_once": _r(ok1.mean()), "whole_in_the_end": _r(ok.mean()),
                     "sure_of_a_wrong_answer": int(fooled.sum()), "sure_of_a_wrong_answer_right": int((fooled & okd).sum())})
        q = f"{k}|{b}"
        for name, x in (("once", once), ("twice", twice), ("dealt", dealt)):
            store.update({f"{name}|{q}": x[0].astype(np.uint16), f"{name}_clear|{q}": x[1].astype(np.float32),
                          f"{name}_halves|{q}": np.array(x[2]).astype(np.uint16), f"{name}_alone|{q}": np.array(x[3]).astype(np.uint16)})
        store.update({f"said|{q}": said.astype(np.uint16), f"at_once|{q}": at_once, f"after|{q}": after})
    n = sum(r["events"] for r in rows)
    c = {x: sum(r[x] for r in rows) for x in rows[0] if x.startswith("sure")} if rows else {}
    sure = c.get("sure_at_once", 0) + c.get("sure_after", 0)
    right = c.get("sure_at_once_right", 0) + c.get("sure_after_right", 0)

    def share(x, y, none=0.0):
        return _r(x / y) if y else none
    res = {"n_words": len(others), "talks": len(rows), "events": n, "rows": rows,
           "at_once": {"sure": c.get("sure_at_once", 0), "share": share(c.get("sure_at_once", 0), n),
                       "false_confidence": share(c.get("sure_at_once", 0) - c.get("sure_at_once_right", 0), c.get("sure_at_once", 0), 1.0)},
           "in_the_end": {"sure": sure, "share": share(sure, n), "wrong": sure - right, "false_confidence": share(sure - right, sure, 1.0)},
           "asked": n - c.get("sure_at_once", 0),
           "whole": {"once": _r(np.mean([r["whole_once"] for r in rows])) if rows else 0.0,
                     "in_the_end": _r(np.mean([r["whole_in_the_end"] for r in rows])) if rows else 0.0},
           "answers_to_another_question": {"sure": c.get("sure_of_a_wrong_answer", 0), "share": share(c.get("sure_of_a_wrong_answer", 0), n)}}
    res["whole"]["gain"] = _r(res["whole"]["in_the_end"] - res["whole"]["once"])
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
            print(f"run_ask.py: the plan's table does not score this run: {s['code']} {s['detail']}", file=sys.stderr)
            return 2
        rec.update(verdict=s["verdict"], gates=s["gates"], gates_sha256=s["gates_sha256"])
    out.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=1))
    print(f"{rec['seconds']} s  verdict: {rec.get('verdict')}  gates {rec.get('gates')}  -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
