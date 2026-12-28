"""TELEPATHY v1, trust: when the receiver says that it has understood, can it be believed?

    python papers/mind-instrument/telepathy-v1/run_trust.py           the sealed run -> receipt_trust.json
    python papers/mind-instrument/telepathy-v1/run_trust.py --older   the same on the older six, gates nothing

The lists are dealt as in `run_once.py`, with nothing in common and every event told once, anew for each of `DEALS`. Each is
worked out as there, by eight readings and their mean, but which voice is which is settled by `telepathy_trust.lean`. Two more
readings go through all the steps alone, with one half of the anchors each.

The receiver claims a list if three things hold: halves of the anchors name the last nouns alike (`AGREE`), the two that read
alone name the first nouns alike (`FIRST`), and the voice leans far enough (`LEAN`). A claim is false if fewer than half of the
nouns are right in their roles. In a list it claims it vouches for the sentences that all three readings take to say the same,
and, where it has several senders it claims, for the new messages that they leave no doubt about. The number to watch is how
often it is sure and wrong. Everything is numpy, from committed arrays. Plan: PREREG_telepathy_v1_trust_2026_12_27.md.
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
import run_swap as rw                # noqa: E402
import run_unexplained as ru         # noqa: E402
import run_vocab as rv               # noqa: E402
import scene_set as sc               # noqa: E402
import sentence_set as ss            # noqa: E402
import telepathy_strangers as st     # noqa: E402
import telepathy_swap as sw          # noqa: E402
import telepathy_trust as tt         # noqa: E402
import vocab_set as vs               # noqa: E402

PREREG = "papers/mind-instrument/telepathy-v1/PREREG_telepathy_v1_trust_2026_12_27.md"
SEEDS = (20270701, 20270702)                            # one for each deal of the lists
AGREE = 0.2                                             # the share of last nouns that halves of the anchors must name alike
FIRST = 0.25                                            # and of first nouns, the two readings that went through it all alone
LEAN = 4.0                                              # how far the voice has to lean
RIGHT = 0.5                                             # a claim is false if fewer of the nouns than this are right
CLEAR = 16.0                                            # how far the next best reading of a message has to lie
MIN_FRESH = 5
LOCKED = ("run_trust.py", "telepathy_trust.py", *ro.LOCKED)
_W = {}
_r = rv._r


def _deal(k):
    ro.SEED = SEEDS[k]                                  # `run_once.lists` and its readings are seeded by this


def work_out(arg):
    _deal(arg[0])
    return ro.work_out(arg[1])


def leaning(arg):
    """The odds turned the way they lean, with all the anchors, and how they lean."""
    k, a, b, dealt, Q, got = arg
    _deal(k)
    given = (*ro.set_up(a, b, np.arange(len(vs.anchors())), dealt), ro.N_VERBS)
    i, j = _W["names"].index(a), _W["names"].index(b)
    if got is not None:
        Q = tt.to.settle(*given, [SEEDS[k], 9, i, j], got)
    about = tt.lean(*given, Q, [SEEDS[k], 21, i, j])
    return {c: np.asarray(x, dtype=np.float32) for c, x in tt.turned(Q, about).items()}, about


def alone(arg):
    k, a, b, dealt, half = arg
    _deal(k)
    i, j, n = _W["names"].index(a), _W["names"].index(b), len(vs.anchors())
    use = np.sort(np.random.default_rng([SEEDS[k], 5, i, j, 0]).permutation(n)[half::2])
    Q = tt.alone(*ro.set_up(a, b, use, dealt), ro.N_VERBS, [SEEDS[k], 22, i, j, half])
    return {c: np.asarray(x, dtype=np.float32) for c, x in Q.items()}


def about_a_list(k, p, d, got, end, how, lone):
    """What the receiver says of one list, and whether that is so."""
    _deal(k)
    true, pi = _W["shared"][ro.lists(*p)[0]], rg.dictionary(*p, d)
    said, lab = rg.named(end, pi), [Q["last"].argmax(1) for Q, _ in got]
    ok, all_three, two = (said == true).all(1), tt.same(end, *lone).all(1), tt.same(*lone).mean(0)
    row = {"deal": k, "a": p[0], "b": p[1], "labels": rg.score(said, true),
           "agreed": _r(np.mean([(lab[x] == lab[x + 1]).mean() for x in range(0, ro.READINGS, 2)])),
           "alone_agreed": {c: _r(x) for c, x in zip(tt.NOUNS, two)}, "lean": {c: _r(x) for c, x in how.items()},
           "sentences_alike": int(all_three.sum()), "sentences_alike_right": int((all_three & ok).sum())}
    row["claimed"] = int(row["agreed"] >= AGREE and row["alone_agreed"]["first"] >= FIRST and row["lean"]["sum"] >= LEAN)
    row["right"] = int(row["labels"]["nouns"] >= RIGHT)
    # what the study before would have made of the same readings, by its own signs for the voice and for having understood
    heaps = np.mean([Q["voice"] for Q, _ in got], 0)[:, ::1 if sum(x["sum"] for _, x in got) > 0 else -1]
    then = end if (heaps.argmax(1) == end["voice"].argmax(1)).mean() > 0.5 else {**end, "voice": end["voice"][:, ::-1]}
    was = rg.score(rg.named(then, pi), true)
    row["before"] = {"claimed": int(row["agreed"] >= ro.AGREE), "nouns": was["nouns"], "voice": was["voice"]}
    return row, all_three


def reader(arg):
    k, a, b, Q = arg
    _deal(k)
    return ro.reader(a, b, Q)


def one(arg):
    """The messages from one sender, whose list is claimed."""
    m, z = reader(arg)
    return rw.said(sw.read([m], [z]), _W["mended"][arg[1:3]][1])


def several(arg):
    """The messages from all the senders a receiver has claimed in one deal, and those it vouches for."""
    k, b, senders, heard = arg
    R = [reader((k, a, b, _W["odds"][(k, a, b)])) for a in senders]
    got, clear = tt.read_sure([m for m, _ in R], [z for _, z in R], [_W["mended"][(a, b)][2] for a in senders])
    ok = (got == _W["test"]).all(1)
    sure = (clear >= CLEAR) & np.any([(h == got).all(1) for h in heard], axis=0)
    return {"deal": k, "b": b, "senders": senders, "whole": _r(ok.mean()), "sure": int(sure.sum()),
            "sure_right": int((sure & ok).sum()),
            "both_nouns": _r((got[:, :2] == _W["test"][:, :2]).all(1).mean())}, got, sure


def share(x, n, none=0.0):
    return _r(x / n) if n else none


def tally(rows, dealt, keep, ctrl, pairs, deals, procs):
    """The messages, from the lists it claims, and how often it is sure and wrong; one that is never sure counts as always
    wrong. `keep`: the sentences read alike."""
    names = _W["names"]
    C = [r for r in rows if r["claimed"]]
    with Pool(procs) as pool:
        heard = dict(zip([(r["deal"], r["a"], r["b"]) for r in C],
                         pool.map(one, [(*q, _W["odds"][q]) for q in ((r["deal"], r["a"], r["b"]) for r in C)], chunksize=1)))
        many = []
        for k in range(deals):
            for b in names:
                s = [r["a"] for r in C if (r["deal"], r["b"]) == (k, b)]
                if len(s) > 1:
                    many.append((k, b, s, [heard[(k, x, b)] for x in s]))
        X = pool.map(several, many, chunksize=1)
    for r in C:
        r["read"] = rw.marks(heard[(r["deal"], r["a"], r["b"])], _W["test"])
    store = {}                                              # what each receiver took each list, and the messages, to say
    for r in rows:
        q = (r["deal"], r["a"], r["b"])
        _deal(q[0])
        key = "|".join(map(str, q))
        store[f"odds|{key}"] = np.rint(255 * np.sqrt(np.concatenate([_W["odds"][q][c] for c in st.PARTS], 1))).astype(np.uint8)
        store[f"list|{key}"] = rg.named(_W["odds"][q], rg.dictionary(*q[1:])).astype(np.uint16)
        store[f"alike|{key}"] = keep[q]
        if r["claimed"]:
            store[f"messages|{key}"] = heard[q].astype(np.uint16)
    for x, g, s in X:
        store[f"several|{x['deal']}|{x['b']}"], store[f"sure|{x['deal']}|{x['b']}"] = g.astype(np.uint16), s
    X = [x for x, _, _ in X]

    def told_of(rows_):
        return [tuple(int(x) for x in e) for e in _W["shared"][rows_, :3]]
    both = []
    for k in range(deals):
        _deal(k)
        both += [(told_of(x), told_of(y)) for x, y in (ro.lists(*p) for p in pairs)]
    ctrl.update(events_in_common=max(len(set(x) & set(y)) for x, y in both),
                events_told_twice=max(len(z) - len(set(z)) for x_y in both for z in x_y),
                dealt_claimed=int(sum(r["claimed"] for r in dealt)))
    ctrl["ok"] = int(ctrl["dealt_claimed"] == 0 and ctrl["events_in_common"] == 0 and ctrl["events_told_twice"] == 0)
    B = [r for r in rows if r["before"]["claimed"]]
    vouched, right = sum(r["sentences_alike"] for r in C), sum(r["sentences_alike_right"] for r in C)
    sure, sure_right = sum(x["sure"] for x in X), sum(x["sure_right"] for x in X)
    res = {"n_words": len(_W["others"]), "n_pairs": len(pairs), "n_lists": len(rows), "rows": rows, "several_rows": X,
           "dealt_rows": dealt,
           "lists": {"claimed": len(C), "share": _r(len(C) / len(rows)), "false": sum(1 - r["right"] for r in C),
                     "false_confidence": share(sum(1 - r["right"] for r in C), len(C), 1.0),
                     "right_and_not_claimed": sum(r["right"] and not r["claimed"] for r in rows),
                     "backwards": sum(r["labels"]["voice"] < 0.5 for r in rows),
                     "claimed_backwards": sum(r["labels"]["voice"] < 0.5 for r in C)},
           "before": {"claimed": len(B), "false": sum(r["before"]["nouns"] < RIGHT for r in B),
                      "false_confidence": share(sum(r["before"]["nouns"] < RIGHT for r in B), len(B), 1.0),
                      "claimed_backwards": sum(r["before"]["voice"] < 0.5 for r in B)},
           "sentences": {"in_claimed_lists": 576 * len(C), "vouched": vouched, "share": share(vouched, 576 * len(C)),
                         "false_confidence": share(vouched - right, vouched, 1.0)},
           "messages": {"from_several": len(_W["test"]) * len(X), "vouched": sure, "share": share(sure, len(_W["test"]) * len(X)),
                        "false_confidence": share(sure - sure_right, sure, 1.0),
                        "whole_from_one": _r(np.mean([r["read"]["whole"] for r in C])) if C else None,
                        "whole_from_several": _r(np.mean([x["whole"] for x in X])) if X else None},
           "labels": {x: _r(np.mean([r["labels"][x] for r in rows])) for x in rows[0]["labels"]}, "control": ctrl}
    return res, store


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--older", action="store_true")
    ap.add_argument("--deals", type=int, default=len(SEEDS))
    ap.add_argument("--out", default=None)
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    t0 = time.time()
    out = Path(a.out) if a.out else HERE / ("practice_trust.json" if a.older else "receipt_trust.json")
    if out.exists():
        print(f"run_trust.py: {out} exists; a receipt is not rewritten. Pass --out.", file=sys.stderr)
        return 2
    if not a.older and (a.deals != len(SEEDS) or not (REPO / PREREG).exists()):
        print("run_trust.py: there is no plan yet, or not all of its deals are asked for", file=sys.stderr)
        return 2
    group = "set_aside" if a.older else "fresh"
    names, near, others, state, ctrl, stamp = ru.load(group)
    ctrl.update(models_read=names, n_models=len(names))
    if not (ctrl["set_is_the_plans"] and ctrl["together_against_alone"] and ctrl["against_stored_words"]
            and ctrl["shapes_ok"] and ctrl["read_again_as_before"] and len(names) >= MIN_FRESH):
        print("run_trust.py: the inputs fail the control", file=sys.stderr)
        return 2
    world = {"near": near, "others": others, "names": names, "group": {m: group for m in names},
             "list": {m: np.random.default_rng([SEEDS[0], 1, i]).permutation(len(others)) for i, m in enumerate(names)}}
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
    ro._W.update(_W)
    print(f"words: {time.time() - t0:.0f} s", flush=True)
    jobs = [(k, p, False) for k in range(a.deals) for p in pairs] + [(0, p, True) for p in first.values()]
    rows, dealt, _W["odds"], keep = [], [], {}, {}
    with Pool(a.procs) as pool:
        for i, (k, p, d) in enumerate(jobs):
            lone = [pool.apply_async(alone, ((k, *p, d, h),)) for h in (0, 1)]
            got = pool.map(work_out, [(k, (*p, x, d, None, 0)) for x in range(ro.READINGS)], chunksize=1)
            end, how = pool.apply(leaning, ((k, *p, d, None, got),))
            for stage in range(len(tt.to.STAGES)):
                part = [(k, (*p, x, d, end, stage)) for x in range(ro.READINGS)]
                end = st.together([Q for Q, _ in pool.map(work_out, part, chunksize=1)])
            end, how = pool.apply(leaning, ((k, *p, d, end, None),))
            lone = [x.get() for x in lone]
            r, alike = about_a_list(k, p, d, got, end, how, lone)
            (dealt if d else rows).append(r)
            if not d:
                _W["odds"][(k, *p)], keep[(k, *p)] = end, alike
            print(i + 1, "of", len(jobs), k, *p, "dealt" if d else "", "claimed" if r["claimed"] else "not claimed", "nouns",
                  r["labels"]["nouns"], "voice", r["labels"]["voice"], "first alike", r["alone_agreed"]["first"], "lean",
                  r["lean"]["sum"], f"{time.time() - t0:.0f} s", flush=True)
    res, store = tally(rows, dealt, keep, ctrl, pairs, a.deals, a.procs)
    said = out.with_name(out.stem + "_said.npz")
    np.savez_compressed(said, **store)
    from styxx.prereg_ci import rescore
    rec = {"prereg": PREREG, "smoke": bool(a.older), "group": group, "seeds": SEEDS[:a.deals], "arrays_sha256": stamp,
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
            print(f"run_trust.py: the plan's table does not score this run: {s['code']} {s['detail']}", file=sys.stderr)
            return 2
        rec.update(verdict=s["verdict"], gates=s["gates"], gates_sha256=s["gates_sha256"])
    out.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if "rows" not in k}, indent=1))
    print(f"{rec['seconds']} s  verdict: {rec.get('verdict')}  gates {rec.get('gates')}  -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
