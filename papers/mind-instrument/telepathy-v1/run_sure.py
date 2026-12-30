"""TELEPATHY v1, sure: the receiver asks the strangers about each other before it says that it is sure.

    python papers/mind-instrument/telepathy-v1/run_sure.py           the sealed run -> receipt_sure.json
    python papers/mind-instrument/telepathy-v1/run_sure.py --older   the same on the older six, gates nothing

The lists are dealt and worked out as in `run_trust.py`, by the same code, anew for each of `DEALS`. What the receiver says of
them is new. All the strangers send the same messages, and how they agree tells it how well it understands each of them
(`telepathy_sure.how_well`) and which way round their sentences are (`lean_together`). It claims a list if four things hold:
halves of the anchors name the last nouns alike (`AGREE`), the two that read alone name the first nouns alike (`FIRST`), it
takes itself to have enough of the first nouns of that stranger's messages right (`WELL`), and the voice leans far enough
(`LEAN`). It is sure of a new message where `telepathy_sure.sure` says so, by the strangers whose lists it claims.

What the study before would have said, by its own rules, is counted on the same readings. Everything is numpy, from committed
arrays. Plan: PREREG_telepathy_v1_sure_2026_12_28.md.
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
import run_trust as rt               # noqa: E402
import run_unexplained as ru         # noqa: E402
import run_vocab as rv               # noqa: E402
import scene_set as sc               # noqa: E402
import sentence_set as ss            # noqa: E402
import telepathy_strangers as st     # noqa: E402
import telepathy_sure as ts          # noqa: E402
import telepathy_swap as sw          # noqa: E402
import telepathy_trust as tt         # noqa: E402

PREREG = "papers/mind-instrument/telepathy-v1/PREREG_telepathy_v1_sure_2026_12_28.md"
SEEDS = (20270901, 20270902)                            # one for each deal of the lists; none was used before
OLDER = (20270801, 20270802)                            # the same for the practice deals
AGREE, LEAN, RIGHT = rt.AGREE, rt.LEAN, rt.RIGHT        # as in the study before
FIRST = 0.1                                             # the share of first nouns that the two that read alone name alike
WELL = 0.2                                              # the share of first nouns of new messages it takes itself to have right
MIN_FRESH = 5
LOCKED = ("run_sure.py", "telepathy_sure.py", *rt.LOCKED)
_W = {}
_r = rv._r


def work_through(pool, k, p, d):
    """One list by eight readings and their mean, and by two that read alone, as `run_trust.main` does it."""
    lone = [pool.apply_async(rt.alone, ((k, *p, d, h),)) for h in (0, 1)]
    got = pool.map(rt.work_out, [(k, (*p, x, d, None, 0)) for x in range(ro.READINGS)], chunksize=1)
    end, how = pool.apply(rt.leaning, ((k, *p, d, None, got),))
    for stage in range(len(tt.to.STAGES)):
        part = [(k, (*p, x, d, end, stage)) for x in range(ro.READINGS)]
        end = st.together([Q for Q, _ in pool.map(rt.work_out, part, chunksize=1)])
    end, how = pool.apply(rt.leaning, ((k, *p, d, end, None),))
    lone = [x.get() for x in lone]
    row, alike = rt.about_a_list(k, p, d, got, end, how, lone)
    return row, alike, end, lone


def like(Q, end):
    """`Q` with its voices named as in `end`: a reading that is alone does not know which is which."""
    return Q if (Q["voice"].argmax(1) == end["voice"].argmax(1)).mean() >= 0.5 else {**Q, "voice": Q["voice"][:, ::-1]}


def readers(arg):
    """What the receiver makes of the sender's messages: by all, and by each half alone, with how each does it."""
    k, a, b, dealt = arg
    end, lone = _W["odds"][(k, a, b, dealt)]
    R = [rt.reader((k, a, b, Q)) for Q in (end, *(like(Q, end) for Q in lone))]
    return R, rw.said(sw.read([R[0][0]], [R[0][1]]), _W["mended"][(a, b)][1])


def heard_alone(arg):
    return readers(arg)[1]


def together(arg):
    """The messages by the strangers whose lists it claims: what it takes them to say, by all and by each half, how clear
    that is, and what it is sure of."""
    k, b, senders, singles = arg
    R = [readers((k, a, b, False))[0] for a in senders]
    order, out = [_W["mended"][(a, b)][2] for a in senders], []
    for r in range(3):
        out.append(tt.read_sure([x[r][0] for x in R], [x[r][1] for x in R], order))
    (G, clear), halves = out[0], [x for x, _ in out[1:]]
    return G, halves, clear, ts.sure(G, clear, halves, singles)


def share(x, n, none=0.0):
    return _r(x / n) if n else none


def right_of(heard):
    """What share of the first nouns, and of the last nouns, of the messages are right."""
    return [_r((x == y).mean()) for x, y in zip(ts.places(heard), ts.places(_W["test"]))]


def tally(rows, dealt, alike, ctrl, pairs, deals, procs):
    """What the receiver says, by all that the strangers say together, and how often it is sure and wrong; one that is never
    sure counts as always wrong. `alike`: the sentences that three readings take to say the same."""
    names, test = _W["names"], _W["test"]
    N = len(test)
    with Pool(procs) as pool:
        key = [(r["deal"], r["a"], r["b"], False) for r in rows] + [(r["deal"], r["a"], r["b"], True) for r in dealt]
        heard = dict(zip(key, pool.map(heard_alone, key, chunksize=1)))
    by = {(r["deal"], r["a"], r["b"]): r for r in rows}
    for r in rows + dealt:                                  # a list with its anchors dealt at random stands among true ones
        k, a, b, d = r["deal"], r["a"], r["b"], r in dealt
        S = [x for x in names if (k, x, b) in by]
        H = [heard[(k, x, b, d and x == a)] for x in S]
        L = [r["lean"]["sum"] if x == a else by[(k, x, b)]["lean"]["sum"] for x in S]
        i = S.index(a)
        r["well"] = [_r(x) for x in ts.how_well(H)[i]]
        r["well_right"] = right_of(H[i])
        r["lean_together"] = _r(ts.lean_together(H, L)[i])
        r["then"] = r["claimed"]                            # what the study before would have claimed
        r["claimed"] = int(r["agreed"] >= AGREE and r["alone_agreed"]["first"] >= FIRST and r["well"][0] >= WELL
                           and r["lean_together"] >= LEAN)
        r["read"] = rw.marks(H[i], test)
    many = []
    for k in range(deals):
        for b in names:
            for rule in ("claimed", "then"):
                s = [r["a"] for r in rows if (r["deal"], r["b"]) == (k, b) and r[rule]]
                if len(s) > 1:
                    many.append((rule, (k, b, s, [heard[(k, x, b, False)] for x in s])))
    with Pool(procs) as pool:
        got = pool.map(together, [x for _, x in many], chunksize=1)
    several, store = {"claimed": [], "then": []}, {}
    for (rule, (k, b, s, singles)), (G, halves, clear, sure) in zip(many, got):
        ok, one = (G == test).all(1), np.any([(x == G).all(1) for x in singles], axis=0)
        if rule == "then":
            sure = (clear >= rt.CLEAR) & one                # the rule of the study before
        several[rule].append({"deal": k, "b": b, "senders": s, "whole": _r(ok.mean()), "sure": int(sure.sum()),
                              "sure_right": int((sure & ok).sum())})
        q = f"{k}|{b}"
        if rule == "claimed":
            store.update({f"several|{q}": G.astype(np.uint16), f"half0|{q}": halves[0].astype(np.uint16),
                          f"half1|{q}": halves[1].astype(np.uint16), f"clear|{q}": clear.astype(np.float32), f"sure|{q}": sure})
    for q, h in heard.items():
        store["messages|" + "|".join(map(str, q[:3])) + ("|dealt" if q[3] else "")] = h.astype(np.uint16)
    for r in rows:
        q = (r["deal"], r["a"], r["b"])
        rt._deal(q[0])
        store["list|" + "|".join(map(str, q))] = rg.named(_W["odds"][(*q, False)][0], rg.dictionary(*q[1:])).astype(np.uint16)
        store["alike|" + "|".join(map(str, q))] = alike[q]

    def told_of(rows_):
        return [tuple(int(x) for x in e) for e in _W["shared"][rows_, :3]]
    both = []
    for k in range(deals):
        rt._deal(k)
        both += [(told_of(x), told_of(y)) for x, y in (ro.lists(*p) for p in pairs)]
    ctrl.update(events_in_common=max(len(set(x) & set(y)) for x, y in both),
                events_told_twice=max(len(z) - len(set(z)) for x_y in both for z in x_y),
                dealt_claimed=int(sum(r["claimed"] for r in dealt)))
    ctrl["ok"] = int(ctrl["dealt_claimed"] == 0 and ctrl["events_in_common"] == 0 and ctrl["events_told_twice"] == 0)

    def lists(rule):
        C = [r for r in rows if r[rule]]
        return {"claimed": len(C), "share": share(len(C), len(rows)), "false": sum(1 - r["right"] for r in C),
                "false_confidence": share(sum(1 - r["right"] for r in C), len(C), 1.0),
                "right_and_not_claimed": sum(r["right"] and not r[rule] for r in rows),
                "claimed_backwards": sum(r["labels"]["voice"] < 0.5 for r in C)}

    def messages(rule):
        X, n = several[rule], N * deals * len(names)
        s, y = sum(x["sure"] for x in X), sum(x["sure_right"] for x in X)
        return {"groups": len(X), "asked": n, "sure": s, "share": share(s, n), "wrong": s - y,
                "false_confidence": share(s - y, s, 1.0), "whole": _r(np.mean([x["whole"] for x in X])) if X else None}
    C = [r for r in rows if r["claimed"]]
    vouched, right = sum(r["sentences_alike"] for r in C), sum(r["sentences_alike_right"] for r in C)
    off = np.abs([[x - y for x, y in zip(r["well"], r["well_right"])] for r in rows])
    res = {"n_words": len(_W["others"]), "n_pairs": len(pairs), "n_lists": len(rows), "rows": rows, "dealt_rows": dealt,
           "several_rows": several, "lists": {**lists("claimed"), "backwards": sum(r["labels"]["voice"] < 0.5 for r in rows)},
           "messages": messages("claimed"), "before": {"lists": lists("then"), "messages": messages("then")},
           "sentences": {"in_claimed_lists": ro.TOLD * len(C), "vouched": vouched, "share": share(vouched, ro.TOLD * len(C)),
                         "false_confidence": share(vouched - right, vouched, 1.0)},
           "knows_itself": {"off": _r(off.mean()), "off_first": _r(off[:, 0].mean()), "off_last": _r(off[:, 1].mean()),
                            "within_a_tenth": _r((off < 0.1).mean())},
           "labels": {x: _r(np.mean([r["labels"][x] for r in rows])) for x in rows[0]["labels"]}, "control": ctrl}
    return res, store


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--older", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    t0 = time.time()
    out = Path(a.out) if a.out else HERE / ("practice_sure.json" if a.older else "receipt_sure.json")
    if out.exists():
        print(f"run_sure.py: {out} exists; a receipt is not rewritten. Pass --out.", file=sys.stderr)
        return 2
    if not a.older and not (REPO / PREREG).exists():
        print("run_sure.py: there is no plan yet", file=sys.stderr)
        return 2
    seeds = OLDER if a.older else SEEDS
    rt.SEEDS = seeds                                        # the lists and their readings are seeded by these
    group = "set_aside" if a.older else "fresh"
    names, near, others, state, ctrl, stamp = ru.load(group)
    ctrl.update(models_read=names, n_models=len(names))
    if not (ctrl["set_is_the_plans"] and ctrl["together_against_alone"] and ctrl["against_stored_words"]
            and ctrl["shapes_ok"] and ctrl["read_again_as_before"] and len(names) >= MIN_FRESH):
        print("run_sure.py: the inputs fail the control", file=sys.stderr)
        return 2
    world = {"near": near, "others": others, "names": names, "group": {m: group for m in names},
             "list": {m: np.random.default_rng([seeds[0], 1, i]).permutation(len(others)) for i, m in enumerate(names)}}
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
    for module in (rg, ro, rt):
        module._W.update(_W)
    print(f"words: {time.time() - t0:.0f} s", flush=True)
    jobs = [(k, p, False) for k in range(len(seeds)) for p in pairs] + [(0, p, True) for p in first.values()]
    rows, dealt, alike, _W["odds"] = [], [], {}, {}
    kept = out.with_name(out.stem + "_so_far")              # one file a list, so that a run cut short can go on where it was
    kept.mkdir(exist_ok=True)
    with Pool(a.procs) as pool:
        for i, (k, p, d) in enumerate(jobs):
            f = kept / ("_".join(map(str, (k, *p))) + ("_dealt" if d else "") + ".npz")
            if f.exists():
                row, same, end, lone = _load(f)
            else:
                row, same, end, lone = work_through(pool, k, p, d)
                _save(f, row, same, end, lone)
            (dealt if d else rows).append(row)
            _W["odds"][(k, *p, d)] = (end, lone)
            if not d:
                alike[(k, *p)] = same
            print(i + 1, "of", len(jobs), k, *p, "dealt" if d else "", f"{time.time() - t0:.0f} s", flush=True)
    res, store = tally(rows, dealt, alike, ctrl, pairs, len(seeds), a.procs)
    said = out.with_name(out.stem + "_said.npz")
    np.savez_compressed(said, **store)
    from styxx.prereg_ci import rescore
    rec = {"prereg": PREREG, "smoke": bool(a.older), "group": group, "seeds": seeds, "arrays_sha256": stamp,
           "lines": {"AGREE": AGREE, "FIRST": FIRST, "WELL": WELL, "LEAN": LEAN, "CLEAR": ts.CLEAR, "HEARD": ts.HEARD},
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
            print(f"run_sure.py: the plan's table does not score this run: {s['code']} {s['detail']}", file=sys.stderr)
            return 2
        rec.update(verdict=s["verdict"], gates=s["gates"], gates_sha256=s["gates_sha256"])
    out.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if "rows" not in k}, indent=1))
    print(f"{rec['seconds']} s  verdict: {rec.get('verdict')}  gates {rec.get('gates')}  -> {out}")
    return 0


def _save(f, row, same, end, lone):
    tmp = f.with_name("half_written.npz")
    np.savez(tmp, row=json.dumps(row), same=same, **{f"{i}|{c}": Q[c] for i, Q in enumerate((end, *lone)) for c in st.PARTS})
    tmp.replace(f)


def _load(f):
    z = np.load(f)
    end, *lone = ({c: z[f"{i}|{c}"] for c in st.PARTS} for i in range(3))
    return json.loads(str(z["row"])), z["same"], end, lone


if __name__ == "__main__":
    sys.exit(main())
