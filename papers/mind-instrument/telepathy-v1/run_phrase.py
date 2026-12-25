"""TELEPATHY v1, the phrase receiver: a model's own state for two words, read by a receiver that learns how the
sender builds phrases.

    python papers/mind-instrument/telepathy-v1/run_phrase.py             the sealed run -> receipt_phrase.json
    python papers/mind-instrument/telepathy-v1/run_phrase.py --practice  the nine practice models only
                                                                         -> practice_phrase.json (before the seal)
    python papers/mind-instrument/telepathy-v1/run_phrase.py --smoke     made-up worlds, code check only

The phrases, states, dictionaries and models are the two-word study's (`run_own.py`), unchanged. What is new is the
receiver, `telepathy_phrase.py`. Two states are read:

  after   the state on " together", which is neither word. Every gate uses this one.
  both    the states on the second word and on " together", side by side. Reported only: the second word is being
          read there, so only its first word says anything.

Everything is numpy, from committed arrays. Plan: PREREG_telepathy_v1_phrase_2026_12_25.md.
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
import run_blend as rb              # noqa: E402
import run_landmarks as rl          # noqa: E402
import run_own as ro                # noqa: E402
import telepathy_phrase as tp       # noqa: E402

PREREG = "papers/mind-instrument/telepathy-v1/PREREG_telepathy_v1_phrase_2026_12_25.md"
OWN = HERE / "receipt_own.json"
SEED = 20270115
FAMILY = rb.FAMILY
LOCKED = ("run_phrase.py", "telepathy_phrase.py", "run_own.py", "own_pairs.py", "fresh_words.py", "run_blend.py",
          "run_nolist.py", "run_interpreter.py", "run_forward.py", "telepathy_landmarks.py", "run_landmarks.py",
          "telepathy_search.py", "telepathy_lib.py", "run.py")
_W = {}


def _r(x, nd=4):
    return round(float(x), nd)


def views(own, n):
    """Per reading the sender's states for the anchor phrases and for the test phrases."""
    side = []
    for s in ("word", "after"):
        X = own[s] - own[s][:n].mean(0)
        side.append(X / np.sqrt((X[:n] ** 2).sum(1).mean()))
    X = np.concatenate(side, axis=1)
    return {"after": (own["after"][:n], own["after"][n:]), "both": (X[:n], X[n:])}


def sent(own, n):
    """All that leaves the sender: distances among its anchor phrases, and from each test phrase to them."""
    return {k: (tp.distances(S, S), tp.distances(Q, S)) for k, (S, Q) in views(own, n).items()}


def receiver_side(b):
    w = _W
    Rb = np.asarray(w["reps"][b], dtype=np.float64)
    mu = Rb[w["anchors"]].mean(0)
    return rb.unit(Rb, w["anchors"], mu), rb.unit(Rb, w["words"], mu)


def scores(message, own_anchors, words, pi, phrases):
    Y, z = tp.embed(*message)
    m = tp.learn(Y, own_anchors[pi], phrases)
    return tp.read(m, z, words), m["explained_left_out"]


def split(picks, sets, kinds):
    """The marks, and the whole-pair share by the kind of the words (hand-written kinds are 0 and up)."""
    out = {k: _r(v) for k, v in tp.marks(picks, sets).items()}
    ok, hand = (picks == sets).all(1), (kinds[sets] >= 0)
    for name, m in (("hand_written", hand.all(1)), ("one_drawn", hand.any(1) & ~hand.all(1)), ("drawn", ~hand.any(1))):
        out["whole_" + name] = _r(ok[m].mean()) if m.any() else None
    return out


def pair_row(arg):
    a, b, idx = arg
    w = _W
    Ab, Wb = receiver_side(b)
    pi = np.arange(len(Ab)) if a == b else w["dict_of"](0, a, b)
    row = {"a": a, "b": b, "self": a == b, "xfam": FAMILY[a] != FAMILY[b], "held_a": a in w["held"],
           "held_b": b in w["held"], "read": {}}
    for k, msg in w["sent"][a].items():
        S, ev = scores(msg, Ab, Wb, pi, w["cal"])
        row["read"][k] = {**split(tp.best(S), w["sets"], w["kinds"]), "explained_left_out": _r(ev)}
    if row["xfam"]:                                     # the same message through a wrong dictionary, or wrong phrases
        r = np.random.default_rng([SEED, idx])
        for name, p, c in (("wrong_dictionary", r.permutation(len(Ab)), w["cal"]),
                           ("wrong_phrases", pi, w["cal"][r.permutation(len(w["cal"]))])):
            S, _ = scores(w["sent"][a]["after"], Ab, Wb, p, c)
            row["read"][name] = {k: _r(v) for k, v in tp.marks(tp.best(S), w["sets"]).items()}
    return row


def chorus_row(arg):
    group, b, senders = arg
    w = _W
    Ab, Wb = receiver_side(b)
    total, reads = 0.0, {}
    for i, a in enumerate(senders, 1):
        total = total + scores(w["sent"][a]["after"], Ab, Wb, w["dict_of"](0, a, b), w["cal"])[0]
        reads[str(i)] = split(tp.best(total), w["sets"], w["kinds"])
    return {"group": group, "b": b, "senders": senders, "by_senders": reads, "all": reads[str(len(senders))]}


def chorus_jobs(names, held):
    """One sender from each other family, the first in the arrays' order. Among the set-aside models, among the
    practice models, and everyone."""
    def pick(pool, b):
        out, seen = [], {FAMILY[b]}
        for a in pool:
            if FAMILY[a] not in seen:
                seen.add(FAMILY[a])
                out.append(a)
        return out
    H, P = [m for m in names if m in held], [m for m in names if m not in held]
    jobs = [("held_out", b, pick(H, b)) for b in H] + [("practice", b, pick(P, b)) for b in P]
    return jobs + ([("everyone", b, pick(names, b)) for b in names] if H else [])


def mean_of(cells):
    if not cells:
        return None
    out = {"n_rows": len(cells)}
    for k in cells[0]:
        v = [c[k] for c in cells if c[k] is not None]
        out[k] = _r(np.mean(v), 6) if v else None
        if k in ("first", "whole"):
            out[k + "_min"] = _r(min(v))
    return out


def summarise(rows, chorus):
    X = [r for r in rows if r["xfam"]]
    groups = {"held_out": [r for r in X if r["held_a"] and r["held_b"]],
              "practice": [r for r in X if not r["held_a"] and not r["held_b"]],
              "one_held_out": [r for r in X if r["held_a"] != r["held_b"]],
              "same_model_held_out": [r for r in rows if r["self"] and r["held_a"]],
              "same_model_practice": [r for r in rows if r["self"] and not r["held_a"]]}
    out = {g: {k: mean_of([r["read"][k] for r in rs]) for k in rs[0]["read"]} for g, rs in groups.items() if rs}
    out["chorus"] = {g: mean_of([c["all"] for c in chorus if c["group"] == g])
                     for g in ("held_out", "practice", "everyone") if any(c["group"] == g for c in chorus)}
    return out


def earlier_reader(names, own, cal, test, held):
    """The control: sets up the two-word study's own reading (`run_own.pair_row`) for every pair of set-aside models,
    to be compared with its committed receipt. Returns the pairs."""
    w = _W
    made = {m: ro.sender_points(w["reps"][m], own[m], w["anchors"], cal, test)[0] for m in held}
    ro._W.update({"reps": w["reps"], "anchors": w["anchors"], "words": w["words"], "sets": w["sets"],
                  "dict_of": w["dict_of"], "held": set(held), "points": made})
    return [(a, b) for a in held for b in held if FAMILY[a] != FAMILY[b]]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--practice", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    t0 = time.time()
    name = "receipt_phrase_smoke.json" if a.smoke else "practice_phrase.json" if a.practice else "receipt_phrase.json"
    out = Path(a.out) if a.out else HERE / name
    if out.exists() and not a.smoke:
        print(f"run_phrase.py: {out} exists; a committed receipt is not rewritten. Pass --out.", file=sys.stderr)
        return 2
    names, R, anchors, words, dict_of, own, ctrl, stamp = ro.made_up() if a.smoke else ro.load()
    held = [m for m in names if m in (set(rb.held_out(names)) if a.smoke else set(rb.HELD))]
    if a.practice:                                      # nothing of a set-aside model is kept past this line
        names = [m for m in names if m not in held]
        R, own, held = {m: R[m] for m in names}, {m: own[m] for m in names}, []
    kinds = ro.nl.fresh_world(a.smoke)[4]
    cal, test = op.pairs()
    at, wt = {int(i): n for n, i in enumerate(anchors)}, {int(i): n for n, i in enumerate(words)}
    c = np.array([[at[int(x)], at[int(y)]] for x, y in cal])
    q = np.array([[wt[int(x)], wt[int(y)]] for x, y in test])
    _W.update({"reps": R, "anchors": anchors, "words": words, "dict_of": dict_of, "held": set(held), "cal": c, "sets": q,
               "kinds": kinds, "sent": {m: sent(own[m], len(cal)) for m in names}})
    jobs = [(x, y, i) for i, (x, y) in enumerate((x, y) for x in names for y in names)
            if x == y or FAMILY[x] != FAMILY[y]]
    old = earlier_reader(names, own, cal, test, held) if held else []
    with Pool(a.procs) as pool:                         # the workers are forked copies of _W
        rows = pool.map(pair_row, jobs, chunksize=1)
        earlier = pool.map(ro.pair_row, old, chunksize=1)
    with Pool(min(a.procs, 2)) as pool:                 # a chorus holds one table of all pairs per message
        chorus = pool.map(chorus_row, chorus_jobs(names, set(held)), chunksize=1)
    res = summarise(rows, chorus)
    res["rows"], res["chorus_rows"], res["held_out_models"] = rows, chorus, held
    if a.practice:
        rec = {"note": "practice models only, run before the seal; not a receipt", "result": res,
               "seconds": round(time.time() - t0, 1)}
        out.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    else:
        e = {(r["a"], r["b"]): r["read"]["after/fitted"] for r in earlier}
        res["earlier_reader"] = {k: _r(np.mean([v[k] for v in e.values()]), 6) for k in ("first", "second", "whole")}
        if a.smoke:
            diff = 0.0
        else:
            committed = {(r["a"], r["b"]): r["read"]["after/fitted"]
                         for r in json.loads(OWN.read_text(encoding="utf-8"))["result"]["rows"]}
            diff = max(abs(v[k] - committed[p][k]) for p, v in e.items() for k in ("first", "second", "whole"))
            stamp[OWN.name] = rl._sha(OWN)
        wrong = max(res["held_out"][k]["whole"] for k in ("wrong_dictionary", "wrong_phrases"))
        ctrl.update(n_held_out=len(held), n_practice=len(names) - len(held), earlier_reader_rows=len(e),
                    earlier_reader_largest_difference=_r(diff, 6), wrong_handshake_whole=_r(wrong, 6))
        ctrl["ok"] = int(bool(ctrl["pairs_are_the_plans"] and ctrl["stored_words_read_again"] and ctrl["shapes_ok"]
                              and (a.smoke or len(names) == 15) and len(e) >= 1 and diff <= 1e-4
                              and wrong <= 0.01))
        res["control"] = ctrl
        from styxx.prereg_ci import rescore
        rec = {"prereg": PREREG, "smoke": bool(a.smoke), "seed": SEED, "arrays_sha256": stamp,
               "locked_sha256": {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in LOCKED},
               "versions": {"python": platform.python_version(), "numpy": np.__version__},
               "seconds": round(time.time() - t0, 1), "result": res}
        sc = rescore((REPO / PREREG).read_text(encoding="utf-8"), rec)
        if sc["code"] is not None:
            print(f"run_phrase.py: the plan's table does not score this run: {sc['code']} {sc['detail']}", file=sys.stderr)
            return 2
        rec.update(verdict=sc["verdict"], gates=sc["gates"], gates_sha256=sc["gates_sha256"])
        out.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
        print(json.dumps(ctrl, indent=1), "\nearlier reader", res["earlier_reader"])
    for g, t in res.items():
        if g in ("rows", "chorus_rows", "held_out_models", "control", "earlier_reader"):
            continue
        for k, v in t.items():
            print(f"{g:20s} {k:17s} rows {v['n_rows']:3d}  first {v['first']:.3f}  second {v['second']:.3f}  "
                  f"whole {v['whole']:.3f} (lowest {v['whole_min']:.3f})  hand-written {v.get('whole_hand_written')}")
    print(f"{round(time.time() - t0)} s  " + ("" if a.practice else f"verdict: {rec['verdict']}  gates {rec['gates']}"), "->", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
