"""TELEPATHY v1, room: models that say back what they heard, and mend what they had misunderstood.

    python papers/mind-instrument/telepathy-v1/run_room.py        the sealed run -> receipt_room.json
    python papers/mind-instrument/telepathy-v1/run_room.py --older --sure DIR/practice_sure.json --what DIR/practice_what.json

It goes on from what `run_sure.py` and `run_what.py` stored: what every receiver took every new message of every stranger to say.
In each deal all the models are in one room and hold ROUNDS rounds of talk, each with other sentences (`telepathy_room.round_of`).
After a round each listener works out, from what it heard itself, what every verb of every stranger should have been taken for.
That is then held against what is so. Numpy only, seconds. Plan: PREREG_telepathy_v1_room_2026_12_28.md.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import platform
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(REPO))

import run_scenes as rc              # noqa: E402
import run_vocab as rv               # noqa: E402
import run_what as rh                # noqa: E402
import scene_set as sc               # noqa: E402
import sentence_set as ss            # noqa: E402
import telepathy_room as tm          # noqa: E402

PREREG = "papers/mind-instrument/telepathy-v1/PREREG_telepathy_v1_room_2026_12_28.md"
SEED = 20270931                                         # which sentences are said in a round
ROUNDS = 20
LOCKED = ("run_room.py", "telepathy_room.py", *rh.LOCKED)
_r = rv._r


def right(heard, own, to=None):
    """Share of the new messages whose verb is heard right, once `to` has been put for what was heard."""
    return float(((heard if to is None else to[heard]) == own).mean())


def rounds(heard, own, names, n, seed, dealt=False, many=ROUNDS):
    """For every pair, what the listener should take each verb for, after each of `many` rounds held anew."""
    out = {q: [] for q in heard if q[0] in names and q[1] in names}
    for i in range(many):
        said, back = tm.round_of(heard, own, names, n, np.random.default_rng([SEED, *seed, i]), dealt=dealt)
        for me in names:
            for a, to in tm.work_out(me, heard, own, names, said, back, n).items():
                out[(a, me)].append(to)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--older", action="store_true")
    ap.add_argument("--sure", default=str(HERE / "receipt_sure.json"))
    ap.add_argument("--what", default=str(HERE / "receipt_what.json"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t0 = time.time()
    out = Path(a.out) if a.out else HERE / ("practice_room.json" if a.older else "receipt_room.json")
    if out.exists():
        print(f"run_room.py: {out} exists; a receipt is not rewritten. Pass --out.", file=sys.stderr)
        return 2
    if not a.older and not (REPO / PREREG).exists():
        print("run_room.py: there is no plan yet", file=sys.stderr)
        return 2
    before, stamp = {}, {}
    for name in ("sure", "what"):
        f = Path(getattr(a, name))
        rec, said = json.loads(f.read_text(encoding="utf-8")), f.with_name(f.stem + "_said.npz")
        h = hashlib.sha256(said.read_bytes()).hexdigest()
        if h != rec["said_sha256"] or rec["smoke"] != a.older or rec["group"] != ("set_aside" if a.older else "fresh"):
            print(f"run_room.py: {said.name} is not what {f.name} stored", file=sys.stderr)
            return 2
        before[name] = (rec["result"], np.load(said))
        stamp[f.name], stamp[said.name] = hashlib.sha256(f.read_bytes()).hexdigest(), h
    test = rc.in_vocabulary(ss.tellings(sc.events()), 2)
    own, n = test[:, 2], len(ss.VERBS)
    rows, z = before["sure"][0]["rows"], before["sure"][1]
    talks = before["what"][1]
    names = sorted({x["a"] for x in rows})
    res, store = [], {}
    for k in sorted({x["deal"] for x in rows}):
        heard = {(x["a"], x["b"]): z[f"messages|{k}|{x['a']}|{x['b']}"][:, 2].astype(int) for x in rows if x["deal"] == k}
        got, dealt = rounds(heard, own, names, n, [k]), rounds(heard, own, names, n, [k, 1], dealt=True)
        t = test[rh.said_in(test, k)]
        for x in (x for x in rows if x["deal"] == k):
            q = (x["a"], x["b"])
            h = heard[q]
            was = np.array([tm.most(h[own == v], n) for v in range(n)])
            then = np.array([[to[u] for u in was] for to in got[q]])
            row = {"deal": k, "a": q[0], "b": q[1], "claimed": x["claimed"], "before": _r(right(h, own)),
                   "after": _r(np.mean([right(h, own, to) for to in got[q]])),
                   "after_dealt_answers": _r(np.mean([right(h, own, to) for to in dealt[q]])),
                   "misunderstood": [int(v) for v in np.flatnonzero(was != np.arange(n))],
                   "mended": _r((then == np.arange(n))[:, was != np.arange(n)].sum() / ROUNDS),
                   "spoilt": _r((then != np.arange(n))[:, was == np.arange(n)].sum() / ROUNDS)}
            f = f"end|{k}|{q[0]}|{q[1]}"
            if f in talks.files:
                e = talks[f].astype(int)

                def whole(to):
                    y = e.copy()
                    y[:, 2] = to[e[:, 2]]
                    return (y == t).all(1).mean()
                row["whole"] = {"before": _r((e == t).all(1).mean()), "after": _r(np.mean([whole(to) for to in got[q]])),
                                "after_dealt_answers": _r(np.mean([whole(to) for to in dealt[q]]))}
            res.append(row)
            store["to|" + "|".join(map(str, (k, *q)))] = np.array(got[q], dtype=np.uint8)
            store["dealt|" + "|".join(map(str, (k, *q)))] = np.array(dealt[q], dtype=np.uint8)
    sizes = {}
    for size in range(2, len(names) + 1):
        x = []
        for k in sorted({x["deal"] for x in rows}):
            heard = {(x["a"], x["b"]): z[f"messages|{k}|{x['a']}|{x['b']}"][:, 2].astype(int) for x in rows if x["deal"] == k}
            for g in itertools.combinations(range(len(names)), size):
                for q, to in rounds(heard, own, [names[i] for i in g], n, [k, 2, *g], many=2).items():
                    x += [(right(heard[q], own), right(heard[q], own, y)) for y in to]
        sizes[size] = {"before": _r(np.mean([y[0] for y in x])), "after": _r(np.mean([y[1] for y in x]))}
    C, W = [x for x in res if x["claimed"]], [x["whole"] for x in res if "whole" in x]
    wrong = sum(len(x["misunderstood"]) for x in C)

    def over(rows, *keys):
        return {c: _r(np.mean([x[c] for x in rows])) if rows else 0.0 for c in keys}
    result = {"rows": res, "rounds": ROUNDS, "models": len(names), "lists": len(res), "claimed": len(C),
              "verbs": {"all": over(res, "before", "after", "after_dealt_answers"),
                        "claimed": over(C, "before", "after", "after_dealt_answers")},
              "misunderstood": {"verbs": wrong, "mended": _r(sum(x["mended"] for x in C) / max(wrong, 1)),
                                "spoilt": _r(sum(x["spoilt"] for x in C)),
                                "lists_with_none": sum(not x["misunderstood"] for x in C)},
              "worse": _r(np.mean([x["after"] < x["before"] - 0.01 for x in C])) if C else 1.0,
              "whole": over(W, "before", "after", "after_dealt_answers"), "by_size_of_the_room": sizes}
    result["whole"]["gain"] = _r(result["whole"]["after"] - result["whole"]["before"])
    said = out.with_name(out.stem + "_said.npz")
    np.savez_compressed(said, **store)
    from styxx.prereg_ci import rescore
    rec = {"prereg": PREREG, "smoke": bool(a.older), "group": "set_aside" if a.older else "fresh", "seed": SEED,
           "goes_on_from_sha256": stamp, "said_sha256": hashlib.sha256(said.read_bytes()).hexdigest(),
           "locked_sha256": {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in LOCKED},
           "versions": {"python": platform.python_version(), "numpy": np.__version__},
           "seconds": round(time.time() - t0, 1), "result": result}
    if a.older:
        rec = {"note": "the older six models only, run before the seal; not a receipt",
               **{k: v for k, v in rec.items() if k != "prereg"}}
    else:
        s = rescore((REPO / PREREG).read_text(encoding="utf-8"), rec)
        if s["code"] is not None:
            print(f"run_room.py: the plan's table does not score this run: {s['code']} {s['detail']}", file=sys.stderr)
            return 2
        rec.update(verdict=s["verdict"], gates=s["gates"], gates_sha256=s["gates_sha256"])
    out.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=1))
    print(f"{rec['seconds']} s  verdict: {rec.get('verdict')}  gates {rec.get('gates')}  -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
