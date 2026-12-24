"""TELEPATHY v1, a model's own state for two words: the sender reads a phrase that holds two words, sends the
one state it formed, and the receiver takes that apart into the two words.

    python papers/mind-instrument/telepathy-v1/run_own.py           the sealed run -> receipt_own.json
    python papers/mind-instrument/telepathy-v1/run_own.py --smoke   made-up worlds, code check only

The several-words study sent the mean of two stored word states: the lab's arithmetic. Here nobody averages
the words. Each model was run on "a X and a Y together" and its like (`extract_pairs_own.py`), and the
message is made from ONE state of that pass, in one of two places:

  word    the last token of the second word. The model has just read Y; X is behind it.
  after   the last token of " together". Neither word is being read.

Before it sends, the sender turns that state into a point of its own word space, by one of three readings.
All use only its own states of its own ANCHOR words; no test word and no other model comes in.

  plain   take away the mean of its anchor words
  centre  take away the mean of its states for 576 pairs of anchor words
  fitted  a ridge map from its states for those 576 anchor pairs to the means of the two words' own states,
          its strength picked by leaving anchor words out

**Which of the six is used is not chosen by a person.** This runner scores all six on the ordered pairs among
the nine practice models, keeps the one with the most whole pairs right, and reads the gates with it on the
pairs among the six set-aside models. The receiver, its dictionary and its peel are the several-words
study's, unchanged. Everything is numpy, from committed arrays. Plan:
PREREG_telepathy_v1_own_2026_12_22.md.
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
    os.environ.setdefault(_v, "1")          # one thread per worker: the peel is many small solves

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(REPO))

import own_pairs as op              # noqa: E402
import run_blend as rb              # noqa: E402
import run_landmarks as rl          # noqa: E402
import run_nolist as nl             # noqa: E402

PREREG = "papers/mind-instrument/telepathy-v1/PREREG_telepathy_v1_own_2026_12_22.md"
FILES = {"word": HERE / "pairs_own_word.npz", "after": HERE / "pairs_own_after.npz"}
META = HERE / "extract_pairs_own_meta.json"
SOURCES, READINGS = ("word", "after"), ("plain", "centre", "fitted")
MENU = [f"{s}/{r}" for s in SOURCES for r in READINGS]
RIDGES = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)        # times the mean of the kernel's diagonal
FOLDS = 8
FOLD_SEED = 20270107
MIN_HELD, MIN_PRACTICE = 4, 7
_W = {}
_r = rb._r


def _norm(Z):
    return Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)


def fit_reading(S, T, pairs):
    """The `fitted` reading: kernel ridge from pair states S to points T. The strength is the one whose
    predictions point closest to T when anchor words are left out: for each fold of words, fit on the pairs
    that hold none of them and predict the pairs that hold one. Returns (states -> points, strength)."""
    ms, mt = S.mean(0), T.mean(0)
    X, Y = S - ms, T - mt
    K = X @ X.T
    scale = float(np.trace(K)) / len(K)
    w = np.unique(pairs)
    fold = dict(zip(np.random.default_rng(FOLD_SEED).permutation(w).tolist(), (np.arange(len(w)) % FOLDS).tolist()))
    f = np.array([[fold[int(i)] for i in p] for p in pairs])
    best = None
    for lam in RIDGES:
        tot = n = 0.0
        for g in range(FOLDS):
            out = (f == g).any(1)
            m = ~out
            P = K[np.ix_(out, m)] @ np.linalg.solve(K[np.ix_(m, m)] + lam * scale * np.eye(int(m.sum())), Y[m]) + mt
            tot += float((_norm(P) * _norm(T[out])).sum())
            n += int(out.sum())
        if best is None or tot / n > best[0]:
            best = (tot / n, lam)
    C = np.linalg.solve(K + best[1] * scale * np.eye(len(K)), Y)
    return (lambda Q: (Q - ms) @ X.T @ C + mt), best


def sender_points(Rm, own, anchors, cal, test):
    """Per menu entry the unit points one sender sends for the test pairs; and the lab's arithmetic (the mean
    of the two words' own unit states) and the second word alone, for comparison."""
    Rm = np.asarray(Rm, dtype=np.float64)
    mu = Rm[anchors].mean(0)
    U = rb.unit(Rm, np.arange(len(Rm)), mu)
    out, fits = {}, {}
    T = U[cal].mean(1)
    for s in SOURCES:
        C, Q = own[s][:len(cal)], own[s][len(cal):]
        out[f"{s}/plain"] = _norm(Q - mu)
        out[f"{s}/centre"] = _norm(Q - C.mean(0))
        f, (cos, lam) = fit_reading(C, T, cal)
        out[f"{s}/fitted"] = _norm(f(Q))
        fits[s] = {"ridge": lam, "left_out_cosine": _r(cos, 4)}
    out["arithmetic"] = _norm(U[test].mean(1))
    out["second_alone"] = U[test[:, 1]]
    cosines = {k: _r((out[k] * out["arithmetic"]).sum(1).mean(), 4) for k in MENU}
    return out, fits, cosines


def score(picks, coefs, sets):
    """One batch of two-word picks against the sent (first word, second word)."""
    P = np.asarray(picks)
    first, second = (P == sets[:, :1]).any(1), (P == sets[:, 1:]).any(1)
    whole = first & second
    heavy = P[np.arange(len(P)), np.abs(coefs).argmax(1)]
    return {"first": _r(first.mean(), 4), "second": _r(second.mean(), 4), "whole": _r(whole.mean(), 4),
            "recall": _r((first.mean() + second.mean()) / 2, 4),
            "heavier_is_second_when_whole": _r((heavy == sets[:, 1])[whole].mean(), 4) if whole.any() else None}


def pair_row(arg):
    """One ordered pair of models: every menu entry and the two comparisons, through the found dictionary (the
    true one for one model on both sides)."""
    a, b = arg
    w = _W
    anchors, words, sets = w["anchors"], w["words"], w["sets"]
    pi = np.arange(len(anchors)) if a == b else w["dict_of"](0, a, b)
    Rb = np.asarray(w["reps"][b], dtype=np.float64)
    mu = Rb[anchors].mean(0)
    Ab, Wb = rb.unit(Rb, anchors, mu), rb.unit(Rb, words, mu)
    back = rb.rebuilder(rl.profiles_split(w["reps"][a], anchors, words[:1])[0], Ab[pi])
    Ra = np.asarray(w["reps"][a], dtype=np.float64)
    Aa = rb.unit(Ra, anchors, Ra[anchors].mean(0))
    row = {"a": a, "b": b, "self": a == b, "xfam": rb.FAMILY[a] != rb.FAMILY[b],
           "held_a": a in w["held"], "held_b": b in w["held"], "read": {}}
    for key, Z in w["points"][a].items():
        M = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * Z @ Aa.T))              # the message: distances to its anchors
        picks, coefs = [], []
        for z in back(M):
            p = rb.peel(z, Wb, 2)
            picks.append(p)
            coefs.append(np.linalg.lstsq(Wb[p].T, z, rcond=None)[0])
        row["read"][key] = score(picks, np.asarray(coefs), sets)
        if key in MENU:                                                 # the same picks against other pairs' words
            row["read"][key]["first_of_another_pair"] = score(picks, np.asarray(coefs), np.roll(sets, 7, axis=0))["first"]
    return row


def cell(rows, key):
    if not rows:
        return None
    v = [r["read"][key] for r in rows]
    out = {"n_rows": len(v)}
    for k in ("first", "second", "whole", "recall"):
        out[k] = _r(np.mean([x[k] for x in v]))
        out[k + "_min"] = _r(min(x[k] for x in v), 4)
    h = [x["heavier_is_second_when_whole"] for x in v if x["heavier_is_second_when_whole"] is not None]
    out["heavier_is_second_when_whole"] = _r(np.mean(h)) if h else None
    if "first_of_another_pair" in v[0]:
        out["first_of_another_pair"] = _r(np.mean([x["first_of_another_pair"] for x in v]))
    return out


def summarise(rows):
    X = [r for r in rows if r["xfam"]]
    groups = {"practice": [r for r in X if not r["held_a"] and not r["held_b"]],
              "held_out": [r for r in X if r["held_a"] and r["held_b"]],
              "one_held_out": [r for r in X if r["held_a"] != r["held_b"]],
              "same_model_held_out": [r for r in rows if r["self"] and r["held_a"]],
              "same_model_practice": [r for r in rows if r["self"] and not r["held_a"]]}
    keys = MENU + ["arithmetic", "second_alone"]
    table = {g: {k: cell(rs, k) for k in keys} for g, rs in groups.items()}
    chosen = max(MENU, key=lambda k: table["practice"][k]["whole"])     # the first of equals, in the menu's order
    H = table["held_out"]
    gate = dict(H[chosen])
    gate["whole_over_arithmetic"] = _r(H[chosen]["whole"] / max(H["arithmetic"]["whole"], 1e-9))
    return {"chosen_on_practice_models": chosen, "held_out": gate, "same_model": table["same_model_held_out"][chosen],
            "table": table}


def load():
    """(the word world, own states per model, control block) from the committed arrays."""
    names, R, anchors, words, kinds, dict_of, stamp = nl.fresh_world(False)
    meta = json.loads(META.read_text(encoding="utf-8"))
    z = {s: np.load(p) for s, p in FILES.items()}
    have = [m for m in names if m in meta["models"]]
    own = {m: {s: op.unpack(z[s][f"{m}|q"], z[s][f"{m}|lo"], z[s][f"{m}|step"]) for s in SOURCES} for m in have}
    n = op.N_CAL + op.N_TEST
    ctrl = {"pairs_are_the_plans": int(meta["pairs_sha256"] == op.sha()), "models_present": have,
            "models_missing": [m for m in names if m not in have],
            "stored_words_read_again": int(all(meta["models"][m]["control_against_stored_words"]["ok"] for m in have)),
            "stored_words_lowest_cosine": min([meta["models"][m]["control_against_stored_words"]["min_cos"] for m in have],
                                              default=None),
            "shapes_ok": int(all(own[m][s].shape == (n, np.asarray(R[m]).shape[1]) for m in have for s in SOURCES))}
    stamp = dict(stamp)
    stamp.update({p.name: rl._sha(p) for p in [*FILES.values(), META]})
    return have, R, anchors, words, dict_of, own, ctrl, stamp


def made_up(seed=31):
    """Made-up models whose state for a phrase is a private linear mix of the two words and noise."""
    names, R, anchors, words, kinds, dict_of, _ = nl.fresh_world(True)
    r = np.random.default_rng(seed)
    allp = np.concatenate(op.pairs())
    own = {}
    for m in names:
        X = np.asarray(R[m])
        d = X.shape[1]
        P = {s: np.eye(d) + 0.3 * r.standard_normal((d, d)) / np.sqrt(d) for s in SOURCES}
        off = {s: 2.0 * r.standard_normal(d) for s in SOURCES}
        wt = {"word": (0.45, 1.0), "after": (0.7, 0.8)}
        own[m] = {s: (wt[s][0] * X[allp[:, 0]] + wt[s][1] * X[allp[:, 1]]) @ P[s] + off[s]
                  + 0.25 * r.standard_normal((len(allp), d)) for s in SOURCES}
    ctrl = {"pairs_are_the_plans": 1, "models_present": names, "models_missing": [], "stored_words_read_again": 1,
            "stored_words_lowest_cosine": 1.0, "shapes_ok": 1}
    return names, R, anchors, words, dict_of, own, ctrl, None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    t0 = time.time()
    out = Path(a.out) if a.out else HERE / ("receipt_own_smoke.json" if a.smoke else "receipt_own.json")
    if out.exists() and not a.smoke:
        print(f"run_own.py: {out} exists; a committed receipt is not rewritten. Pass --out.", file=sys.stderr)
        return 2
    names, R, anchors, words, dict_of, own, ctrl, stamp = made_up() if a.smoke else load()
    cal, test = op.pairs()
    if not (np.array_equal(anchors, op.anchors()) and np.array_equal(words, op.others())):
        raise SystemExit("run_own.py: the pairs' word positions are not the no-list study's")
    pos = {int(i): n for n, i in enumerate(words)}
    sets = np.array([[pos[int(x)], pos[int(y)]] for x, y in test])
    held = [m for m in names if m in (set(rb.held_out(names)) if a.smoke else set(rb.HELD))]
    ctrl["n_held_out"], ctrl["n_practice"] = len(held), len(names) - len(held)
    ok = (ctrl["pairs_are_the_plans"] and ctrl["stored_words_read_again"] and ctrl["shapes_ok"]
          and len(held) >= MIN_HELD and len(names) - len(held) >= MIN_PRACTICE)
    if ok:
        made = {m: sender_points(R[m], own[m], anchors, cal, test) for m in names}
        _W.update({"reps": R, "anchors": anchors, "words": words, "sets": sets, "dict_of": dict_of, "held": set(held),
                   "points": {m: v[0] for m, v in made.items()}})
        with Pool(a.procs) as pool:                                     # the workers are forked copies of _W
            rows = pool.map(pair_row, [(x, y) for x in names for y in names], chunksize=1)
        res = summarise(rows)
        res["senders"] = {m: {"fitted": v[1], "cosine_to_the_arithmetic_mean": v[2]} for m, v in made.items()}
        res["rows"] = rows
        t = res["table"]
        ctrl["arithmetic_same_model_whole_min"] = min(r["read"]["arithmetic"]["whole"] for r in rows if r["self"])
        ctrl["arithmetic_held_out_recall"] = t["held_out"]["arithmetic"]["recall"]
        ok = ctrl["arithmetic_same_model_whole_min"] >= 0.95 and ctrl["arithmetic_held_out_recall"] >= 0.7
    else:
        zero = {"first": 0.0, "whole": 0.0, "first_min": 0.0, "whole_over_arithmetic": 0.0}
        res = {"held_out": zero, "same_model": {"first": 0.0}, "note": "the inputs fail the control; nothing was scored"}
    ctrl["ok"] = int(ok)
    res["control"], res["held_out_models"] = ctrl, held

    from styxx.prereg_ci import rescore
    plan = (REPO / PREREG).read_text(encoding="utf-8")
    locked = ("run_own.py", "own_pairs.py", "extract_pairs_own.py", "extract_reps_clean.py", "fresh_words.py",
              "run_blend.py", "run_nolist.py", "run_interpreter.py", "run_forward.py", "telepathy_landmarks.py",
              "run_landmarks.py", "telepathy_search.py", "telepathy_lib.py", "run.py")
    receipt = {"prereg": PREREG, "smoke": bool(a.smoke), "seed": op.SEED, "arrays_sha256": stamp,
               "locked_sha256": {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in locked},
               "versions": {"python": platform.python_version(), "numpy": np.__version__},
               "seconds": round(time.time() - t0, 1), "result": res}
    sc = rescore(plan, receipt)
    if sc["code"] is not None:
        print(f"run_own.py: the plan's table does not score this run: {sc['code']} {sc['detail']}", file=sys.stderr)
        return 2
    receipt.update(verdict=sc["verdict"], gates=sc["gates"], gates_sha256=sc["gates_sha256"])
    out.write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(ctrl, indent=1))
    for g, t in res.get("table", {}).items():
        for k, c in t.items():
            print(f"{g:20s} {k:14s} first {c['first']:.3f}  second {c['second']:.3f}  whole {c['whole']:.3f}")
    print(f"\nchosen {res.get('chosen_on_practice_models')}  verdict: {sc['verdict']}  gates {sc['gates']}  -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
