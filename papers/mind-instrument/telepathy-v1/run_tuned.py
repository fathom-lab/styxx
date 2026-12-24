"""TELEPATHY v1, the tuned receiver: messages of several words, taken apart by a receiver that measured its
own error in the handshake, works out by itself how many words were sent, and can listen to several senders.

    python papers/mind-instrument/telepathy-v1/run_tuned.py           the sealed run -> receipt_tuned.json
    python papers/mind-instrument/telepathy-v1/run_tuned.py --smoke   made-up worlds, code check only

The messages are the several-words study's: the mean of k word states of the sender, sent as distances to
its anchors (the lab's arithmetic on stored states; no model is run). The dictionaries, anchors, vocabularies
and set-aside models are that study's too. What is new is the receiver (`telepathy_tuned.py`):

  told      it is told k, as before, and names k words. Read beside the earlier receiver on the same messages.
  untold    it is told nothing. It decides how many words there are (1 to 8) by a rule it learned from
            practice messages it made for itself out of the handshake.
  chorus    several senders of different families send the same words, each in its own terms, and the
            receiver adds what it hears.

  F  fresh arrays, fifteen models, 288 words beyond 288 shared anchors.
  A  the August bank, five models, 266 concepts beyond 196 shared anchors. The tuned receiver was built
     without ever being tried on it.

numpy only, from committed arrays. Plan: PREREG_telepathy_v1_tuned_2026_12_22.md.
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
    os.environ.setdefault(_v, "1")          # one thread per worker: many small solves

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(REPO))

import run_blend as rb              # noqa: E402
import run_interpreter as ri        # noqa: E402
import run_landmarks as rl          # noqa: E402
import run_nolist as nl             # noqa: E402
import telepathy_tuned as tt        # noqa: E402

PREREG = "papers/mind-instrument/telepathy-v1/PREREG_telepathy_v1_tuned_2026_12_22.md"
SEED = 20270108
CODE = {"F": 1, "A": 2, "chorus": 3}
KS = {"F": (1, 2, 3, 4, 5, 6, 8), "A": (1, 2, 3, 4), "chorus": (1, 2, 3, 4, 5, 6, 8, 12)}
T = 100                             # messages per row and k
UNTOLD = (1, 2, 3, 4)               # the lengths the untold gates average over
FAMILY = rb.FAMILY
_W = {}
_r = rb._r


def draw(arena, sp, idx, k, n):
    rng = np.random.default_rng([SEED, CODE[arena], sp, idx, k])
    return np.stack([rng.permutation(n)[:k] for _ in range(T)])


def receiver(w, sp, a, b):
    """The tuned receiver of b for a, and the unit arrays it was made from."""
    anchors, words = w["anchors_of"][sp], w["words_of"][sp]
    pi = np.arange(len(anchors)) if a == b else w["dict_of"](sp, a, b)
    Rb = np.asarray(w["reps"][b], dtype=np.float64)
    mu = Rb[anchors].mean(0)
    own, voc = rb.unit(Rb, anchors, mu), rb.unit(Rb, words, mu)
    DA = rl.profiles_split(w["reps"][a], anchors, words[:1])[0]
    return tt.tune(ri._cos(DA), own, voc, pi), DA, own[pi], voc


def read(paths, sets, beta):
    """Readings of one batch of messages of one length k from their paths of best sets."""
    k = sets.shape[1]
    told = np.array([len(set(p[0][k - 1]) & set(s)) for p, s in zip(paths, sets)])
    out = {"recall": _r(told.mean() / k, 4), "whole": _r((told == k).mean(), 4)}
    if k <= tt.KMAX:
        n = np.array([tt.count(p[1][:tt.KMAX], beta) for p in paths])
        hit = np.array([len(set(p[0][m - 1]) & set(s)) for p, s, m in zip(paths, sets, n)])
        out.update(count_right=_r((n == k).mean(), 4), untold_whole=_r(((n == k) & (hit == k)).mean(), 4),
                   untold_f1=_r((2 * hit / (n + k)).mean(), 4), mean_count=_r(n.mean(), 3))
    return out


def pair_row(arg):
    arena, sp, a, b, idx = arg
    w = _W[arena]
    anchors, words = w["anchors_of"][sp], w["words_of"][sp]
    t, DA, paired, voc = receiver(w, sp, a, b)
    beta, practice = tt.count_rule([t], np.random.default_rng([SEED, 9, CODE[arena], sp, idx]))
    old = rb.rebuilder(DA, paired)
    n = len(words)
    every = np.arange(n)[:, None]
    M1 = rb.blend_messages(w["reps"][a], anchors, words, every)
    z1, W, G = tt.hear([t], [ri._cos(M1)])
    row = {"arena": arena, "split": sp, "a": a, "b": b, "self": a == b, "xfam": FAMILY[a] != FAMILY[b],
           "held_a": a in w["held"], "held_b": b in w["held"], "beta": _r(beta, 3), "practice_count": _r(practice, 3),
           "name_every_word": _r(((z1 @ W.T).argmax(1) == every[:, 0]).mean(), 4),
           "name_every_word_earlier": _r(((old(M1) @ voc.T).argmax(1) == every[:, 0]).mean(), 4), "k": {}}
    for k in KS[arena]:
        sets = draw(arena, sp, idx, k, n)
        M = rb.blend_messages(w["reps"][a], anchors, words, sets)
        z = tt.hear([t], [ri._cos(M)])[0]
        r = read([tt.path(x, W, G, max(k, tt.KMAX)) for x in z], sets, beta)
        e = rb.read_blends(sets, [rb.peel(x, voc, k) for x in old(M)])
        r["recall_earlier"], r["whole_earlier"] = e["recall"], e["whole"]
        row["k"][str(k)] = r
    return row


def chorus_row(arg):
    """One receiver and several senders of the same words, one per family, none of the receiver's."""
    group, b, senders, idx = arg
    w = _W["F"]
    anchors, words = w["anchors_of"][0], w["words_of"][0]
    ts = [receiver(w, 0, a, b)[0] for a in senders]
    beta, practice = tt.count_rule(ts, np.random.default_rng([SEED, 9, CODE["chorus"], len(senders), idx]))
    row = {"group": group, "b": b, "senders": list(senders), "beta": _r(beta, 3), "practice_count": _r(practice, 3), "k": {}}
    for k in KS["chorus"]:
        sets = draw("chorus", 0, idx, k, len(words))
        z, W, G = tt.hear(ts, [ri._cos(rb.blend_messages(w["reps"][a], anchors, words, sets)) for a in senders])
        row["k"][str(k)] = read([tt.path(x, W, G, max(k, tt.KMAX)) for x in z], sets, beta)
    return row


def chorus_jobs(names, held):
    """For each receiver: a chorus of the set-aside models (gated, set-aside receivers only), and one of all."""
    def one_per_family(pool, b):
        out, seen = [], {FAMILY[b]}
        for a in pool:
            if FAMILY[a] not in seen:
                seen.add(FAMILY[a])
                out.append(a)
        return out
    jobs = [("held_out", b, one_per_family([m for m in names if m in held], b), i)
            for i, b in enumerate(names) if b in held]
    return jobs + [("everyone", b, one_per_family(names, b), i) for i, b in enumerate(names)]


def cell(rows, ks, singles=True):
    if not rows:
        return None
    out = {"n_rows": len(rows)}
    if singles:
        for f in ("name_every_word", "name_every_word_earlier"):
            out[f] = _r(np.mean([r[f] for r in rows]))
    for k in ks:
        v = [r["k"][str(k)] for r in rows]
        out[f"k{k}"] = {f: _r(np.mean([x[f] for x in v])) for f in v[0]}
        out[f"k{k}"]["recall_min"] = _r(min(x["recall"] for x in v), 4)
        if singles:
            out[f"k{k}"]["gain_over_earlier"] = _r(np.mean([x["recall"] - x["recall_earlier"] for x in v]))
    out["untold"] = {f: _r(np.mean([r["k"][str(k)][f] for r in rows for k in UNTOLD]))
                     for f in ("count_right", "untold_whole", "untold_f1")}
    ok = [k for k in ks if out[f"k{k}"]["recall"] >= 0.5]
    out["most_words_told_at_recall_half"] = int(max(ok)) if ok else 0
    return out


def summarise(rows, chorus):
    out = {}
    for arena in ("F", "A"):
        R = [r for r in rows if r["arena"] == arena]
        X = [r for r in R if r["xfam"]]
        groups = {"all_cross_family": X, "same_model": [r for r in R if r["self"]]}
        if arena == "F":
            groups.update(held_out=[r for r in X if r["held_a"] and r["held_b"]],
                          one_held_out=[r for r in X if r["held_a"] != r["held_b"]],
                          practice=[r for r in X if not r["held_a"] and not r["held_b"]])
        out[arena] = {g: cell(v, KS[arena]) for g, v in groups.items()}
    out["chorus"] = {g: cell([c for c in chorus if c["group"] == g], KS["chorus"], singles=False)
                     for g in ("held_out", "everyone")}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    t0 = time.time()
    out = Path(a.out) if a.out else HERE / ("receipt_tuned_smoke.json" if a.smoke else "receipt_tuned.json")
    if out.exists() and not a.smoke:
        print(f"run_tuned.py: {out} exists; a committed receipt is not rewritten. Pass --out.", file=sys.stderr)
        return 2
    if a.smoke:
        global T
        T = 10

    names, R, anchors, words, kinds, dict_of, stamp = nl.fresh_world(a.smoke)
    held = rb.held_out(names)
    if not a.smoke and tuple(held) != rb.HELD:
        raise SystemExit("run_tuned.py: the set-aside models are not the several-words study's")
    F = {"reps": R, "anchors_of": [anchors], "words_of": [words], "dict_of": dict_of, "held": set(held)}
    jobs = [("F", 0, x, y, i * len(names) + j) for i, x in enumerate(names) for j, y in enumerate(names)]

    A = nl.bank_world(a.smoke)
    minds = list(rl.A_MINDS)
    sj = [(sp, x, y, i, j) for sp in range(len(A["anchors_of"])) for i, x in enumerate(minds)
          for j, y in enumerate(minds) if x != y]
    with Pool(a.procs, initializer=nl._init, initargs=({"A": A},)) as pool:
        D = dict(pool.map(nl.bank_search, sj, chunksize=1))
    Aw = {"reps": A["reps"], "anchors_of": A["anchors_of"], "words_of": A["words_of"],
          "dict_of": lambda sp, x, y: D[(sp, x, y)], "held": set()}
    jobs += [("A", sp, x, y, i * len(minds) + j) for sp in range(len(A["anchors_of"]))
             for i, x in enumerate(minds) for j, y in enumerate(minds)]

    _W.update({"F": F, "A": Aw})                 # set before the pool starts: the workers are forked copies
    with Pool(a.procs) as pool:
        rows = pool.map(pair_row, jobs, chunksize=1)
        chorus = pool.map(chorus_row, chorus_jobs(names, set(held)), chunksize=1)

    res = summarise(rows, chorus)
    res["held_out_models"] = held
    selfs = [r["k"]["4"]["recall"] for r in rows if r["self"] and r["arena"] == "F"]
    ctrl = {"same_model_four_words_min": _r(min(selfs), 4)}
    ok = min(selfs) >= 0.95
    if not a.smoke:                              # the same world and the same earlier receiver as the sealed run
        ref = json.loads((HERE / "receipt_blend.json").read_text(encoding="utf-8"))["result"]["rows"]
        ref = {(r["arena"], r["split"], r["a"], r["b"]): r["name_every_word"] for r in ref}
        diff = [abs(r["name_every_word_earlier"] - ref[(r["arena"], r["split"], r["a"], r["b"])]) for r in rows]
        ctrl["earlier_receiver_matches_its_receipt_largest_difference"] = _r(max(diff), 4)
        ctrl["n_rows_matched"] = len(diff)
        ok = ok and max(diff) <= 1e-4
    ctrl["ok"] = int(ok)
    res["control"], res["rows"], res["chorus_rows"] = ctrl, rows, chorus

    from styxx.prereg_ci import rescore
    plan = (REPO / PREREG).read_text(encoding="utf-8")
    locked = ("run_tuned.py", "telepathy_tuned.py", "run_blend.py", "run_nolist.py", "run_interpreter.py",
              "run_forward.py", "telepathy_landmarks.py", "run_landmarks.py", "telepathy_search.py",
              "telepathy_lib.py", "run.py")
    if not a.smoke:
        stamp = dict(stamp)
        stamp.update({f: rl._sha(rl.DW / f) for f in rl.A_FILES.values()})
        stamp["receipt_blend.json"] = rl._sha(HERE / "receipt_blend.json")
    receipt = {"prereg": PREREG, "smoke": bool(a.smoke), "seed": SEED, "arrays_sha256": stamp,
               "locked_sha256": {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in locked},
               "versions": {"python": platform.python_version(), "numpy": np.__version__},
               "seconds": round(time.time() - t0, 1), "result": res}
    sc = rescore(plan, receipt)
    if sc["code"] is not None:
        print(f"run_tuned.py: the plan's table does not score this run: {sc['code']} {sc['detail']}", file=sys.stderr)
        return 2
    receipt.update(verdict=sc["verdict"], gates=sc["gates"], gates_sha256=sc["gates_sha256"])
    out.write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(ctrl, indent=1))
    for arena in ("F", "A", "chorus"):
        for g, c in res[arena].items():
            if c:
                print(arena, g, c["n_rows"], {k: v["recall"] for k, v in c.items() if k[0] == "k"}, c["untold"])
    print(f"\nverdict: {sc['verdict']}  gates {sc['gates']}  -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
