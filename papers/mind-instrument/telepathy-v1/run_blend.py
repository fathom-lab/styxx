"""TELEPATHY v1, several words in one message: the sender blends words into one point, sends that point,
and the receiver takes it apart.

    python papers/mind-instrument/telepathy-v1/run_blend.py           the sealed run -> receipt_blend.json
    python papers/mind-instrument/telepathy-v1/run_blend.py --smoke   made-up worlds, code check only

Every earlier message was one word. Here the sender takes k words it holds (k = 1, 2, 3, 4, 6, 8), forms
the mean of their states in its own space, and sends that one point exactly as a word is sent: as its
distances to the sender's anchors. The point is not any word. The receiver, who is told k, rebuilds the
point in its own space and peels it: it picks the word of its own that lies nearest, fits the point as a
mix of the words picked so far, and picks again on what is left, k times.

  F  the fresh arrays: fifteen models, 288 shared anchors paired by the dictionaries the forward test's
     sealed run found, a vocabulary of the other 288 words. Six models were set aside by a seeded draw of
     families before the decoder was chosen; the gated rows are the pairs among those six.
  A  the August bank: five models, a seeded 196 of the 392 anchors shared and paired by the told-nothing
     search, a vocabulary of the other 266 concepts (the no-list study's bank world, unchanged).

numpy only, from committed arrays. Plan: PREREG_telepathy_v1_blend_2026_12_22.md.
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

import run_forward as rf            # noqa: E402
import run_interpreter as ri        # noqa: E402
import run_landmarks as rl          # noqa: E402
import run_nolist as nl             # noqa: E402
import telepathy_lib as lib         # noqa: E402

PREREG = "papers/mind-instrument/telepathy-v1/PREREG_telepathy_v1_blend_2026_12_22.md"
SEED = 20270103
CODE = {"F": 1, "A": 2}
KS = (1, 2, 3, 4, 6, 8)             # words in one message
T = 200                             # blends per pair and k
HELD_SEED = 20270102                # the draw that set five families aside, made before any practice
N_HELD_FAMILIES = 5
HELD = ("gemma-2-2b", "gpt2", "gpt2-large", "pythia-410m", "SmolLM2-1.7B", "TinyLlama-1.1B")
FAMILY = dict(nl.FAMILY)
_W = {}


def _r(x, nd=6):
    return None if x is None else round(float(x), nd)


def _init(w):
    _W.update(w)


def held_out(names):
    """The models set aside: a seeded draw of five of the families present, sorted by name."""
    fams = sorted({FAMILY[m] for m in names})
    p = np.random.default_rng(HELD_SEED).permutation(len(fams))
    chosen = {fams[i] for i in p[:N_HELD_FAMILIES]}
    return [m for m in names if FAMILY[m] in chosen]


def unit(Rm, idx, mu):
    X = np.asarray(Rm, dtype=np.float64)[idx] - mu
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)


def blend_messages(Rm, anchors, words, sets):
    """What the sender sends for each set of words: the distances from the mean of their unit states (made
    unit again) to its own anchors. One row per set. With one word per set this is the ordinary message."""
    mu = np.asarray(Rm, dtype=np.float64)[anchors].mean(0)
    A, Wd = unit(Rm, anchors, mu), unit(Rm, words, mu)
    Z = Wd[sets].mean(1)
    Z /= (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)
    return np.sqrt(np.maximum(0.0, 2.0 - 2.0 * Z @ A.T))


def rebuilder(DA, own_anchors_paired):
    """The receiver's way back from a message to a point of its own space (`run_interpreter.rebuild`'s
    arithmetic, as the no-list study's second decoder used it): the message is written as a mix of the
    sender's anchors, from the sender's anchor table, and the same mix is made of the receiver's own
    copies of those anchors. Returns a function message rows -> unit points."""
    G = ri._cos(DA)
    lam = ri.pick_ridge(G, own_anchors_paired)
    inv = np.linalg.inv(G + lam * np.eye(len(G)))

    def back(M):
        z = (inv @ ri._cos(M).T).T @ own_anchors_paired
        return z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-12)
    return back


def peel(z, Wb, k):
    """Take one rebuilt point apart into k of the receiver's words: pick the nearest word, fit the point as
    a mix of the words picked so far, pick again on what the fit leaves."""
    chosen = []
    res = z.copy()
    for _ in range(k):
        sc = Wb @ res
        sc[chosen] = -np.inf
        chosen.append(int(sc.argmax()))
        C = Wb[chosen]
        coef = np.linalg.lstsq(C.T, z, rcond=None)[0]
        res = z - coef @ C
    return chosen


def read_blends(sets, picks, kinds=None):
    """Readings of one batch: the share of sent words recovered, and how often the whole set is right."""
    rec = np.array([len(set(p) & set(s)) / len(s) for p, s in zip(picks, sets)])
    whole = np.array([set(p) == set(s) for p, s in zip(picks, sets)])
    out = {"recall": _r(rec.mean(), 4), "whole": _r(whole.mean(), 4)}
    if kinds is not None and sets.shape[1] == 2:
        kd = kinds[sets]
        same = (kd[:, 0] == kd[:, 1]) & (kd[:, 0] >= 0)
        out["n_same_kind"] = int(same.sum())
        out["recall_same_kind"] = _r(rec[same].mean(), 4) if same.any() else None
        out["recall_other"] = _r(rec[~same].mean(), 4)
    return out


def pair_row(arg):
    """One ordered pair: every k, T blends each, through the found dictionary (the true one for one model
    on both sides)."""
    arena, sp, a, b, idx = arg
    w = _W[arena]
    anchors, words = w["anchors_of"][sp], w["words_of"][sp]
    pi = np.arange(len(anchors)) if a == b else w["dict_of"](sp, a, b)
    Rb = np.asarray(w["reps"][b], dtype=np.float64)
    mu = Rb[anchors].mean(0)
    Ab, Wb = unit(Rb, anchors, mu), unit(Rb, words, mu)
    DA = rl.profiles_split(w["reps"][a], anchors, words[:1])[0]
    MB = rl.profiles_split(w["reps"][b], anchors, words)[1]
    back = rebuilder(DA, Ab[pi])
    n = len(words)
    row = {"arena": arena, "split": sp, "a": a, "b": b, "self": a == b, "xfam": FAMILY[a] != FAMILY[b],
           "held_a": a in w["held"], "held_b": b in w["held"], "n_words": int(n),
           "dictionary_right": _r((pi == np.arange(len(pi))).mean(), 4), "k": {}}
    # every word alone, in order: the ordinary one-word message, read by the nearest word to the rebuilt point
    M1 = blend_messages(w["reps"][a], anchors, words, np.arange(n)[:, None])
    row["name_every_word"] = _r(((back(M1) @ Wb.T).argmax(1) == np.arange(n)).mean(), 4)
    for k in KS:
        rng = np.random.default_rng([SEED, CODE[arena], sp, idx, k])
        sets = np.stack([rng.permutation(n)[:k] for _ in range(T)])
        M = blend_messages(w["reps"][a], anchors, words, sets)
        z = back(M)
        r = read_blends(sets, [peel(zz, Wb, k) for zz in z], w["kinds"])
        # two plainer decoders beside it: the k nearest words to the rebuilt point, and June's top k
        r["recall_nearest"] = _r(np.mean([len(set(p) & set(s)) / k for p, s in
                                          zip(np.argsort(-(z @ Wb.T), axis=1)[:, :k], sets)]), 4)
        S = lib.decode_scores(M, MB, pi)
        r["recall_june"] = _r(np.mean([len(set(p) & set(s)) / k for p, s in
                                       zip(np.argsort(-S, axis=1)[:, :k], sets)]), 4)
        row["k"][str(k)] = r
    return row


def summarise(rows, n_words):
    def cell(rs):
        if not rs:
            return None
        out = {"n_rows": len(rs), "name_every_word": _r(np.mean([r["name_every_word"] for r in rs]))}
        for k in KS:
            v = [r["k"][str(k)] for r in rs]
            out[f"k{k}"] = {"recall": _r(np.mean([x["recall"] for x in v])), "whole": _r(np.mean([x["whole"] for x in v])),
                            "recall_min": _r(min(x["recall"] for x in v), 4),
                            "recall_nearest": _r(np.mean([x["recall_nearest"] for x in v])),
                            "recall_june": _r(np.mean([x["recall_june"] for x in v])), "chance": _r(k / n_words)}
            if v[0].get("recall_other") is not None:
                sk = [x["recall_same_kind"] for x in v if x.get("recall_same_kind") is not None]
                out[f"k{k}"]["recall_same_kind"] = _r(np.mean(sk)) if sk else None
                out[f"k{k}"]["recall_other"] = _r(np.mean([x["recall_other"] for x in v]))
        ok = [k for k in KS if out[f"k{k}"]["recall"] >= 0.5]
        out["most_words_in_one_message_at_recall_half"] = int(max(ok)) if ok else 0
        return out
    X = [r for r in rows if r["xfam"]]
    return {"held_out": cell([r for r in X if r["held_a"] and r["held_b"]]),
            "one_held_out": cell([r for r in X if r["held_a"] != r["held_b"]]),
            "practice": cell([r for r in X if not r["held_a"] and not r["held_b"]]),
            "all_cross_family": cell(X), "same_model": cell([r for r in rows if r["self"]])}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    t0 = time.time()

    names, R, anchors, words, kinds, dict_of, stamp = nl.fresh_world(a.smoke)
    held = held_out(names)
    if not a.smoke and tuple(held) != HELD:
        raise SystemExit(f"run_blend.py: the seeded draw gives {held}, not the set-aside models the plan names")
    F = {"reps": R, "anchors_of": [anchors], "words_of": [words], "kinds": kinds, "dict_of": dict_of, "held": set(held)}
    jobs = [("F", 0, x, y, i * len(names) + j) for i, x in enumerate(names) for j, y in enumerate(names)]

    A = nl.bank_world(a.smoke)
    nl._init({"A": A})
    minds = list(rl.A_MINDS)
    sj = [(sp, x, y, i, j) for sp in range(len(A["anchors_of"])) for i, x in enumerate(minds)
          for j, y in enumerate(minds) if x != y]
    with Pool(a.procs, initializer=nl._init, initargs=({"A": A},)) as pool:
        D = dict(pool.map(nl.bank_search, sj, chunksize=1))
    Aw = {"reps": A["reps"], "anchors_of": A["anchors_of"], "words_of": A["words_of"], "kinds": None,
          "dict_of": lambda sp, x, y: D[(sp, x, y)], "held": set()}
    jobs += [("A", sp, x, y, i * len(minds) + j) for sp in range(len(A["anchors_of"]))
             for i, x in enumerate(minds) for j, y in enumerate(minds)]

    _init({"F": F, "A": Aw})                     # set before the pool starts: the workers are forked copies
    with Pool(a.procs) as pool:
        rows = pool.map(pair_row, jobs, chunksize=1)

    res = {"F": summarise([r for r in rows if r["arena"] == "F"], len(words)),
           "A": summarise([r for r in rows if r["arena"] == "A"], len(A["words_of"][0])),
           "held_out_models": held}
    # controls: one model on both sides names every word; and, on the real arrays, the one-word message read
    # this way gives back the no-list study's committed reading for every cross-family pair
    selfs = [r["name_every_word"] for r in rows if r["self"]]
    ctrl = {"same_model_names_every_word_min": _r(min(selfs), 4), "n_same_model": len(selfs)}
    ok = min(selfs) >= 0.99
    if not a.smoke:
        ref = json.loads((HERE / "receipt_nolist.json").read_text(encoding="utf-8"))["result"]["detail"]["F"]["pairs"]
        ref = {(p["a"], p["b"]): p["name_top1_rebuild"] for p in ref}
        diffs = [abs(r["name_every_word"] - ref[(r["a"], r["b"])]) for r in rows if r["arena"] == "F" and not r["self"]]
        ctrl["one_word_messages_match_the_no_list_receipt_largest_difference"] = _r(max(diffs), 4)
        ctrl["n_pairs_matched"] = len(diffs)
        ok = ok and max(diffs) <= 1e-4
    ctrl["ok"] = int(ok)
    res["control"] = ctrl
    res["rows"] = rows

    from styxx.prereg_ci import rescore
    plan = (REPO / PREREG).read_text(encoding="utf-8")
    locked = ("run_blend.py", "run_nolist.py", "run_interpreter.py", "run_forward.py", "telepathy_landmarks.py",
              "run_landmarks.py", "telepathy_search.py", "telepathy_lib.py", "run.py")
    if not a.smoke:
        stamp = dict(stamp)
        stamp.update({f: rl._sha(rl.DW / f) for f in rl.A_FILES.values()})
        stamp["receipt_nolist.json"] = rl._sha(HERE / "receipt_nolist.json")
    receipt = {"prereg": PREREG, "smoke": bool(a.smoke), "seed": SEED, "arrays_sha256": stamp,
               "locked_sha256": {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in locked},
               "versions": {"python": platform.python_version(), "numpy": np.__version__},
               "seconds": round(time.time() - t0, 1), "result": res}
    sc = rescore(plan, receipt)
    if sc["code"] is not None:
        print(f"run_blend.py: the plan's table does not score this run: {sc['code']} {sc['detail']}", file=sys.stderr)
        return 2
    receipt.update(verdict=sc["verdict"], gates=sc["gates"], gates_sha256=sc["gates_sha256"])
    out = Path(a.out) if a.out else HERE / ("receipt_blend_smoke.json" if a.smoke else "receipt_blend.json")
    if out.exists() and not a.smoke:
        print(f"run_blend.py: {out} exists; a committed receipt is not rewritten. Pass --out.", file=sys.stderr)
        return 2
    out.write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("control", "held_out_models")}, indent=1))
    for arena in ("F", "A"):
        for grp, c in res[arena].items():
            if c:
                print(arena, grp, c["n_rows"], {f"k{k}": (c[f"k{k}"]["recall"], c[f"k{k}"]["whole"]) for k in KS})
    print(f"\nverdict: {sc['verdict']}  gates {sc['gates']}  -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
