"""TELEPATHY v1, new sentences and scenes: the words-first receiver on sentences no model had been read on for this work,
and on longer ones with three nouns.

    python papers/mind-instrument/telepathy-v1/run_scenes.py           the sealed run -> receipt_scenes.json
    python papers/mind-instrument/telepathy-v1/run_scenes.py --smoke   real words, made-up sentences, code check only

The sentences are `scene_set.py`, read by `extract_scenes.py`. The words the models swap first are the vocabulary study's
(`vocab_<model>.npz`), and the shared tellings for the two-noun sentences are the sentence study's
(`sentence_shared.npz`). Two nouns are read by `telepathy_swap.py` through `run_swap.py`, both unchanged; three nouns by
`telepathy_scene.py`. Dictionaries of anchors are found here from two tables of distances in hidden orders, as there.

The gates are read on the six models that were new in the sentence study. The older six are read too and gate nothing.
Nothing is chosen here: one receiver, one setting.

Everything is numpy, from committed arrays. Plan: PREREG_telepathy_v1_scenes_2026_12_25.md.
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
import run_sentence as rs           # noqa: E402
import run_swap as rw               # noqa: E402
import run_vocab as rv              # noqa: E402
import scene_set as sc              # noqa: E402
import sentence_set as ss           # noqa: E402
import telepathy_phrase as tp       # noqa: E402
import telepathy_scene as tc        # noqa: E402
import telepathy_vocab as tv        # noqa: E402
import vocab_set as vs              # noqa: E402

PREREG = "papers/mind-instrument/telepathy-v1/PREREG_telepathy_v1_scenes_2026_12_25.md"
SEED = 20270201
GROUPS = rv.GROUPS
MIN_FRESH = 5
FILES = [HERE / f for f in ("scene_shared.npz", "scene_test.npz", "extract_scenes_meta.json")]
LOCKED = ("run_scenes.py", "telepathy_scene.py", "scene_set.py", "extract_scenes.py", *rw.LOCKED)
_W = {}
_r = rv._r


def in_vocabulary(rows, slots):
    """Rows of `scene_set` nouns as positions among the 5,175 words that are not anchors."""
    at = {int(p): i for i, p in enumerate(vs.others())}
    pos = np.array([at[int(p)] for p in sc.noun_positions()])
    out = rows.copy()
    out[:, :slots] = pos[rows[:, :slots]]
    return out


def marks(got, sent):
    return {k: _r(v) for k, v in tc.marks(got, sent).items()}


def said(got, lab):
    out = got.copy()
    out[:, :tc.SLOTS] = lab[got[:, :tc.SLOTS]]
    return out


def fit(a, scenes=None, words=None):
    """What a receiver learns of sender a's scenes, by default in the sender's own words, in the order of its list."""
    w = _W
    if words is None:
        N = w["near"][a]
        words = (tv.products(N[vs.anchors()][:rw.N_NOUNS, :rw.N_NOUNS]),
                 tv.products(N[w["others"]][w["list"][a]][:, :rw.N_NOUNS]))
    return tc.learn(w["scene"][a]["table"], *words, w["shared_scenes"] if scenes is None else scenes, len(ss.VERBS))


def sender_row(a):
    """Every reading of sender a's scenes."""
    w, I = _W, np.arange(len(vs.anchors()))
    q, t, z = w["list"][a], w["test_scenes"], w["scene"][a]
    m = fit(a)
    got = {"mean": tc.read([m], [z["mean"]]), "one": tc.read([m], [z["one"]], opening=0)}
    r = np.random.default_rng([SEED, 5, w["names"].index(a)])
    bad = w["shared_scenes"].copy()
    bad[:, :tc.SLOTS] = bad[r.permutation(len(bad)), :tc.SLOTS]
    wrong = tc.read([fit(a, bad)], [z["mean"]])
    row = {"a": a, "group": w["group"][a], "explained_left_out": _r(m["explained_left_out"]),
           "own_names": {k: marks(said(g, q), t) for k, g in got.items()}, "pairs": []}
    for b in w["names"]:
        if (a, b) not in w["dict"]:
            continue
        pi = w["dict"][(a, b)]
        lab = rw.names(a, b, pi).argmax(1)
        N, A = w["near"][b], vs.anchors()[pi[:rw.N_NOUNS]]
        own = fit(a, words=(tv.products(N[A][:, pi[:rw.N_NOUNS]]), tv.products(N[w["others"]][:, pi[:rw.N_NOUNS]])))
        row["pairs"].append({"b": b, "names_right": _r((lab == q).mean()),
                             **{k: marks(said(g, lab), t) for k, g in got.items()},
                             "wrong_scenes": marks(said(wrong, lab), t),
                             "spelling": marks(said(got["mean"], rw.names(a, b, I, near=w["letters"]).argmax(1)), t),
                             "without_the_swap": marks(tc.read([own], [z["mean"]]), t)})
    return row


def chorus_row(arg):
    b, senders = arg
    models, orders = [], []
    for a in senders:
        models.append(fit(a))
        orders.append(rw.names(a, b, _W["dict"][(a, b)]).argmax(0))
    got = tc.read(models, [_W["scene"][a]["mean"] for a in senders], orders=orders)
    return {"b": b, "group": _W["group"][b], "senders": senders, "read": marks(got, _W["test_scenes"])}


def mean_of(cells):
    return {"n_rows": len(cells), **{k: _r(np.mean([c[k] for c in cells]), 6) for k in cells[0]},
            "whole_min": _r(min(c["whole"] for c in cells))} if cells else None


def _embed(arg):
    kind, a = arg
    s = _W["sent"][a][kind]
    out = {"table": tp.embed(s["table"], s["table"][:1], rs.RANK)[0]}
    for k in ("mean", "one"):
        out[k] = tp.embed(s["table"], s[k], rs.RANK)[1]
    return out


def load():
    group, near, wl, others, ctrl, stamp = rv.load()[1:]
    meta = json.loads(FILES[2].read_text(encoding="utf-8"))
    names_ = [m for m in group if m in meta["models"]]
    sent = {}

    def of(z, key):
        return op.unpack(z[f"{key}|q"], z[f"{key}|lo"], z[f"{key}|step"])
    with np.load(rs.FILES["shared"]) as old, np.load(FILES[0]) as s, np.load(FILES[1]) as t:
        for m in names_:
            O, S = of(old, m), of(s, m)
            sent[m] = {"events": {"table": tp.distances(O, O), "mean": tp.distances(of(t, f"new|{m}"), O),
                                  "one": tp.distances(of(t, f"new_one|{m}"), O)},
                       "scenes": {"table": tp.distances(S, S), "mean": tp.distances(of(t, f"scene|{m}"), S),
                                  "one": tp.distances(of(t, f"scene_one|{m}"), S)}}
    ctrl.update(set_is_the_plans=int(ctrl["set_is_the_plans"] and meta["set_sha256"] == sc.sha()
                                     and bool((vs.anchors()[:rw.N_NOUNS] == ss.shared_nouns()).all())),
                models_present=names_, models_missing=[m for m in group if m not in names_],
                read_again_as_before=int(all(v["control_against_the_sentence_study"]["ok"] for v in meta["models"].values())))
    stamp.update({p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (rs.FILES["shared"], *FILES)})
    return names_, {m: group[m] for m in names_}, near, wl, others, sent, ctrl, stamp


def made_up(seed=61, d=300):
    """The older six models' real words, and sentences that are a private linear mix of their nouns, verb and wording."""
    group, near, wl, others, ctrl, _ = rv.load()[1:]
    names_ = [m for m in group if group[m] != "fresh"]
    r = np.random.default_rng(seed)
    ev, (s, t) = in_vocabulary(ss.tellings(sc.events()), 2), sc.scenes()
    t, old, sent = in_vocabulary(t, tc.SLOTS), rs.tables()[0], {}
    for m in names_:
        G = tv.products(near[m][vs.anchors()][:rw.N_NOUNS, :rw.N_NOUNS])
        w, V = np.linalg.eigh(G)
        k = w > 1e-6 * w.max()
        X = tv.products(near[m][others][:, :rw.N_NOUNS]) @ V[:, k] / np.sqrt(w[k])
        A = r.standard_normal((3, k.sum(), d))
        own, words = V[:, k] * np.sqrt(w[k]), X
        B, U, O = 0.5 * r.standard_normal((len(ss.VERBS), d)), 0.5 * r.standard_normal((2, d)), 0.3 * r.standard_normal((4, d))

        def tell(H, x, noise):
            f, l = rs.ts._named(x)
            return H[f] @ A[0] + H[l] @ A[1] + B[x[:, 2]] + U[x[:, 3]] + noise * r.standard_normal((len(x), d))

        def scene(H, x, noise, mean=False):
            y = sum(H[x[:, j]] @ A[j] for j in range(3)) + B[x[:, 3]] + (O.mean(0) if mean else O[x[:, 4]])
            return y + noise * r.standard_normal((len(x), d))
        D, S = tell(own, old, 0.4), scene(own, s, 0.8)
        sent[m] = {"events": {"table": tp.distances(D, D), "mean": tp.distances(tell(words, ev, 0.4), D),
                              "one": tp.distances(tell(words, ev, 0.8), D)},
                   "scenes": {"table": tp.distances(S, S), "mean": tp.distances(scene(words, t, 0.4, True), S),
                              "one": tp.distances(scene(words, t, 0.8), S)}}
    ctrl["read_again_as_before"] = 1
    return names_, {m: group[m] for m in names_}, near, wl, others, sent, ctrl, None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    t0 = time.time()
    out = Path(a.out) if a.out else HERE / ("receipt_scenes_smoke.json" if a.smoke else "receipt_scenes.json")
    if out.exists() and not a.smoke:
        print(f"run_scenes.py: {out} exists; a committed receipt is not rewritten. Pass --out.", file=sys.stderr)
        return 2
    names_, group, near, wl, others, sent, ctrl, stamp = made_up() if a.smoke else load()
    n = {g: sum(v == g for v in group.values()) for g in GROUPS}
    ctrl.update({f"n_{g}": v for g, v in n.items()})
    ok = bool(ctrl["set_is_the_plans"] and ctrl["together_against_alone"] and ctrl["against_stored_words"]
              and ctrl["shapes_ok"] and ctrl["read_again_as_before"] and (a.smoke or n["fresh"] >= MIN_FRESH))
    zero = {"whole": 0.0, "whole_min": 0.0}
    res = {"new": {"fresh": zero, "chorus": {"fresh": zero}, "above_no_swap": 0.0},
           "scenes": {"fresh": zero, "chorus": {"fresh": zero}, "above_spelling": 0.0}, "note": "the inputs fail the control"}
    if ok:
        shared, test = sc.scenes()
        world = {"near": near, "group": group, "others": others, "names": names_, "sent": sent, "letters": rv.letters(wl),
                 "list": {m: np.random.default_rng([SEED, 1, i]).permutation(len(others)) for i, m in enumerate(names_)}}
        _W.update(world, shared_scenes=shared, test_scenes=in_vocabulary(test, tc.SLOTS))
        rv._W.update(near=near, others=others, group=group)
        pairs = [(x, y) for x in names_ for y in names_
                 if x != y and group[x] == group[y] and rv.FAMILY[x] != rv.FAMILY[y]]
        with Pool(a.procs) as pool:                         # the workers are forked copies of _W
            got = pool.map(rv._search, [(x, y, s, i) for i, (x, y) in enumerate(pairs) for s in range(3)], chunksize=1)
            placed = pool.map(_embed, [(k, m) for k in ("events", "scenes") for m in names_], chunksize=1)
        _W["dict"] = {p: np.concatenate([got[3 * i + s] + rv.NB * s for s in range(3)]) for i, p in enumerate(pairs)}
        _W["scene"] = dict(zip(names_, placed[len(names_):]))
        rw._W.update(world, dict=_W["dict"], place=dict(zip(names_, placed)), shared=rs.tables()[0],
                     test=in_vocabulary(ss.tellings(sc.events()), 2))
        _W.pop("sent"), rw._W.pop("sent")
        jobs = rv.chorus_jobs(names_)
        with Pool(a.procs) as pool:
            H, C = pool.map(rw.sender_row, names_, chunksize=1), pool.map(rw.chorus_row, jobs, chunksize=1)
            HS, CS = pool.map(sender_row, names_, chunksize=1), pool.map(chorus_row, jobs, chunksize=1)
        lead = "set_aside" if a.smoke else "fresh"          # a rehearsal scores the older six in the test's place
        res = {"n_words": len(others)}
        for part, rows, crows, mean, arms in (
                ("new", H, C, rw.mean_of, ("one", "without_the_swap", "spelling", "wrong_tellings", "wrong_dictionary")),
                ("scenes", HS, CS, mean_of, ("one", "without_the_swap", "spelling", "wrong_scenes"))):
            X = {g: [p for r in rows if r["group"] == g for p in r["pairs"]] for g in GROUPS}
            X = {g: v for g, v in X.items() if v}
            R = {**{g: mean([p["mean"] for p in X[g]]) for g in X}, **{k: {g: mean([p[k] for p in X[g]]) for g in X} for k in arms},
                 "own_names": {g: mean([r["own_names"]["mean"] for r in rows if r["group"] == g]) for g in X},
                 "chorus": {g: mean([c["read"] for c in crows if c["group"] == g]) for g in X}, "rows": rows, "chorus_rows": crows}
            R["fresh"], R["chorus"]["fresh"] = R[lead], R["chorus"][lead]
            for k, arm in (("above_no_swap", "without_the_swap"), ("above_spelling", "spelling")):
                R[k] = _r(R[lead]["whole"] - R[arm][lead]["whole"])
            res[part] = R
        ctrl["wrong_handshake_whole"] = max(res["new"][k][lead]["whole"] for k in ("wrong_tellings", "wrong_dictionary"))
        ctrl["wrong_scenes_whole"] = res["scenes"]["wrong_scenes"][lead]["whole"]
        ok = max(ctrl["wrong_handshake_whole"], ctrl["wrong_scenes_whole"]) <= 0.01
    ctrl["ok"] = int(ok)
    res["control"] = ctrl
    from styxx.prereg_ci import rescore
    rec = {"prereg": PREREG, "smoke": bool(a.smoke), "seed": SEED, "arrays_sha256": stamp,
           "locked_sha256": {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in LOCKED},
           "versions": {"python": platform.python_version(), "numpy": np.__version__},
           "seconds": round(time.time() - t0, 1), "result": res}
    sc_ = rescore((REPO / PREREG).read_text(encoding="utf-8"), rec)
    if sc_["code"] is not None:
        print(f"run_scenes.py: the plan's table does not score this run: {sc_['code']} {sc_['detail']}", file=sys.stderr)
        return 2
    rec.update(verdict=sc_["verdict"], gates=sc_["gates"], gates_sha256=sc_["gates_sha256"])
    out.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({**{p: {k: v for k, v in res[p].items() if k not in ("rows", "chorus_rows")} for p in ("new", "scenes")},
                      "control": ctrl}, indent=1))
    print(f"{rec['seconds']} s  verdict: {sc_['verdict']}  gates {sc_['gates']}  -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
