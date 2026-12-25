"""TELEPATHY v1, sentences: a model reads who did what to whom, sends the one state it formed, and another model says who
acted, what they did and to whom.

    python papers/mind-instrument/telepathy-v1/run_sentence.py           the sealed run -> receipt_sentence.json
    python papers/mind-instrument/telepathy-v1/run_sentence.py --smoke   made-up worlds, code check only

The events, wordings and nouns are `sentence_set.py`; the states were read by `extract_sentences.py`; the receiver is
`telepathy_sentence.py`. The dictionaries between the fifteen earlier models are the forward test's, found without labels;
those between the six fresh models are found here, by the same search, from the anchor words alone.

**The form of the receiver is not chosen by a person.** All four forms are scored on the ordered cross-family pairs
among the nine practice models, the one with the largest share of events right (both nouns, right way round) is kept,
the first in the menu's order if equal, and the gates are read with it on the six FRESH models, which no telepathy study
has read before. The six set-aside models of the earlier studies are read with it too, and gate nothing.

Two messages: `mean`, the state averaged over four wordings of the telling, which every gate uses; and `one`, the state
of a single pass over the first wording.

Everything is numpy, from committed arrays. Plan: PREREG_telepathy_v1_sentence_2026_12_25.md.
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

import extract_sentences as xs      # noqa: E402
import own_pairs as op              # noqa: E402
import run_blend as rb              # noqa: E402
import run_landmarks as rl          # noqa: E402
import run_forward as rf            # noqa: E402
import run_nolist as nl             # noqa: E402
import sentence_set as ss           # noqa: E402
import telepathy_lib as lib         # noqa: E402
import telepathy_phrase as tp       # noqa: E402
import telepathy_sentence as ts     # noqa: E402

PREREG = "papers/mind-instrument/telepathy-v1/PREREG_telepathy_v1_sentence_2026_12_25.md"
FILES = {k: HERE / f"sentence_{k}.npz" for k in ("shared", "test", "words")}
META = HERE / "extract_sentences_meta.json"
SEED = 20270119
RANK = 1500
FAMILY = {**rb.FAMILY, "gpt2-medium": rb.FAMILY["gpt2"], "pythia-1.4b": rb.FAMILY["pythia-410m"],
          "Qwen3-0.6B": rb.FAMILY["Qwen2.5-0.5B"], "bloom-560m": "bloom", "gemma-3-1b": rb.FAMILY["gemma-2-2b"],
          "mamba-1.4b": rb.FAMILY["mamba-790m"]}
MIN_FRESH, MIN_PRACTICE = 5, 7
LOCKED = ("run_sentence.py", "telepathy_sentence.py", "telepathy_phrase.py", "sentence_set.py", "extract_sentences.py",
          "extract_pairs_own.py", "extract_reps_clean.py", "own_pairs.py", "fresh_words.py", "run_blend.py",
          "run_nolist.py", "run_interpreter.py", "run_forward.py", "telepathy_landmarks.py", "run_landmarks.py",
          "telepathy_search.py", "telepathy_lib.py", "run.py")
GROUPS = ("fresh", "held_out", "practice")
_W = {}


def _r(x, nd=4):
    return round(float(x), nd)


def tables():
    """(shared tellings, test tellings) with nouns as positions among the shared nouns and in the vocabulary."""
    s, t = (ss.tellings(e) for e in ss.events())
    at = {int(i): n for n, i in enumerate(ss.shared_nouns())}
    vt = {int(i): n for n, i in enumerate(ss.vocabulary())}
    return (np.array([[at[a], at[b], v, w] for a, b, v, w in s.tolist()]),
            np.array([[vt[a], vt[b], v, w] for a, b, v, w in t.tolist()]))


def nouns_of(b):
    """The receiver's unit nouns, centred on its 288 anchor words as in every study here: (shared, vocabulary)."""
    X = np.asarray(_W["reps"][b], dtype=np.float64)
    mu = X[op.anchors()].mean(0)
    return rb.unit(X, ss.shared_nouns(), mu), rb.unit(X, ss.vocabulary(), mu)


def spelled():
    """Nouns as their letters: counts of the runs of one, two and three letters in " word ", centred on the same 288
    anchor words and made unit length: (shared, vocabulary)."""
    runs = [[f" {w.lower()} "[i:i + n] for n in (1, 2, 3) for i in range(len(w) + 3 - n)] for w in ss.words()]
    at = {g: i for i, g in enumerate(sorted({g for x in runs for g in x}))}
    X = np.zeros((len(runs), len(at)))
    for i, x in enumerate(runs):
        for g in x:
            X[i, at[g]] += 1
    mu = X[op.anchors()].mean(0)
    return rb.unit(X, ss.shared_nouns(), mu), rb.unit(X, ss.vocabulary(), mu)


def full_marks(got, sent):
    """The marks over all messages and by voice, and of the messages whose two nouns are both named, the share that
    have them the right way round."""
    out = {k: _r(v) for k, v in ts.marks(got, sent).items()}
    for v, name in enumerate(ss.VOICES):
        here = sent[:, 3] == v
        if here.any():
            m = ts.marks(got[here], sent[here])
            n = m["both"] + m["turned"]
            out[f"{name}_both"], out[f"{name}_turned"] = _r(m["both"]), _r(m["turned"])
            out[f"{name}_right_way"] = _r(m["both"] / n) if n else None
    return out


def hear(a, b, form, kind="mean", pi=None, shared=None, nouns=None):
    """(what receiver b names for sender a's messages, the receiver's fit)."""
    w = _W
    own, words = nouns_of(b) if nouns is None else nouns
    if pi is None:
        pi = np.arange(len(own)) if a == b else w["dict_of"](0, a, b)[:len(own)]
    Y, z = tp.embed(w["sent"][a]["table"], w["sent"][a][kind], RANK)
    m = ts.learn(Y, own[pi], w["shared"] if shared is None else shared, form, len(ss.VERBS))
    return m, z, words


def one_voice(a, b, learned):
    """What a noun's part means, tested across voices. The receiver learns from the shared tellings of ONE voice only
    and reads test messages of the other. It is given the average place of the other voice's shared tellings, to take
    the voice itself away, and nothing else about them. If a noun's part follows what the noun does, it names the
    event; if it follows where the noun stands, it names the same nouns the wrong way round."""
    w = _W
    own, words = nouns_of(b)
    pi = w["dict_of"](0, a, b)[:len(own)]
    s, t = w["shared"][:, 3] == learned, w["test"][:, 3] != learned
    D = w["sent"][a]["table"]
    Y, both = tp.embed(D[np.ix_(s, s)], np.concatenate([D[np.ix_(~s, s)], w["sent"][a]["mean"][np.ix_(t, s)]]), RANK // 2)
    m = ts.learn(Y, own[pi], w["shared"][s], "roles", len(ss.VERBS))
    z = both[(~s).sum():] - both[:(~s).sum()].mean(0) + Y.mean(0)
    g = ts.read([m], [z], words, voices=(learned,))
    k = ts.marks(g, w["test"][t])
    n = k["both"] + k["turned"]
    return {"both": _r(k["both"]), "turned": _r(k["turned"]), "right_way": _r(k["both"] / n) if n else None}


def pair_row(arg):
    a, b, idx, forms, extra = arg
    w = _W
    row = {"a": a, "b": b, "self": a == b, "xfam": FAMILY[a] != FAMILY[b], "group": w["group"][b], "forms": {}}
    if a != b:
        row["dictionary_right"] = _r((w["dict_of"](0, a, b)[:2 * nl.NB] == np.arange(2 * nl.NB)).mean())
    for form in forms:
        m, z, words = hear(a, b, form)
        row["forms"][form] = {**full_marks(ts.read([m], [z], words), w["test"]),
                              "explained_left_out": _r(m["explained_left_out"])}
        if extra:
            z1 = tp.embed(w["sent"][a]["table"], w["sent"][a]["one"], RANK)[1]
            row["one"] = full_marks(ts.read([m], [z1], words), w["test"])
    if extra and a != b:
        r = np.random.default_rng([SEED, idx])
        for name, kw in (("wrong_dictionary", {"pi": r.permutation(len(ss.shared_nouns()))}),
                         ("wrong_tellings", {"shared": np.concatenate([w["shared"][r.permutation(len(w["shared"]))][:, :2],
                                                                       w["shared"][:, 2:]], axis=1)}),
                         ("spelling", {"nouns": spelled(), "pi": np.arange(len(ss.shared_nouns()))})):
            m, z, words = hear(a, b, forms[0], **kw)
            row[name] = full_marks(ts.read([m], [z], words), w["test"])
        row["one_voice"] = {ss.VOICES[v]: one_voice(a, b, v) for v in (0, 1)}
    return row


def chorus_row(arg):
    group, b, senders, form = arg
    models, places = [], []
    for a in senders:
        m, z, words = hear(a, b, form)
        models.append(m)
        places.append(z)
    return {"group": group, "b": b, "senders": senders, "read": full_marks(ts.read(models, places, words), _W["test"])}


def chorus_jobs(names, form):
    out = []
    for group in GROUPS:
        pool = [m for m in names if _W["group"][m] == group]
        for b in pool:
            s, seen = [], {FAMILY[b]}
            for a in pool:
                if FAMILY[a] not in seen:
                    seen.add(FAMILY[a])
                    s.append(a)
            out.append((group, b, s, form))
    return out


def mean_of(cells):
    if not cells:
        return None
    out = {"n_rows": len(cells)}
    for k in cells[0]:
        v = [c[k] for c in cells if c[k] is not None]
        out[k] = _r(np.mean(v), 6) if v else None
        if k == "both":
            out["both_min"] = _r(min(v))
    return out


def _search(arg):
    a, b, s, idx = arg
    A, B = (lib.profiles(_W["reps"][m][2 * nl.NB * s:2 * nl.NB * (s + 1)])[0] for m in (a, b))
    return rf._hidden(A, B, [SEED, s, idx], True)


def find(names, reps, procs):
    """The dictionaries between the fresh models, of the two anchor sets the shared events use: each model's distances
    among its own 96 anchor words, both in hidden orders, and the forward test's search."""
    _W["reps"] = reps
    pairs = [(a, b) for a in names for b in names if a != b]
    with Pool(procs) as pool:
        got = pool.map(_search, [(a, b, s, i) for i, (a, b) in enumerate(pairs) for s in (0, 1)], chunksize=1)
    return {p: np.concatenate([got[2 * i], got[2 * i + 1] + nl.NB]) for i, p in enumerate(pairs)}


def load():
    names, R, _, _, _, dict_of, stamp = nl.fresh_world(False)
    meta = json.loads(META.read_text(encoding="utf-8"))
    fresh = [f[0] for f in xs.FRESH]
    have = [m for m in names + fresh if m in meta["models"]]
    old = [m for m in have if m in names]
    reps, sent = {}, {}
    with np.load(FILES["shared"]) as s, np.load(FILES["test"]) as t, np.load(FILES["words"]) as wz:
        for m in have:
            S, T, O = (op.unpack(z[f"{p}{m}|q"], z[f"{p}{m}|lo"], z[f"{p}{m}|step"])
                       for z, p in ((s, ""), (t, "test|"), (t, "one|")))
            N = op.unpack(wz[f"{m}|q"], wz[f"{m}|lo"], wz[f"{m}|step"])
            if m in fresh and len(N) != len(ss.words()):
                raise SystemExit(f"run_sentence.py: {m} has {len(N)} words")
            reps[m] = N if m in fresh else np.concatenate([np.asarray(R[m], dtype=np.float64), N[-len(ss.new_nouns()):]])
            sent[m] = {"table": tp.distances(S, S), "mean": tp.distances(T, S), "one": tp.distances(O, S)}
    ctrl = {"set_is_the_plans": int(meta["set_sha256"] == ss.sha()), "models_present": have,
            "models_missing": [m for m in names + fresh if m not in have],
            "stored_words_read_again": int(all(meta["models"][m]["control_against_stored_words"]["ok"] for m in old)),
            "stored_words_lowest_cosine": min((meta["models"][m]["control_against_stored_words"]["min_cos"] for m in old),
                                              default=None),
            "shapes_ok": int(all(v["table"].shape == (2 * ss.N_SHARED,) * 2 and v["mean"].shape == v["one"].shape
                                 == (2 * ss.N_TEST, 2 * ss.N_SHARED) for v in sent.values()))}
    stamp = dict(stamp)
    stamp.update({p.name: rl._sha(p) for p in [*FILES.values(), META]})
    group = {m: "fresh" if m in fresh else "held_out" if m in rb.HELD else "practice" for m in have}
    return have, group, reps, dict_of, sent, ctrl, stamp


def made_up(seed=41):
    """Made-up models: a telling's place is a private linear mix of who acts and who is acted on, partly also of who is
    named first and last, the verb, the voice and noise."""
    names, R, _, _, _, dict_of, _ = nl.fresh_world(True)
    r = np.random.default_rng(seed)
    held = rb.held_out(names)[:3]
    others = [m for m in names if m not in rb.held_out(names)]
    group = {**{m: "fresh" for m in others[-4:]}, **{m: "held_out" for m in held}, **{m: "practice" for m in others[:-4]}}
    names = list(group)
    reps, sent = {}, {}
    base = np.asarray(R[names[0]], dtype=np.float64)
    new = r.standard_normal((len(ss.new_nouns()), base.shape[1])) * base.std()
    for m in names:
        X = np.asarray(R[m], dtype=np.float64)
        turn = np.linalg.lstsq(base, X, rcond=None)[0]                  # the new nouns, seen from this model's side
        reps[m] = np.concatenate([X, new @ turn + 0.3 * r.standard_normal((len(new), X.shape[1]))])
        d = 90
        A = r.standard_normal((4, X.shape[1], d)) / np.sqrt(d)
        V, O = 2.0 * r.standard_normal((len(ss.VERBS), d)), 2.0 * r.standard_normal((2, d))

        def place(t, noise):
            f, g = ts._named(t)
            y = reps[m][t[:, 0]] @ A[0] + reps[m][t[:, 1]] @ A[1] + 0.4 * (reps[m][f] @ A[2] + reps[m][g] @ A[3])
            return y + V[t[:, 2]] + O[t[:, 3]] + noise * r.standard_normal((len(t), d))
        s, t = (ss.tellings(e) for e in ss.events())
        S = place(s, 0.8)
        sent[m] = {"table": tp.distances(S, S), "mean": tp.distances(place(t, 0.8), S), "one": tp.distances(place(t, 1.6), S)}
    ctrl = {"set_is_the_plans": 1, "models_present": names, "models_missing": [], "stored_words_read_again": 1,
            "stored_words_lowest_cosine": 1.0, "shapes_ok": 1}
    return names, group, reps, dict_of, sent, ctrl, None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    t0 = time.time()
    out = Path(a.out) if a.out else HERE / ("receipt_sentence_smoke.json" if a.smoke else "receipt_sentence.json")
    if out.exists() and not a.smoke:
        print(f"run_sentence.py: {out} exists; a committed receipt is not rewritten. Pass --out.", file=sys.stderr)
        return 2
    names, group, reps, dict_old, sent, ctrl, stamp = made_up() if a.smoke else load()
    size = {g: [m for m in names if group[m] == g] for g in GROUPS}
    fresh = size["fresh"]
    found = find(fresh, reps, a.procs)
    shared, test = tables()
    _W.update({"reps": reps, "sent": sent, "group": group, "shared": shared, "test": test,
               "dict_of": lambda sp, x, y: found[(x, y)] if (x, y) in found else dict_old(sp, x, y)})
    ctrl.update({f"n_{g}": len(v) for g, v in size.items()})
    enough = a.smoke or (len(fresh) >= MIN_FRESH and len(size["practice"]) >= MIN_PRACTICE)
    ok = bool(ctrl["set_is_the_plans"] and ctrl["stored_words_read_again"] and ctrl["shapes_ok"] and enough)
    zero = {"both": 0.0, "both_min": 0.0, "verb": 0.0, "passive_right_way": 0.0}
    res = {"fresh": zero, "home": {"fresh": zero}, "chorus": {"fresh": zero}, "note": "the inputs fail the control"}
    if ok:
        forms = list(ts.FORMS)
        with Pool(a.procs) as pool:                         # the workers are forked copies of _W
            P = pool.map(pair_row, [(x, y, i, forms, False) for i, (x, y) in enumerate(
                (x, y) for x in size["practice"] for y in size["practice"] if FAMILY[x] != FAMILY[y])], chunksize=1)
            menu = {f: mean_of([r["forms"][f] for r in P]) for f in forms}
            kept = max(forms, key=lambda f: menu[f]["both"])            # the first of equals, in the menu's order
            H = pool.map(pair_row, [(x, y, 1000 + i, [kept], True) for i, (x, y) in enumerate(
                (x, y) for x in names for y in names if x == y or (group[x] == group[y] != "practice" and FAMILY[x] != FAMILY[y]))],
                chunksize=1)
        with Pool(min(a.procs, 2)) as pool:
            C = pool.map(chorus_row, chorus_jobs(names, kept), chunksize=1)
        X = {g: [r for r in H if not r["self"] and r["group"] == g] for g in GROUPS[:2]}
        S = {g: [r for r in H if r["self"] and r["group"] == g] for g in GROUPS}
        res = {"form_kept_on_practice_models": kept, "practice_menu": menu,
               **{g: mean_of([r["forms"][kept] for r in X[g]]) for g in X},
               "home": {g: mean_of([r["forms"][kept] for r in S[g]]) for g in S},
               "chorus": {g: mean_of([c["read"] for c in C if c["group"] == g]) for g in GROUPS},
               "one_pass": {g: mean_of([r["one"] for r in X[g]]) for g in X},
               "one_pass_home": {g: mean_of([r["one"] for r in S[g]]) for g in S},
               "one_voice_learned": {g: {v: mean_of([r["one_voice"][v] for r in X[g]]) for v in ss.VOICES} for g in X},
               "wrong_dictionary": mean_of([r["wrong_dictionary"] for r in X["fresh"]]),
               "wrong_tellings": mean_of([r["wrong_tellings"] for r in X["fresh"]]),
               "spelling": {g: mean_of([r["spelling"] for r in X[g]]) for g in X},
               "dictionary_right": {g: _r(np.mean([r["dictionary_right"] for r in X[g]])) for g in X if X[g]},
               "rows": H, "practice_rows": P, "chorus_rows": C}
        if res["fresh"]["passive_right_way"] is None:       # no passive message had both nouns named: nothing to credit
            res["fresh"]["passive_right_way"] = 0.0
        ctrl["wrong_handshake_both"] = max(res["wrong_dictionary"]["both"], res["wrong_tellings"]["both"])
        ok = ctrl["wrong_handshake_both"] <= 0.01
    ctrl["ok"] = int(ok)
    res["control"], res["groups"] = ctrl, size
    from styxx.prereg_ci import rescore
    rec = {"prereg": PREREG, "smoke": bool(a.smoke), "seed": SEED, "arrays_sha256": stamp,
           "locked_sha256": {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in LOCKED},
           "versions": {"python": platform.python_version(), "numpy": np.__version__},
           "seconds": round(time.time() - t0, 1), "result": res}
    sc = rescore((REPO / PREREG).read_text(encoding="utf-8"), rec)
    if sc["code"] is not None:
        print(f"run_sentence.py: the plan's table does not score this run: {sc['code']} {sc['detail']}", file=sys.stderr)
        return 2
    rec.update(verdict=sc["verdict"], gates=sc["gates"], gates_sha256=sc["gates_sha256"])
    out.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(ctrl, indent=1))
    show = {**{f"menu {f}": m for f, m in res.get("practice_menu", {}).items()},
            **{k: res[k] for k in ("fresh", "held_out", "wrong_dictionary", "wrong_tellings") if k in res},
            **{f"{k} {g}": m for k in ("home", "chorus", "one_pass", "spelling") for g, m in res.get(k, {}).items()}}
    for k, m in show.items():
        if m and "who" in m:
            print(f"{k:20s} rows {m['n_rows']:3d}  who {m['who']:.3f}  whom {m['whom']:.3f}  both {m['both']:.3f} (lowest "
                  f"{m['both_min']:.3f})  turned {m['turned']:.3f}  verb {m['verb']:.3f}  voice {m['voice']:.3f}  "
                  f"active {m['active_both']:.3f}  passive {m['passive_both']:.3f} right way {m['passive_right_way']}")
    print("one voice learned, the other read:", res.get("one_voice_learned"), "dictionary right:", res.get("dictionary_right"))
    print(f"form kept {res.get('form_kept_on_practice_models')}  {rec['seconds']} s  verdict: {sc['verdict']}  "
          f"gates {sc['gates']}  -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
