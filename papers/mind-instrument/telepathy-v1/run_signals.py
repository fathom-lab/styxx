"""TELEPATHY v1, signals of their own: two models work out a code by being told right or wrong. Does it name words that
never came up, and can a third model that took no part read it?

    python papers/mind-instrument/telepathy-v1/run_signals.py           the sealed run -> receipt_signals.json
    python papers/mind-instrument/telepathy-v1/run_signals.py --smoke   made-up models, code check only

The game and the third model's two ways of reading are `telepathy_signals.py`. The states are each model's own for the
672 words of `sentence_set.words()`, read by `extract_sentences.py` for the sentence study (`sentence_words.npz`), and for
the older models the forward test's arrays with that file's 96 nouns.

Everything is numpy, from committed arrays. Plan: PREREG_telepathy_v1_signals_2026_12_25.md.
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
import run_nolist as nl             # noqa: E402
import run_sentence as rs           # noqa: E402
import sentence_set as ss           # noqa: E402
import telepathy_signals as sg      # noqa: E402

PREREG = "papers/mind-instrument/telepathy-v1/PREREG_telepathy_v1_signals_2026_12_25.md"
WORDS, META = HERE / "sentence_words.npz", HERE / "extract_sentences_meta.json"
SEED = 20270127
FAMILY = rs.FAMILY
N_WORDS, N_NEW, N_COLD = 672, 192, 96
ALPHABET, LONG, SHORT = 16, 64, 8   # 64 symbols of 16 is 32 bytes; 8 of them is 4
NOISE, LOST = (10, 25, 50), (50, 75)     # in hundredths of the symbols
TAUGHT = (32, 64, 128, 256)
GROUPS = ("fresh", "set_aside")
MIN_FRESH = 5
LOCKED = ("run_signals.py", "telepathy_signals.py", "run_sentence.py", "telepathy_sentence.py", "telepathy_phrase.py",
          "sentence_set.py", "extract_sentences.py", "extract_pairs_own.py", "extract_reps_clean.py", "own_pairs.py",
          "fresh_words.py", "run_blend.py", "run_nolist.py", "run_interpreter.py", "run_forward.py",
          "telepathy_landmarks.py", "run_landmarks.py", "telepathy_search.py", "telepathy_lib.py", "run.py")
_W = {}


def _r(x, nd=4):
    return round(float(x), nd)


def split():
    """(words of the game, words that never come up). The first 96 of the second are the ones read cold."""
    p = np.random.default_rng([SEED, 0]).permutation(N_WORDS)
    return p[N_NEW:], p[:N_NEW]


def letters(wl):
    """Words as counts of their runs of one, two and three letters."""
    runs = [[f" {w.lower()} "[i:i + n] for n in (1, 2, 3) for i in range(len(w) + 3 - n)] for w in wl]
    at = {g: i for i, g in enumerate(sorted({g for x in runs for g in x}))}
    X = np.zeros((len(runs), len(at)))
    for i, x in enumerate(runs):
        for g in x:
            X[i, at[g]] += 1
    return X


def row(arg):
    """One game between a and b, and c listening. With `scrambled`, a's states are dealt to the wrong words."""
    a, b, c, idx, scrambled = arg
    F, (game, new) = _W["F"], _W["split"]
    r = np.random.default_rng([SEED, 1, idx, int(scrambled)])
    A, B, C = F[a], F[b], F[c]
    if scrambled:
        A = A[r.permutation(len(A))]
    I, cw = np.arange(len(new)), new[:N_COLD]
    out = {"a": a, "b": b, "c": c, "group": _W["group"][a], "scrambled": bool(scrambled)}

    def share(H, s):
        return _r((sg.name(H, s, B[new]) == I).mean())
    S, H, first, last = sg.play(A, B, game, LONG, ALPHABET, [SEED, 2, idx])
    s = sg.say(S, A, LONG)
    out.update(game_first=_r(first), game_last=_r(last), new=share(H, s[new]),
               different_strings=_r(len(np.unique(s[new], axis=0)) / len(new)))
    pi, q = sg.cold(C[cw], s[cw], [SEED, 3, idx])
    out.update(cold=_r((pi == I[:N_COLD]).mean()), cold_agreement=_r(q))
    shown = r.permutation(game)[:max(TAUGHT)]
    out["taught"] = {str(k): _r((sg.taught(C[shown[:k]], s[shown[:k]], C[new], s[new], ALPHABET) == I).mean())
                     for k in TAUGHT}
    if scrambled:
        return out
    out["noise"] = {str(f): share(H, sg.disturb(s[new], ALPHABET, f / 100, r)) for f in NOISE}
    out["lost"] = {}
    for f in LOST:
        k = np.sort(r.permutation(LONG)[:round(LONG * (100 - f) / 100)])
        out["lost"][str(f)] = share(H[k], s[new][:, k])
    rest = new[N_COLD:]                                     # the cold answers used as lessons, for 96 other strings
    out["cold_then_the_rest"] = _r((sg.taught(C[cw][pi], s[cw], C[new], s[rest], ALPHABET) == I[N_COLD:]).mean())
    L = _W["letters"]
    out["taught_letters"] = _r((sg.taught(L[shown[:128]], s[shown[:128]], L[new], s[new], ALPHABET) == I).mean())
    out["cold_letters"] = _r((sg.cold(L[cw], s[cw], [SEED, 4, idx], 2)[0] == I[:N_COLD]).mean())
    S, H, first, last = sg.play(A, B, game, SHORT, ALPHABET, [SEED, 5, idx])
    out["short"] = {"game_last": _r(last), "new": share(H, sg.say(S, A, SHORT)[new])}
    return out


def jobs(names, group):
    """Every ordered pair of two families inside a group, each with one listener of a third family, taken in turn; and
    one game a sender with its words scrambled, on the fresh models."""
    out, seen = [], set()
    for a in names:
        for b in names:
            if group[a] == group[b] and FAMILY[a] != FAMILY[b]:
                cs = [c for c in names if group[c] == group[a] and FAMILY[c] not in (FAMILY[a], FAMILY[b])]
                if cs:
                    out.append((a, b, cs[len(out) % len(cs)], len(out), False))
    for j in list(out):
        if group[j[0]] == "fresh" and j[0] not in seen:
            seen.add(j[0])
            out.append((*j[:4], True))
    return out


def load():
    old_names, R, *_ = nl.fresh_world(False)
    meta = json.loads(META.read_text(encoding="utf-8"))
    fresh = [f[0] for f in xs.FRESH]
    names = [m for m in [*fresh, *rb.HELD] if m in meta["models"]]
    X = {}
    with np.load(WORDS) as z:
        for m in names:
            N = op.unpack(z[f"{m}|q"], z[f"{m}|lo"], z[f"{m}|step"])
            X[m] = N if m in fresh else np.concatenate([np.asarray(R[m], dtype=np.float64), N[-len(ss.new_nouns()):]])
    ctrl = {"set_is_the_plans": int(meta["set_sha256"] == ss.sha()), "models_present": names,
            "models_missing": [m for m in [*fresh, *rb.HELD] if m not in names],
            "stored_words_read_again": int(all(meta["models"][m]["control_against_stored_words"]["ok"]
                                               for m in names if m not in fresh)),
            "shapes_ok": int(all(len(v) == N_WORDS and np.isfinite(v).all() for v in X.values()))}
    stamp = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
             for p in (WORDS, META, HERE / "reps_fresh.npz", HERE / "reps_clean.npz")}
    return names, {m: "fresh" if m in fresh else "set_aside" for m in names}, X, ctrl, stamp


def made_up(seed=61, d=60):
    r = np.random.default_rng(seed)
    names = [f[0] for f in xs.FRESH][:3] + ["gemma-2-2b", "gpt2", "pythia-410m"]
    Z = r.standard_normal((56, d))[np.arange(N_WORDS) % 56] + 0.9 * r.standard_normal((N_WORDS, d))
    X = {m: (Z + 0.5 * r.standard_normal(Z.shape)) @ np.linalg.qr(r.standard_normal((d, d)))[0] for m in names}
    ctrl = {"set_is_the_plans": 1, "models_present": names, "models_missing": [], "stored_words_read_again": 1, "shapes_ok": 1}
    return names, {m: GROUPS[i // 3] for i, m in enumerate(names)}, X, ctrl, None


def mean_of(rows):
    if not rows:
        return None
    out = {"n_rows": len(rows)}
    for k, v in rows[0].items():
        if isinstance(v, dict):
            out[k] = {j: _r(np.mean([x[k][j] for x in rows])) for j in v}
        elif isinstance(v, float):
            out[k] = _r(np.mean([x[k] for x in rows]))
    out["new_min"], out["cold_min"] = (_r(min(x[k] for x in rows)) for k in ("new", "cold"))
    out["cold_over_half"] = _r(np.mean([x["cold"] >= 0.5 for x in rows]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    t0 = time.time()
    out = Path(a.out) if a.out else HERE / ("receipt_signals_smoke.json" if a.smoke else "receipt_signals.json")
    if out.exists() and not a.smoke:
        print(f"run_signals.py: {out} exists; a committed receipt is not rewritten. Pass --out.", file=sys.stderr)
        return 2
    names, group, X, ctrl, stamp = made_up() if a.smoke else load()
    n = {g: sum(v == g for v in group.values()) for g in GROUPS}
    ctrl.update({f"n_{g}": v for g, v in n.items()})
    ok = bool(ctrl["set_is_the_plans"] and ctrl["stored_words_read_again"] and ctrl["shapes_ok"]
              and (a.smoke or n["fresh"] >= MIN_FRESH))
    zero = {"new": 0.0, "new_min": 0.0, "cold": 0.0, "noise": {"25": 0.0}, "taught": {"128": 0.0}, "short": {"new": 0.0}}
    res = {"fresh": zero, "note": "the inputs fail the control"}
    if ok:
        game, new = split()
        _W.update({"group": group, "split": (game, new), "F": {m: sg.features(X[m], game) for m in names},
                   "letters": sg.features(letters(ss.words()), game)})
        with Pool(a.procs) as pool:                         # the workers are forked copies of _W
            rows = pool.map(row, jobs(names, group), chunksize=1)
        true = [r for r in rows if not r["scrambled"]]
        res = {"n_new_words": len(new), "chance_new": _r(1 / len(new)), "chance_cold": _r(1 / N_COLD),
               **{g: mean_of([r for r in true if r["group"] == g]) for g in GROUPS},
               "scrambled_sender": mean_of([r for r in rows if r["scrambled"]]), "rows": rows}
        ctrl["scrambled_sender_new"], ctrl["scrambled_sender_cold"] = (res["scrambled_sender"][k] for k in ("new", "cold"))
        ok = ctrl["scrambled_sender_new"] <= 0.03 and ctrl["scrambled_sender_cold"] <= 0.05
    ctrl["ok"] = int(ok)
    res["control"] = ctrl
    from styxx.prereg_ci import rescore
    rec = {"prereg": PREREG, "smoke": bool(a.smoke), "seed": SEED, "arrays_sha256": stamp,
           "locked_sha256": {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in LOCKED},
           "versions": {"python": platform.python_version(), "numpy": np.__version__},
           "seconds": round(time.time() - t0, 1), "result": res}
    sc = rescore((REPO / PREREG).read_text(encoding="utf-8"), rec)
    if sc["code"] is not None:
        print(f"run_signals.py: the plan's table does not score this run: {sc['code']} {sc['detail']}", file=sys.stderr)
        return 2
    rec.update(verdict=sc["verdict"], gates=sc["gates"], gates_sha256=sc["gates_sha256"])
    out.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1))
    print(f"{rec['seconds']} s  verdict: {sc['verdict']}  gates {sc['gates']}  -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
