"""TELEPATHY v1, first contact: does a word cross when the two models do not hold the same anchor words?

    python papers/mind-instrument/telepathy-v1/run_contact.py           the sealed run -> receipt_contact.json
    python papers/mind-instrument/telepathy-v1/run_contact.py --smoke   made-up worlds, code check only

Every earlier study gave both models the same anchor words (in hidden orders). Here each model holds only
half of them, and the two halves share all, half or none of their words. Nothing tells the models which
words they share. The handshake is unchanged: the told-nothing search (`telepathy_landmarks.search`) pairs
the sender's anchors with the receiver's from the two distance tables alone, and a probe word is decoded by
June's correlation through that pairing. With no shared word the pairing cannot be a dictionary; it can
only pair each anchor with a stand-in.

Two word sets: J, June's words on the clean arrays (ten models; each side holds 6 anchors of each of the 8
kinds); A, the August bank (five models; each side holds a random 196 of the 392 anchors).
numpy only. Plan: PREREG_telepathy_v1_contact_2026_12_22.md.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(REPO))

import run as v1                    # noqa: E402
import run_landmarks as rl          # noqa: E402
import telepathy_landmarks as lm    # noqa: E402
import telepathy_lib as lib         # noqa: E402

PREREG = "papers/mind-instrument/telepathy-v1/PREREG_telepathy_v1_contact_2026_12_22.md"
CLEAN = HERE / "reps_clean.npz"
SEED = 20261226
CODE = {"J": 1, "A": 2}
LEVELS = ("full", "half", "none")   # how many of the anchors a side holds are also held by the other side
J_KINDS, J_PER_KIND, J_HELD = 8, 12, 6            # each side holds 6 of the 12 anchors of each kind
J_SHARED = {"full": 6, "half": 3, "none": 0}      # per kind
J_SPLITS = 3                                      # independent splits per ordered pair and level
A_HELD = 196                                      # each side holds 196 of the 392 anchors
A_SHARED = {"full": 196, "half": 98, "none": 0}
N_RANDOM = 20                                     # random pairings per row, for the chance reading
FAMILY = dict(v1.FAMILY)
_W = {}                                           # arena -> {"reps", "anchors", "probes"}


def _r(x, nd=6):
    return None if x is None else round(float(x), nd)


def _init(worlds):
    _W.update(worlds)


def split_j(rng, shared):
    """Positions in June's 96 anchors: per kind each side holds 6, `shared` of them the same words."""
    sa, sb = [], []
    for k in range(J_KINDS):
        p = rng.permutation(J_PER_KIND) + J_PER_KIND * k
        sa += list(p[:J_HELD])
        sb += list(p[:shared]) + list(p[J_HELD:2 * J_HELD - shared])
    return np.array(sa), np.array(sb)


def split_a(rng, n_anchors, held, shared):
    """Positions in the bank's anchors: each side holds a random `held`, `shared` of them the same words."""
    p = rng.permutation(n_anchors)
    return p[:held], np.concatenate([p[:shared], p[held:2 * held - shared]])


def contact(arg):
    """One handshake between two models holding different halves of the anchors, and what it carries."""
    arena, level, x, y, rep, idx = arg
    w = _W[arena]
    li = LEVELS.index(level)
    rng = np.random.default_rng([SEED, CODE[arena], li, idx, rep])
    if arena == "J":
        sa, sb = split_j(rng, J_SHARED[level])
    else:
        sa, sb = split_a(rng, len(w["anchors"]), w["held"], w["shared"][level])
    A_idx, B_idx, probes = w["anchors"][sa], w["anchors"][sb], w["probes"]
    DA, MA = rl.profiles_split(w["reps"][x], A_idx, probes)       # each side centres on the anchors it holds
    DB, MB = rl.profiles_split(w["reps"][y], B_idx, probes)
    n = len(sa)
    ha, hb = rng.permutation(n), rng.permutation(n)               # hidden orders
    out = lm.search(DA[ha][:, ha], DB[hb][:, hb], [SEED, CODE[arena], li, idx, rep, 1])
    pi = np.empty(n, dtype=np.int64)
    pi[ha] = hb[out["pi"]]
    S = lib.decode_scores(MA, MB, pi)
    tk = rl.top_k(S)
    truth = np.arange(S.shape[0])
    row = {"arena": arena, "level": level, "a": x, "b": y, "rep": rep, "self": x == y,
           "xfam": FAMILY[x] != FAMILY[y], "n_held": int(n), "top1": _r(tk["top1"], 4), "top5": _r(tk["top5"], 4)}
    both = np.isin(A_idx, B_idx)
    row["n_shared"] = int(both.sum())
    row["shared_paired_right"] = _r((B_idx[pi][both] == A_idx[both]).mean(), 4) if both.any() else None
    if arena == "J":
        row["kind"] = _r((S.argmax(1) // lib.GROUP == truth // lib.GROUP).mean(), 4)
        row["paired_with_same_kind"] = _r((sa // J_PER_KIND == sb[pi] // J_PER_KIND).mean(), 4)
    # chance: random pairings of the same two halves
    row["random_pairing_top1"] = _r(np.mean([rl.top_k(lib.decode_scores(MA, MB, rng.permutation(n)))["top1"]
                                             for _ in range(N_RANDOM)]), 4)
    # a ceiling that is NOT label-free: the sender, who can read both vocabularies in its own space, pairs
    # each of its anchors with the receiver's nearest free anchor (a shared word with itself)
    D_all = rl.profiles_split(w["reps"][x], np.concatenate([A_idx, B_idx]), probes)[0][:n, n:]
    sib = lib.lsa(D_all)
    row["sibling_pairing_top1"] = _r(rl.top_k(lib.decode_scores(MA, MB, sib))["top1"], 4)
    row["sibling_pairing_agrees"] = _r((pi == sib).mean(), 4)
    row["chosen"] = out["chosen"]
    return row


def summarise(rows):
    """Means over cross-family ordered pairs (and splits), per level; same-model pairs apart."""
    out = {}
    for level in LEVELS:
        L = [r for r in rows if r["level"] == level]
        X = [r for r in L if r["xfam"]]
        Sf = [r for r in L if r["self"]]

        def mean(rs, f):
            v = [r[f] for r in rs if r.get(f) is not None]
            return _r(np.mean(v)) if v else None
        d = {"n_rows": len(X), "n_held": X[0]["n_held"], "n_shared": X[0]["n_shared"]}
        for f in ("top1", "top5", "kind", "shared_paired_right", "paired_with_same_kind", "random_pairing_top1",
                  "sibling_pairing_top1", "sibling_pairing_agrees"):
            d[f] = mean(X, f)
        d["top1_min"] = _r(min(r["top1"] for r in X), 4)
        d["rows_at_or_above_ten_times_chance"] = int(sum(r["top1"] >= 10.0 / len_probes(rows) for r in X))
        d["same_model"] = {"n_rows": len(Sf), "top1": mean(Sf, "top1"), "top5": mean(Sf, "top5"),
                           "kind": mean(Sf, "kind"), "shared_paired_right": mean(Sf, "shared_paired_right"),
                           "sibling_pairing_top1": mean(Sf, "sibling_pairing_top1")}
        out[level] = d
    out["half_over_full"] = _r(out["half"]["top1"] / max(out["full"]["top1"], 1e-12))
    out["none_over_full"] = _r(out["none"]["top1"] / max(out["full"]["top1"], 1e-12))
    out["chance"] = _r(1.0 / len_probes(rows))
    return out


def len_probes(rows):
    return len(_W[rows[0]["arena"]]["probes"])


def worlds(smoke):
    if smoke:
        repsJ = v1.smoke_world()
    else:
        z = np.load(CLEAN)
        repsJ = {m: z[m] for m in v1.MINDS}
    repsA, anchorsA, probesA = rl.load_arena_a(smoke)
    held = A_HELD if not smoke else len(anchorsA) // 2
    return {"J": {"reps": repsJ, "anchors": np.arange(lib.NB), "probes": np.arange(lib.NB, lib.NB + lib.NP_)},
            "A": {"reps": repsA, "anchors": np.asarray(anchorsA), "probes": np.asarray(probesA), "held": held,
                  "shared": A_SHARED if not smoke else {"full": held, "half": held // 2, "none": 0}}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    t0 = time.time()
    W = worlds(a.smoke)
    _init(W)
    jobs = []
    for level in LEVELS:
        for i, x in enumerate(v1.MINDS):
            for j, y in enumerate(v1.MINDS):
                for rep in range(J_SPLITS):
                    jobs.append(("J", level, x, y, rep, 100 * i + j))
        for i, x in enumerate(rl.A_MINDS):
            for j, y in enumerate(rl.A_MINDS):
                jobs.append(("A", level, x, y, 0, 100 * i + j))
    with Pool(a.procs, initializer=_init, initargs=(W,)) as pool:
        rows = pool.map(contact, jobs, chunksize=1)

    res = {}
    for arena in ("J", "A"):
        res[arena] = summarise([r for r in rows if r["arena"] == arena])
    # the pipeline: the same model, the same words, hidden orders -> the search must find the identity
    selfs = [r["shared_paired_right"] for r in rows if r["self"] and r["level"] == "full"]
    res["control"] = {"same_model_same_words_min": _r(min(selfs)), "n": len(selfs),
                      "ok": int(min(selfs) >= 0.99)}
    res["half_ok"] = int(res["J"]["half_over_full"] >= 0.5 and res["A"]["half_over_full"] >= 0.5)
    res["rows"] = rows

    from styxx.prereg_ci import rescore
    plan = (REPO / PREREG).read_text(encoding="utf-8")
    locked = ("run_contact.py", "telepathy_landmarks.py", "run_landmarks.py", "telepathy_search.py",
              "telepathy_lib.py", "run.py")
    receipt = {"prereg": PREREG, "smoke": bool(a.smoke), "seed": SEED,
               "arrays_sha256": None if a.smoke else {"reps_clean.npz": rl._sha(CLEAN),
                                                      **{f: rl._sha(rl.DW / f) for f in rl.A_FILES.values()}},
               "locked_sha256": {f: rl._sha(HERE / f) for f in locked},
               "versions": {"python": platform.python_version(), "numpy": np.__version__},
               "seconds": round(time.time() - t0, 1), "result": res}
    sc = rescore(plan, receipt)
    if sc["code"] is not None:
        print(f"run_contact.py: the plan's table does not score this run: {sc['code']} {sc['detail']}",
              file=sys.stderr)
        return 2
    receipt.update(verdict=sc["verdict"], gates=sc["gates"], gates_sha256=sc["gates_sha256"])
    out = Path(a.out) if a.out else HERE / ("receipt_contact_smoke.json" if a.smoke else "receipt_contact.json")
    if out.exists() and not a.smoke:
        print(f"run_contact.py: {out} exists; a committed receipt is not rewritten. Pass --out.", file=sys.stderr)
        return 2
    out.write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("control", "J", "A", "half_ok")}, indent=1))
    print(f"\nverdict: {sc['verdict']}  gates {sc['gates']}  -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
