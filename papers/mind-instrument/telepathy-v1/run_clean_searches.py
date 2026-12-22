"""TELEPATHY v1 on the clean arrays: do the searches and the vote hold without the bare-word template?

    python papers/mind-instrument/telepathy-v1/run_clean_searches.py           the sealed run -> receipt_clean_searches.json
    python papers/mind-instrument/telepathy-v1/run_clean_searches.py --smoke   made-up world, code check only

The told search (run_search.py), the told-nothing search (run_landmarks.py) and the network vote with its
impostors (run_vote.py) were sealed and run on June's arrays. This runner calls the same locked job
functions with the same seeds on `reps_clean.npz`, the arrays of the sealed clean re-extraction
(`receipt_clean_reps.json`). Only the arrays differ. Before anything else it re-derives every row of that
receipt, so the arrays and the scoring are the clean run's.
numpy only. Plan: PREREG_telepathy_v1_clean_searches_2026_12_21.md.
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
import run_search as rs             # noqa: E402
import run_vote as rv               # noqa: E402
import telepathy_lib as lib         # noqa: E402
import telepathy_vote as tv         # noqa: E402

PREREG = "papers/mind-instrument/telepathy-v1/PREREG_telepathy_v1_clean_searches_2026_12_21.md"
CLEAN = HERE / "reps_clean.npz"
CLEAN_RECEIPT = HERE / "receipt_clean_reps.json"
MINDS = v1.MINDS
FAMILY = dict(v1.FAMILY)
NB = lib.NB


def _r(x, nd=6):
    return None if x is None else round(float(x), nd)


def _pairs_summary(rows, field, base_field):
    """Means over cross-family ordered pairs, and the sign test over unordered pairs against a baseline."""
    X = [r for r in rows if r["xfam"]]
    by = {(r["a"], r["b"]): r for r in X}
    wins = losses = ties = 0
    for i, x in enumerate(MINDS):
        for y in MINDS[i + 1:]:
            if (x, y) not in by:
                continue
            s = (by[(x, y)][field] + by[(y, x)][field]) / 2.0
            v = (by[(x, y)][base_field] + by[(y, x)][base_field]) / 2.0
            wins += int(s > v + 1e-12)
            losses += int(s < v - 1e-12)
            ties += int(abs(s - v) <= 1e-12)
    return X, {"pairs_better": wins, "pairs_worse": losses, "pairs_tied": ties,
               "sign_p": _r(lib.sign_test_p(wins, losses))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    t0 = time.time()

    if a.smoke:
        reps = v1.smoke_world()
    else:
        z = np.load(CLEAN)
        reps = {m: z[m] for m in MINDS}
    pre = {m: lib.profiles(reps[m]) for m in MINDS}
    v0 = v1.v0_dictionaries(pre)                                 # June's finder on these arrays, June's draws
    ident = np.arange(NB)
    rs._PRE.update(pre)
    rs._V0.update(v0)
    rl._ARENA["J"] = {"pre": pre, "june": v0}
    for m in MINDS:                                              # impostor: probe words in the anchors' place
        R = np.asarray(reps[m])
        rv._IMP[m] = lib.profiles(np.concatenate([R[NB:], R[:NB]]))[0]

    res = {}
    # the arrays and the scoring are the sealed clean run's: every row of its receipt, re-derived
    if a.smoke:
        res["recon"] = {"rows_ok": 1, "note": "made-up"}
    else:
        clean = json.loads(CLEAN_RECEIPT.read_text(encoding="utf-8"))
        want = {(r["a"], r["b"]): r for r in clean["result"]["pairs"]}
        eq = 0
        for (x, y), pi in v0.items():
            got = lib.read_scores(lib.decode_scores(pre[x][1], pre[y][1], pi))
            orc = lib.read_scores(lib.decode_scores(pre[x][1], pre[y][1], ident))
            w = want[(x, y)]
            eq += int(abs(round(got["top1"], 4) - w["top1"]) < 1e-9
                      and abs(round(float((pi == ident).mean()), 4) - w["dict_acc"]) < 1e-9
                      and abs(round(orc["top1"], 4) - w["oracle_top1"]) < 1e-9)
        res["recon"] = {"rows": len(want), "rows_equal": int(eq),
                        "arrays_sha256_equal": int(rl._sha(CLEAN) == clean["reps"]["sha256"]),
                        "clean_receipt_verdict": clean["verdict"],
                        "rows_ok": int(eq == len(want) == 90 and rl._sha(CLEAN) == clean["reps"]["sha256"])}

    pairs = [(x, y) for x in MINDS for y in MINDS if x != y]
    imp_jobs = []
    for ti, t in enumerate(MINDS):
        for yi, y in enumerate(MINDS):
            if y != t:
                imp_jobs.append((t, y, 0, 10000 + 100 * ti + yi))
                imp_jobs.append((t, y, 1, 20000 + 100 * ti + yi))
    with Pool(a.procs) as pool:                                  # forked after the arrays are in place
        told_rows = pool.map(rs._job, [(x, y, i) for i, (x, y) in enumerate(pairs)], chunksize=1)
        told_self = pool.map(rs._job, [(m, m, 1000 + i) for i, m in enumerate(MINDS)], chunksize=1)
        found = dict(pool.map(rv._find, [("J", x, y, i) for i, (x, y) in enumerate(pairs)], chunksize=1))
        noth_self = pool.map(rl._job, [("J", m, m, 1000 + i) for i, m in enumerate(MINDS)], chunksize=1)
        imp_found = pool.map(rv._find_impostor, imp_jobs, chunksize=1)

    smin_t = min(r["s_dict_acc"] for r in told_self)
    smin_n = min(r["s_dict_acc"] for r in noth_self)
    res["recon"].update({"self_told_search_min": _r(smin_t), "self_told_nothing_search_min": _r(smin_n)})
    res["recon"]["ok"] = int(res["recon"]["rows_ok"] == 1 and smin_t >= 0.99 and smin_n >= 0.99)

    # 1. the told search
    X, sign = _pairs_summary(told_rows, "s_top1", "v0_top1")

    def mean(rows, f):
        return float(np.mean([r[f] for r in rows]))
    oracle = float(np.mean([rl.top_k(lib.decode_scores(pre[x][1], pre[y][1], ident))["top1"]
                            for (x, y) in pairs if FAMILY[x] != FAMILY[y]]))
    res["told"] = {"n_pairs": len(X), "top1": _r(mean(X, "s_top1")), "june_finder_top1": _r(mean(X, "v0_top1")),
                   "true_dictionary_top1": _r(oracle),
                   "top1_over_true_dictionary": _r(mean(X, "s_top1") / max(oracle, 1e-12)),
                   "dict_acc": _r(mean(X, "s_dict_acc")), "june_finder_dict_acc": _r(mean(X, "v0_dict_acc")),
                   "top5": _r(mean(X, "s_top5")), "within_kind": _r(mean(X, "s_within_kind")),
                   "pairs_dictionary_fully_right": int(sum(r["s_dict_acc"] == 1.0 for r in X)),
                   "pairs_at_or_above_half_true": int(sum(r["s_top1"] >= 0.5 * oracle for r in X)),
                   "top1_min": _r(min(r["s_top1"] for r in X), 4), **sign}

    # 2. the told-nothing search, and 3. the vote on its dictionaries
    P = {(x, y): found[("J", x, y)] for (x, y) in pairs}
    rng = np.random.default_rng([rv.SEED, 1])
    V = rv._arena("J", MINDS, P, NB, rng)
    rows = rv._read("J", MINDS, P, V)
    for r in rows:
        r["june_finder_top1"] = _r(rl.top_k(lib.decode_scores(pre[r["a"]][1], pre[r["b"]][1],
                                                              v0[(r["a"], r["b"])]))["top1"], 4)
    XN, sign_n = _pairs_summary(rows, "search_top1", "june_finder_top1")
    res["nothing"] = {"n_pairs": len(XN), "top1": _r(mean(XN, "search_top1")),
                      "june_finder_top1": _r(mean(XN, "june_finder_top1")), "true_dictionary_top1": _r(oracle),
                      "top1_over_true_dictionary": _r(mean(XN, "search_top1") / max(oracle, 1e-12)),
                      "dict_acc": _r(mean(XN, "search_dict_acc")),
                      "pairs_dictionary_fully_right": int(sum(r["search_dict_acc"] == 1.0 for r in XN)),
                      "pairs_at_or_above_half_true": int(sum(r["search_top1"] >= 0.5 * oracle for r in XN)),
                      "top1_min": _r(min(r["search_top1"] for r in XN), 4), **sign_n}
    XV, sV = rv._summ(rows)
    res["vote"] = rv._finish(sV, XV, NB)

    def third_family(x, y):
        return [c for c in MINDS if FAMILY[c] not in (FAMILY[x], FAMILY[y])]
    VL = rv._arena("J", MINDS, P, NB, rng, hops=third_family)
    XL, sL = rv._summ(rv._read("J", MINDS, P, VL))
    sL = rv._finish(sL, XL, NB)
    res["vote"]["third_family_hops_only"] = {k: sL[k] for k in ("vote_top1", "vote_dict_acc", "cert_coverage",
                                                                "cert_precision", "mean_share")}

    # 4. impostors
    seat = {t: {} for t in MINDS}
    for (t, _y, _side, _idx), (k, f) in zip(imp_jobs, imp_found):
        seat[t][k] = f
    real_share = {(r["a"], r["b"]): r["mean_share"] for r in rows}
    imp_rows = []
    for t in MINDS:
        P2 = dict(P)
        P2.update(seat[t])
        pr = [k for k in P2 if t in k]
        orders = {m: rng.permutation(NB) for m in MINDS}
        Vt = tv.vote(tv.hide(P2, orders), MINDS, NB, pairs=pr)
        for (x, y) in pr:
            imp_rows.append({"impostor": t, "a": x, "b": y, "mean_share": _r(Vt[(x, y)][1].mean()),
                             "real_mean_share": real_share[(x, y)],
                             "share_certified": _r((Vt[(x, y)][1] >= rv.TAU).mean(), 4)})
    real_x = [r["mean_share"] for r in XV]
    imp_all = [r["mean_share"] for r in imp_rows]
    res["vote"].update({
        "impostor_auc": _r(tv.auc(real_x, imp_all)), "impostor_pairs": len(imp_rows), "real_pairs": len(real_x),
        "real_share_min": _r(min(real_x)), "real_share_mean": _r(np.mean(real_x)),
        "impostor_share_max": _r(max(imp_all)), "impostor_share_mean": _r(np.mean(imp_all)),
        "impostor_below_its_real_pair": int(sum(r["mean_share"] < r["real_mean_share"] for r in imp_rows)),
        "impostor_anchors_certified": _r(np.mean([r["share_certified"] for r in imp_rows]))})

    # the same readings on June's arrays, from the committed receipts, for the write-up
    if not a.smoke:
        js = json.loads((HERE / "receipt_search.json").read_text(encoding="utf-8"))["result"]["S"]
        jl = json.loads((HERE / "receipt_landmarks.json").read_text(encoding="utf-8"))["result"]["J"]
        jv = json.loads((HERE / "receipt_vote.json").read_text(encoding="utf-8"))["result"]["J"]
        res["on_june_arrays"] = {"told_top1": js["top1"], "told_dict_acc": js["dict_acc"],
                                 "nothing_top1": jl["top1"], "nothing_dict_acc": jl["dict_acc"],
                                 "true_dictionary_top1": jl["true_dictionary_top1"],
                                 "vote_top1": jv["vote_top1"], "vote_dict_acc": jv["vote_dict_acc"],
                                 "cert_coverage": jv["cert_coverage"], "cert_precision": jv["cert_precision"],
                                 "impostor_auc": jv["impostor_auc"], "impostor_share_max": jv["impostor_share_max"],
                                 "real_share_min": jv["real_share_min"], "june_finder_top1": jl["june_top1"]}
    res["told_pairs"] = told_rows
    res["pairs"] = rows
    res["impostor_pairs"] = imp_rows

    from styxx.prereg_ci import rescore  # noqa: E402
    plan = (REPO / PREREG).read_text(encoding="utf-8")
    locked = ("run_clean_searches.py", "telepathy_vote.py", "run_vote.py", "telepathy_landmarks.py",
              "run_landmarks.py", "telepathy_search.py", "run_search.py", "telepathy_lib.py", "run.py")
    receipt = {"prereg": PREREG, "smoke": bool(a.smoke),
               "seeds": {"told": rs.SEED, "told_nothing": rl.SEED, "vote_and_impostors": rv.SEED},
               "arrays_sha256": None if a.smoke else rl._sha(CLEAN),
               "locked_sha256": {f: rl._sha(HERE / f) for f in locked},
               "versions": {"python": platform.python_version(), "numpy": np.__version__},
               "seconds": round(time.time() - t0, 1), "result": res}
    sc = rescore(plan, receipt)
    if sc["code"] is not None:
        print(f"run_clean_searches.py: the plan's table does not score this run: {sc['code']} {sc['detail']}",
              file=sys.stderr)
        return 2
    receipt.update(verdict=sc["verdict"], gates=sc["gates"], gates_sha256=sc["gates_sha256"])
    out = Path(a.out) if a.out else HERE / ("receipt_clean_searches_smoke.json" if a.smoke
                                            else "receipt_clean_searches.json")
    if out.exists() and not a.smoke:
        print(f"run_clean_searches.py: {out} exists; a committed receipt is not rewritten. Pass --out.",
              file=sys.stderr)
        return 2
    out.write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("recon", "told", "nothing", "vote")}, indent=1))
    print(f"\nverdict: {sc['verdict']}  gates {sc['gates']}  -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
