"""TELEPATHY v1, the network vote: do the models' dictionaries correct and certify each other?

    python papers/mind-instrument/telepathy-v1/run_vote.py           the sealed run -> receipt_vote.json
    python papers/mind-instrument/telepathy-v1/run_vote.py --smoke   made-up worlds, code check only

The dictionaries voted on are the ones the told-nothing search found in `receipt_landmarks.json`: they are
found again here with the same seeds and checked against that receipt row for row. Then every pair's
dictionary is put to the vote of the whole network (`telepathy_vote.py`), in private orders, and read.
On the June words, each model in turn is also replaced by an impostor: the same model holding the 96 probe
words in place of the 96 anchor words (other words, in 8 other categories of 12).
numpy only. Plan: PREREG_telepathy_v1_vote_2026_12_21.md.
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
import telepathy_vote as tv         # noqa: E402

PREREG = "papers/mind-instrument/telepathy-v1/PREREG_telepathy_v1_vote_2026_12_21.md"
SEED = 20261224
TAU = 0.75                          # an anchor is "certified" when at least this share of the opinions agree
TAUS = (0.5, 0.75, 0.9, 1.0)
MIN_KEEP = 8                        # a message cut to certified anchors needs at least this many of them
FAMILY = dict(v1.FAMILY)
_IMP = {}                           # model -> the impostor's anchor distance matrix (June words)


def _r(x, nd=6):
    return None if x is None else round(float(x), nd)


def _find(arg):
    """One dictionary of receipt_landmarks.json, found again: run_landmarks._job's draws, same seeds."""
    arena, x, y, idx = arg
    pre, june = rl._ARENA[arena]["pre"], rl._ARENA[arena]["june"]
    n = pre[x][0].shape[0]
    rng = np.random.default_rng([rl.SEED, idx])
    sa, sb = rng.permutation(n), rng.permutation(n)
    inv_b = np.argsort(sb)
    DA, DB = pre[x][0][sa][:, sa], pre[y][0][sb][:, sb]
    j_true = june[(x, y)]
    out = lm.search(DA, DB, [rl.SEED, idx, 1], v0=inv_b[j_true[sa]])
    found = np.empty(n, dtype=np.int64)
    found[sa] = sb[out["pi"]]
    return (arena, x, y), found


def _find_impostor(arg):
    """A dictionary between an impostor and a real model, both in hidden orders. side 0: impostor sends."""
    t, y, side, idx = arg
    DI, DY = _IMP[t], rl._ARENA["J"]["pre"][y][0]
    DA, DB = (DI, DY) if side == 0 else (DY, DI)
    n = DA.shape[0]
    rng = np.random.default_rng([SEED, idx])
    sa, sb = rng.permutation(n), rng.permutation(n)
    out = lm.search(DA[sa][:, sa], DB[sb][:, sb], [SEED, idx, 1])
    found = np.empty(n, dtype=np.int64)
    found[sa] = sb[out["pi"]]
    return ((t, y) if side == 0 else (y, t)), found


def _read(arena, names, P, V, tau=TAU):
    """Per ordered pair: the search's and the vote's dictionaries, decoded, and the vote shares."""
    pre = rl._ARENA[arena]["pre"]
    n = pre[names[0]][0].shape[0]
    ident = np.arange(n)
    rows = []
    for (a, b) in P:
        pi, share, tot = V[(a, b)]
        keep = share >= tau
        s_top1 = rl.top_k(lib.decode_scores(pre[a][1], pre[b][1], P[(a, b)]))["top1"]
        v_top1 = rl.top_k(lib.decode_scores(pre[a][1], pre[b][1], pi))["top1"]
        o_top1 = rl.top_k(lib.decode_scores(pre[a][1], pre[b][1], ident))["top1"]
        c_top1 = (rl.top_k(tv.decode_subset(pre[a][1], pre[b][1], pi, keep))["top1"]
                  if keep.sum() >= MIN_KEEP else v_top1)
        right = pi == ident
        rows.append({"arena": arena, "a": a, "b": b, "xfam": FAMILY[a] != FAMILY[b], "opinions": int(tot),
                     "search_dict_acc": _r((P[(a, b)] == ident).mean(), 4), "search_top1": _r(s_top1, 4),
                     "vote_dict_acc": _r(right.mean(), 4), "vote_top1": _r(v_top1, 4),
                     "oracle_top1": _r(o_top1, 4), "certified_only_top1": _r(c_top1, 4),
                     "mean_share": _r(share.mean()),
                     "n_certified": int(keep.sum()), "n_certified_right": int((right & keep).sum()),
                     "by_tau": {str(t): [int((share >= t).sum()), int((right & (share >= t)).sum())]
                                for t in TAUS}})
    return rows


def _summ(rows):
    """Means over the cross-family ordered pairs of one word set."""
    X = [r for r in rows if r["xfam"]]

    def mean(f):
        return float(np.mean([r[f] for r in X]))
    names = sorted({r["a"] for r in X})
    by = {(r["a"], r["b"]): r for r in X}
    wins = losses = ties = 0
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            if (x, y) not in by:
                continue
            s = (by[(x, y)]["vote_top1"] + by[(y, x)]["vote_top1"]) / 2.0
            v = (by[(x, y)]["search_top1"] + by[(y, x)]["search_top1"]) / 2.0
            wins += int(s > v + 1e-12)
            losses += int(s < v - 1e-12)
            ties += int(abs(s - v) <= 1e-12)
    table = {}
    for t in TAUS:
        got = sum(r["by_tau"][str(t)][0] for r in X)
        hit = sum(r["by_tau"][str(t)][1] for r in X)
        table[str(t)] = {"certified": got, "right": hit, "precision": _r(hit / got) if got else None}
    return X, {"n_pairs": len(X), "search_top1": _r(mean("search_top1")), "vote_top1": _r(mean("vote_top1")),
               "top1_gain_vote": _r(mean("vote_top1") - mean("search_top1")),
               "true_dictionary_top1": _r(mean("oracle_top1")),
               "certified_only_top1": _r(mean("certified_only_top1")),
               "search_dict_acc": _r(mean("search_dict_acc")), "vote_dict_acc": _r(mean("vote_dict_acc")),
               "pairs_better": wins, "pairs_worse": losses, "pairs_tied": ties,
               "sign_p": _r(lib.sign_test_p(wins, losses)),
               "pairs_vote_dictionary_fully_right": int(sum(r["vote_dict_acc"] == 1.0 for r in X)),
               "share_accuracy_spearman": _r(tv.spearman([r["mean_share"] for r in X],
                                                         [r["vote_dict_acc"] for r in X])),
               "mean_share": _r(mean("mean_share")), "by_tau": table}


def _arena(arena, names, P, n, rng, hops=None):
    """Vote in private orders, read in true order."""
    orders = {m: rng.permutation(n) for m in names}
    H = tv.hide(P, orders)
    V = {k: (tv.unhide(pi, k[0], k[1], orders), share[np.argsort(orders[k[0]])], tot)
         for k, (pi, share, tot) in tv.vote(H, names, n, hops=hops).items()}
    return V


def _finish(summary, rows_x, n):
    got = summary["by_tau"][str(TAU)]["certified"]
    hit = summary["by_tau"][str(TAU)]["right"]
    total = len(rows_x) * n
    summary["cert_tau"] = TAU
    summary["cert_coverage"] = _r(got / total)
    summary["cert_precision"] = _r(hit / got) if got else 0.0
    wrong_below = sum((n - r["n_certified"]) - (round(r["vote_dict_acc"] * n) - r["n_certified_right"])
                      for r in rows_x)
    below = total - got
    summary["uncertified_accuracy"] = _r(1.0 - wrong_below / below) if below else None
    summary["cert_ok"] = int(summary["cert_precision"] >= 0.95 and summary["cert_coverage"] >= 0.2)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    t0 = time.time()

    if a.smoke:
        repsJ = v1.smoke_world()
    else:
        z = np.load(v1.REPS)
        repsJ = {m: z[m] for m in v1.MINDS}
    preJ = {m: lib.profiles(repsJ[m]) for m in v1.MINDS}
    rl._ARENA["J"] = {"pre": preJ, "june": v1.v0_dictionaries(preJ)}
    repsA, anchors, probes = rl.load_arena_a(a.smoke)
    preA = {m: rl.profiles_split(repsA[m], anchors, probes) for m in rl.A_MINDS}
    rl._ARENA["A"] = {"pre": preA, "june": {}}
    pairsA = [(x, y) for x in rl.A_MINDS for y in rl.A_MINDS if x != y]
    pairsJ = [(x, y) for x in v1.MINDS for y in v1.MINDS if x != y]
    for m in v1.MINDS:                                           # impostor: probe words in the anchors' place
        R = np.asarray(repsJ[m])
        _IMP[m] = lib.profiles(np.concatenate([R[lib.NB:], R[:lib.NB]]))[0]
    with Pool(a.procs) as pool:
        rl._ARENA["A"]["june"].update(dict(pool.map(rl._june_a, [(x, y, i) for i, (x, y) in enumerate(pairsA)])))
    jobs = ([("A", x, y, 2000 + i) for i, (x, y) in enumerate(pairsA)]
            + [("J", x, y, i) for i, (x, y) in enumerate(pairsJ)])
    imp_jobs = []
    for ti, t in enumerate(v1.MINDS):
        for yi, y in enumerate(v1.MINDS):
            if y != t:
                imp_jobs.append((t, y, 0, 10000 + 100 * ti + yi))
                imp_jobs.append((t, y, 1, 20000 + 100 * ti + yi))
    with Pool(a.procs) as pool:                                  # forked after the arenas are filled
        found = dict(pool.map(_find, jobs, chunksize=1))
        imp_found = pool.map(_find_impostor, imp_jobs, chunksize=1)
    PJ = {(x, y): found[("J", x, y)] for (x, y) in pairsJ}
    PA = {(x, y): found[("A", x, y)] for (x, y) in pairsA}
    nJ, nA = lib.NB, len(anchors)
    rng = np.random.default_rng([SEED, 1])

    res = {}
    VJ = _arena("J", v1.MINDS, PJ, nJ, rng)
    VA = _arena("A", rl.A_MINDS, PA, nA, rng)
    rowsJ = _read("J", v1.MINDS, PJ, VJ)
    rowsA = _read("A", rl.A_MINDS, PA, VA)

    # the dictionaries are the sealed run's: every row of receipt_landmarks.json, found again
    if a.smoke:
        res["recon"] = {"ok": 1, "note": "made-up"}
    else:
        want = {(r["arena"], r["a"], r["b"]): r
                for r in json.loads((HERE / "receipt_landmarks.json").read_text(encoding="utf-8"))["result"]["pairs"]}
        eq = sum(abs(r["search_dict_acc"] - want[(r["arena"], r["a"], r["b"])]["s_dict_acc"]) < 1e-9
                 and abs(r["search_top1"] - want[(r["arena"], r["a"], r["b"])]["s_top1"]) < 1e-9
                 for r in rowsJ + rowsA)
        res["recon"] = {"rows": len(rowsJ) + len(rowsA), "rows_equal": int(eq),
                        "ok": int(eq == len(rowsJ) + len(rowsA) == len(want))}

    XJ, sJ = _summ(rowsJ)
    XA, sA = _summ(rowsA)
    res["J"] = _finish(sJ, XJ, nJ)
    res["A"] = _finish(sA, XA, nA)

    # June words, hops only through models of a third family
    def third_family(x, y):
        return [c for c in v1.MINDS if FAMILY[c] not in (FAMILY[x], FAMILY[y])]
    VL = _arena("J", v1.MINDS, PJ, nJ, rng, hops=third_family)
    XL, sL = _summ(_read("J", v1.MINDS, PJ, VL))
    sL = _finish(sL, XL, nJ)
    res["J"]["third_family_hops_only"] = {k: sL[k] for k in ("vote_top1", "vote_dict_acc", "cert_coverage",
                                                             "cert_precision", "mean_share")}

    # impostors: each June model in turn holds the probe words; its 18 dictionaries are put to the vote
    seat_dicts = {t: {} for t in v1.MINDS}
    imp_rows = []
    for (t, _y, _side, _idx), (k, f) in zip(imp_jobs, imp_found):
        seat_dicts[t][k] = f
    real_share = {(r["a"], r["b"]): r["mean_share"] for r in rowsJ}
    for t in v1.MINDS:
        P2 = dict(PJ)
        P2.update(seat_dicts[t])
        pairs = [k for k in P2 if t in k]
        orders = {m: rng.permutation(nJ) for m in v1.MINDS}
        Vt = tv.vote(tv.hide(P2, orders), v1.MINDS, nJ, pairs=pairs)
        for (x, y) in pairs:
            imp_rows.append({"impostor": t, "a": x, "b": y, "xfam": FAMILY[x] != FAMILY[y],
                             "mean_share": _r(Vt[(x, y)][1].mean()), "real_mean_share": real_share[(x, y)],
                             "share_certified": _r((Vt[(x, y)][1] >= TAU).mean(), 4)})
    real_x = [r["mean_share"] for r in XJ]
    imp_all = [r["mean_share"] for r in imp_rows]
    res["J"].update({
        "impostor_auc": _r(tv.auc(real_x, imp_all)),
        "impostor_pairs": len(imp_rows), "real_pairs": len(real_x),
        "real_share_min": _r(min(real_x)), "real_share_mean": _r(np.mean(real_x)),
        "impostor_share_max": _r(max(imp_all)), "impostor_share_mean": _r(np.mean(imp_all)),
        "impostor_below_its_real_pair": int(sum(r["mean_share"] < r["real_mean_share"] for r in imp_rows)),
        "impostor_anchors_certified": _r(np.mean([r["share_certified"] for r in imp_rows])),
        "real_pairs_at_or_below_impostor_max": int(sum(v <= max(imp_all) for v in real_x))})
    res["pairs"] = rowsJ + rowsA
    res["impostor_pairs"] = imp_rows

    from styxx.prereg_ci import rescore  # noqa: E402
    plan = (REPO / PREREG).read_text(encoding="utf-8")
    locked = ("telepathy_vote.py", "run_vote.py", "telepathy_landmarks.py", "run_landmarks.py",
              "telepathy_search.py", "telepathy_lib.py", "run.py")
    receipt = {"prereg": PREREG, "smoke": bool(a.smoke), "seed": SEED,
               "locked_sha256": {f: rl._sha(HERE / f) for f in locked},
               "versions": {"python": platform.python_version(), "numpy": np.__version__},
               "seconds": round(time.time() - t0, 1), "result": res}
    sc = rescore(plan, receipt)
    if sc["code"] is not None:
        print(f"run_vote.py: the plan's table does not score this run: {sc['code']} {sc['detail']}", file=sys.stderr)
        return 2
    receipt.update(verdict=sc["verdict"], gates=sc["gates"], gates_sha256=sc["gates_sha256"])
    out = Path(a.out) if a.out else HERE / ("receipt_vote_smoke.json" if a.smoke else "receipt_vote.json")
    if out.exists() and not a.smoke:
        print(f"run_vote.py: {out} exists; a committed receipt is not rewritten. Pass --out.", file=sys.stderr)
        return 2
    out.write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("recon", "J", "A")}, indent=1))
    print(f"\nverdict: {sc['verdict']}  gates {sc['gates']}  -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
