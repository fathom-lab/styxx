"""TELEPATHY v1, the hub: is a crowd of models a better interlocutor than any one of them?

    python papers/mind-instrument/telepathy-v1/run_hub.py           the sealed run -> receipt_hub.json
    python papers/mind-instrument/telepathy-v1/run_hub.py --smoke   made-up worlds, code check only

For each model in turn (the newcomer) a hub is built from the models of every other family, with no labels:
their sealed pairwise dictionaries (receipt_landmarks.json, found again with the same seeds) are put to the
vote among themselves, every member is read into one member's order through the voted dictionaries, each
member then joins once more against the consensus of the others, and the hub's anchor distances are the
mean over members. The newcomer, which took no part in any of that, joins the hub by one search. Its
dictionary to every member is then the route through the hub.
numpy only. Plan: PREREG_telepathy_v1_hub_2026_12_21.md.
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
import run_vote as rv               # noqa: E402
import telepathy_hub as th          # noqa: E402
import telepathy_lib as lib         # noqa: E402
import telepathy_vote as tv         # noqa: E402

PREREG = "papers/mind-instrument/telepathy-v1/PREREG_telepathy_v1_hub_2026_12_21.md"
SEED = 20261225
J_SIZES = (1, 2, 3, 5, 7)           # hub sizes tried on the June words, besides the full pool
FAMILY = dict(v1.FAMILY)
_P = {}                             # arena -> {(a, b): sealed dictionary}


def _r(x, nd=6):
    return None if x is None else round(float(x), nd)


def _hub(arg):
    """One hub of `members` (in this order; members[0] gives the hub its order) and the newcomer's join."""
    arena, new, members, tag = arg
    pre = rl._ARENA[arena]["pre"]
    Ds = {m: pre[m][0] for m in members}
    n = pre[new][0].shape[0]
    ident = np.arange(n)
    k = len(members)
    seed = [SEED, tag]
    joins = {members[0]: ident.copy()}
    if k >= 2:
        rng = np.random.default_rng([SEED, tag, 7])
        orders = {m: rng.permutation(n) for m in members}
        Pm = {(a, b): _P[arena][(a, b)] for a in members for b in members if a != b}
        V = tv.vote(tv.hide(Pm, orders), members, n, pairs=[(b, members[0]) for b in members[1:]])
        for b in members[1:]:
            joins[b] = tv.unhide(V[(b, members[0])][0], b, members[0], orders)
        again = {}
        for i, b in enumerate(members):                 # every member joins the consensus of the others
            again[b] = th.join(Ds[b], th.consensus(Ds, joins, leave_out=b), seed + [i])
        joins = again
    C = th.consensus(Ds, joins)
    f = th.join(pre[new][0], C, seed + [99])
    return (arena, new, k), {"join": f, "joins": joins, "members": members}


def _top1(arena, a, b, pi):
    pre = rl._ARENA[arena]["pre"]
    return rl.top_k(lib.decode_scores(pre[a][1], pre[b][1], pi))["top1"]


def _arena_result(arena, names, hubs, pools, sizes_of):
    n = rl._ARENA[arena]["pre"][names[0]][0].shape[0]
    ident = np.arange(n)
    P = _P[arena]
    per_new, pair_rows = [], []
    for new in names:
        pool = pools[new]
        full = hubs[(arena, new, len(pool))]
        f = full["join"]
        joins = dict(full["joins"])
        joins[new] = f
        single = {b: float((P[(new, b)] == ident).mean()) for b in pool}
        row = {"newcomer": new, "pool": pool, "hub_join_acc": _r((f == ident).mean(), 4),
               "pairwise_acc_mean": _r(np.mean(list(single.values())), 4),
               "pairwise_acc_best": _r(max(single.values()), 4),
               "members_join_acc": _r(np.mean([(full["joins"][b] == ident).mean() for b in pool]), 4)}
        if sizes_of is not None:
            row["by_hub_size"] = {str(k): _r((hubs[(arena, new, k)]["join"] == ident).mean(), 4)
                                  for k in sizes_of(new)}
        hub_t, pw_t, or_t = [], [], []
        for b in pool:
            for (x, y) in ((new, b), (b, new)):
                r_hub = _top1(arena, x, y, th.route(joins, x, y))
                r_pw = _top1(arena, x, y, P[(x, y)])
                r_or = _top1(arena, x, y, ident)
                hub_t.append(r_hub)
                pw_t.append(r_pw)
                or_t.append(r_or)
                pair_rows.append({"arena": arena, "newcomer": new, "a": x, "b": y, "hub_top1": _r(r_hub, 4),
                                  "pairwise_top1": _r(r_pw, 4), "oracle_top1": _r(r_or, 4),
                                  "hub_dict_acc": _r((th.route(joins, x, y) == ident).mean(), 4),
                                  "pairwise_dict_acc": _r((P[(x, y)] == ident).mean(), 4)})
        row.update({"hub_top1": _r(np.mean(hub_t)), "pairwise_top1": _r(np.mean(pw_t)),
                    "true_dictionary_top1": _r(np.mean(or_t))})
        per_new.append(row)

    def mean(f):
        return float(np.mean([r[f] for r in per_new]))
    wins = sum(r["hub_top1"] > r["pairwise_top1"] + 1e-12 for r in per_new)
    losses = sum(r["hub_top1"] < r["pairwise_top1"] - 1e-12 for r in per_new)
    summary = {"n_newcomers": len(per_new), "n_routes": len(pair_rows),
               "hub_top1": _r(np.mean([r["hub_top1"] for r in pair_rows])),
               "pairwise_top1": _r(np.mean([r["pairwise_top1"] for r in pair_rows])),
               "true_dictionary_top1": _r(np.mean([r["oracle_top1"] for r in pair_rows])),
               "hub_dict_acc": _r(np.mean([r["hub_dict_acc"] for r in pair_rows])),
               "pairwise_dict_acc": _r(np.mean([r["pairwise_dict_acc"] for r in pair_rows])),
               "hub_join_acc": _r(mean("hub_join_acc")), "pairwise_acc_mean": _r(mean("pairwise_acc_mean")),
               "pairwise_acc_best": _r(mean("pairwise_acc_best")),
               "members_join_acc": _r(mean("members_join_acc")),
               "newcomers_better": int(wins), "newcomers_worse": int(losses),
               "newcomers_tied": int(len(per_new) - wins - losses),
               "sign_p": _r(lib.sign_test_p(int(wins), int(losses))),
               "newcomers_join_above_best_single": int(sum(r["hub_join_acc"] > r["pairwise_acc_best"] + 1e-12
                                                           for r in per_new))}
    summary["route_top1_gain"] = _r(summary["hub_top1"] - summary["pairwise_top1"])
    summary["join_minus_best_single"] = _r(summary["hub_join_acc"] - summary["pairwise_acc_best"])
    summary["join_minus_mean_single"] = _r(summary["hub_join_acc"] - summary["pairwise_acc_mean"])
    return summary, per_new, pair_rows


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
    with Pool(a.procs) as pool:
        rl._ARENA["A"]["june"].update(dict(pool.map(rl._june_a, [(x, y, i) for i, (x, y) in enumerate(pairsA)])))
    jobs = ([("A", x, y, 2000 + i) for i, (x, y) in enumerate(pairsA)]
            + [("J", x, y, i) for i, (x, y) in enumerate(pairsJ)])
    with Pool(a.procs) as pool:                                  # the sealed dictionaries, found again
        found = dict(pool.map(rv._find, jobs, chunksize=1))
    _P["J"] = {(x, y): found[("J", x, y)] for (x, y) in pairsJ}
    _P["A"] = {(x, y): found[("A", x, y)] for (x, y) in pairsA}

    res = {}
    if a.smoke:
        res["recon"] = {"ok": 1, "note": "made-up"}
    else:
        want = {(r["arena"], r["a"], r["b"]): r
                for r in json.loads((HERE / "receipt_landmarks.json").read_text(encoding="utf-8"))["result"]["pairs"]}
        eq = 0
        for arena in ("J", "A"):
            n = rl._ARENA[arena]["pre"][next(iter(rl._ARENA[arena]["pre"]))][0].shape[0]
            for (x, y), pi in _P[arena].items():
                w = want[(arena, x, y)]
                eq += int(abs(round(float((pi == np.arange(n)).mean()), 4) - w["s_dict_acc"]) < 1e-9
                          and abs(round(_top1(arena, x, y, pi), 4) - w["s_top1"]) < 1e-9)
        res["recon"] = {"rows": len(want), "rows_equal": int(eq), "ok": int(eq == len(want) == 110)}
        np.savez_compressed(HERE / "dictionaries_landmarks.npz",
                            **{f"{ar}|{x}|{y}": pi.astype(np.int16) for ar in ("J", "A")
                               for (x, y), pi in _P[ar].items()})

    rng = np.random.default_rng([SEED, 1])
    pools, tasks, tag = {"J": {}, "A": {}}, [], 0
    for arena, names in (("J", v1.MINDS), ("A", rl.A_MINDS)):
        for new in names:
            pool_ = [m for m in names if FAMILY[m] != FAMILY[new]]
            pool_ = [pool_[i] for i in rng.permutation(len(pool_))]
            pools[arena][new] = pool_
            sizes = sorted(set([k for k in J_SIZES if k < len(pool_)] + [len(pool_)])) if arena == "J" \
                else [len(pool_)]
            for k in sizes:
                tag += 1
                tasks.append((arena, new, pool_[:k], tag))
    tasks.sort(key=lambda t: -len(t[2]) * (16 if t[0] == "A" else 1))        # long tasks first
    with Pool(a.procs) as pool:                                  # forked after the dictionaries are in place
        hubs = dict(pool.map(_hub, tasks, chunksize=1))

    def j_sizes(new):
        p = len(pools["J"][new])
        return sorted(set([k for k in J_SIZES if k < p] + [p]))
    sJ, newJ, rowsJ = _arena_result("J", v1.MINDS, hubs, pools["J"], j_sizes)
    sA, newA, rowsA = _arena_result("A", rl.A_MINDS, hubs, pools["A"], None)
    curve = {}
    for k in J_SIZES:
        vals = [r["by_hub_size"][str(k)] for r in newJ if str(k) in r["by_hub_size"]]
        curve[str(k)] = {"newcomers": len(vals), "join_acc": _r(np.mean(vals))}
    curve["full"] = {"newcomers": len(newJ), "join_acc": sJ["hub_join_acc"]}
    sJ["join_acc_by_hub_size"] = curve
    res["J"], res["A"] = sJ, sA
    res["newcomers"] = newJ + newA
    res["routes"] = rowsJ + rowsA

    from styxx.prereg_ci import rescore  # noqa: E402
    plan = (REPO / PREREG).read_text(encoding="utf-8")
    locked = ("telepathy_hub.py", "run_hub.py", "telepathy_vote.py", "run_vote.py", "telepathy_landmarks.py",
              "run_landmarks.py", "telepathy_search.py", "telepathy_lib.py", "run.py")
    receipt = {"prereg": PREREG, "smoke": bool(a.smoke), "seed": SEED,
               "locked_sha256": {f: rl._sha(HERE / f) for f in locked},
               "versions": {"python": platform.python_version(), "numpy": np.__version__},
               "seconds": round(time.time() - t0, 1), "result": res}
    sc = rescore(plan, receipt)
    if sc["code"] is not None:
        print(f"run_hub.py: the plan's table does not score this run: {sc['code']} {sc['detail']}", file=sys.stderr)
        return 2
    receipt.update(verdict=sc["verdict"], gates=sc["gates"], gates_sha256=sc["gates_sha256"])
    out = Path(a.out) if a.out else HERE / ("receipt_hub_smoke.json" if a.smoke else "receipt_hub.json")
    if out.exists() and not a.smoke:
        print(f"run_hub.py: {out} exists; a committed receipt is not rewritten. Pass --out.", file=sys.stderr)
        return 2
    out.write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("recon", "J", "A")}, indent=1))
    print(f"\nverdict: {sc['verdict']}  gates {sc['gates']}  -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
