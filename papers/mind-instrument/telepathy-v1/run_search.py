"""TELEPATHY v1, the search: does a two-level search reach past June's wall on cross-family pairs?

    python papers/mind-instrument/telepathy-v1/run_search.py --dev      same-family pairs only (development)
    python papers/mind-instrument/telepathy-v1/run_search.py            the sealed run -> receipt_search.json
    python papers/mind-instrument/telepathy-v1/run_search.py --smoke    a made-up world, code check only

Reads the committed June arrays. numpy only. Plan: PREREG_telepathy_v1_search_2026_12_21.md.
"""
from __future__ import annotations

import argparse
import hashlib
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

import run as v1                    # noqa: E402  (the sealed study's runner: lists, replay, reconciliation)
import telepathy_lib as lib         # noqa: E402
import telepathy_search as ts       # noqa: E402

PREREG = "papers/mind-instrument/telepathy-v1/PREREG_telepathy_v1_search_2026_12_21.md"
SEED = 20261222
NB = lib.NB
MINDS, FAMILY = v1.MINDS, v1.FAMILY
_PRE, _V0 = {}, {}


def _r(x, nd=6):
    return None if x is None else round(float(x), nd)


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _purity(lab, hidden) -> float:
    """Share of each found group that is one true category, averaged. Read for the report only."""
    return float(np.mean([np.bincount(hidden[lab == c] // lib.GROUP, minlength=ts.K).max() / lib.GROUP
                          for c in range(ts.K)]))


def _job(arg):
    x, y, idx = arg
    rng = np.random.default_rng([SEED, idx])
    sa, sb = rng.permutation(NB), rng.permutation(NB)           # hidden position p holds true anchor s[p]
    inv_b = np.argsort(sb)
    DA = _PRE[x][0][sa][:, sa]
    DB = _PRE[y][0][sb][:, sb]
    ident = np.arange(NB)
    v0_true = _V0[(x, y)] if x != y else None                    # the sealed study's dictionary, true order
    v0_hidden = inv_b[v0_true[sa]] if v0_true is not None else None
    t = time.time()
    out = ts.search(DA, DB, [SEED, idx, 1], v0=v0_hidden)
    found = np.empty(NB, dtype=np.int64)
    found[sa] = sb[out["pi"]]                                    # back to true order, for scoring only
    A, B = ts.standardise(DA), ts.standardise(DB)
    rd = lib.read_scores(lib.decode_scores(_PRE[x][1], _PRE[y][1], found))
    row = {"a": x, "b": y, "xfam": FAMILY[x] != FAMILY[y],
           "s_top1": _r(rd["top1"], 4), "s_top5": _r(rd["top5"], 4), "s_kind": _r(rd["kind"], 4),
           "s_within_kind": _r(rd["within_kind"], 4),
           "s_dict_acc": _r((found == ident).mean(), 4),
           "s_dict_kind_acc": _r((found // lib.GROUP == ident // lib.GROUP).mean(), 4),
           "agreement_search": _r(out["agreement"]), "agreement_v0": _r(out["agreement_v0"]),
           "agreement_truth": _r(ts.agreement(A, B, inv_b[sa])),
           "chosen": out["chosen"], "chosen_rank": out["chosen_rank"],
           "group_purity_a": _r(_purity(out["groups_a"], sa), 4),
           "group_purity_b": _r(_purity(out["groups_b"], sb), 4),
           "seconds": round(time.time() - t, 1)}
    if v0_true is not None:
        r0 = lib.read_scores(lib.decode_scores(_PRE[x][1], _PRE[y][1], v0_true))
        row.update({"v0_top1": _r(r0["top1"], 4), "v0_within_kind": _r(r0["within_kind"], 4),
                    "v0_dict_acc": _r((v0_true == ident).mean(), 4)})
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    t0 = time.time()
    if a.smoke:
        reps, info = v1.smoke_world(), {"path": "made-up world, run.smoke_world(seed=7)", "sha256": None}
    else:
        z = np.load(v1.REPS)
        reps = {m: z[m] for m in MINDS}
        info = {"path": "papers/mind-instrument/telepathy_reps.npz", "sha256": _sha(v1.REPS)}
    _PRE.update({m: lib.profiles(reps[m]) for m in MINDS})
    _V0.update(v1.v0_dictionaries(_PRE))

    pairs = [(x, y) for x in MINDS for y in MINDS if x != y]
    if a.dev:
        pairs = [(x, y) for (x, y) in pairs if FAMILY[x] == FAMILY[y]]
    jobs = [(x, y, i) for i, (x, y) in enumerate(pairs)]
    selfs = [(m, m, 1000 + i) for i, m in enumerate(MINDS)]
    with Pool(a.procs) as pool:
        rows = pool.map(_job, jobs)
        self_rows = [] if a.dev else pool.map(_job, selfs)

    if a.dev:
        for r in rows:
            print(f"{r['a']:13s}->{r['b']:13s} v0 acc {r['v0_dict_acc']:.2f} top1 {r['v0_top1']:.2f} | "
                  f"search acc {r['s_dict_acc']:.2f} top1 {r['s_top1']:.2f} ({r['chosen']}) | agreement "
                  f"{r['agreement_search']:.3f} truth {r['agreement_truth']:.3f}")
        print("dev means: v0 acc %.4f top1 %.4f | search acc %.4f top1 %.4f" % (
            np.mean([r["v0_dict_acc"] for r in rows]), np.mean([r["v0_top1"] for r in rows]),
            np.mean([r["s_dict_acc"] for r in rows]), np.mean([r["s_top1"] for r in rows])))
        return 0

    res = {}
    res["recon"] = v1.reconcile(_PRE, _V0) if not a.smoke else {"ok": 1, "note": "made-up world"}
    self_min = min(r["s_dict_acc"] for r in self_rows)
    res["pipe"] = {"self_search_dictionary_min": _r(self_min), "ok": int(self_min >= 0.99),
                   "self_search_dictionary": {r["a"]: r["s_dict_acc"] for r in self_rows}}
    X = [r for r in rows if r["xfam"]]
    by = {(r["a"], r["b"]): r for r in rows}

    def mean(f, rs=X):
        return float(np.mean([r[f] for r in rs]))
    wins = losses = ties = 0
    for i, x in enumerate(MINDS):
        for y in MINDS[i + 1:]:
            if FAMILY[x] == FAMILY[y]:
                continue
            s = (by[(x, y)]["s_top1"] + by[(y, x)]["s_top1"]) / 2.0
            v = (by[(x, y)]["v0_top1"] + by[(y, x)]["v0_top1"]) / 2.0
            wins += int(s > v + 1e-12)
            losses += int(s < v - 1e-12)
            ties += int(abs(s - v) <= 1e-12)
    res["S"] = {"top1": _r(mean("s_top1")), "v0_top1": _r(mean("v0_top1")),
                "top1_gain": _r(mean("s_top1") - mean("v0_top1")),
                "pairs_better": wins, "pairs_worse": losses, "pairs_tied": ties,
                "sign_p": _r(lib.sign_test_p(wins, losses)),
                "top5": _r(mean("s_top5")), "kind": _r(mean("s_kind")), "within_kind": _r(mean("s_within_kind")),
                "v0_within_kind": _r(mean("v0_within_kind")),
                "dict_acc": _r(mean("s_dict_acc")), "dict_kind_acc": _r(mean("s_dict_kind_acc")),
                "v0_dict_acc": _r(mean("v0_dict_acc")),
                "agreement_search": _r(mean("agreement_search")), "agreement_v0": _r(mean("agreement_v0")),
                "agreement_truth": _r(mean("agreement_truth")),
                "pairs_search_agreement_at_or_above_truth": int(sum(
                    r["agreement_search"] >= r["agreement_truth"] - 1e-9 for r in X)),
                "pairs_dictionary_fully_right": int(sum(r["s_dict_acc"] == 1.0 for r in X)),
                "pairs_chose_v0": int(sum(r["chosen"] == "v0" for r in X)),
                "group_purity_min": _r(min(min(r["group_purity_a"], r["group_purity_b"]) for r in rows)),
                "n_pairs": len(X)}
    S = [r for r in rows if not r["xfam"]]
    res["same_family"] = {"top1": _r(mean("s_top1", S)), "v0_top1": _r(mean("v0_top1", S)),
                          "dict_acc": _r(mean("s_dict_acc", S)), "v0_dict_acc": _r(mean("v0_dict_acc", S))}
    res["pairs"] = rows

    from styxx.prereg_ci import rescore  # noqa: E402
    plan = (REPO / PREREG).read_text(encoding="utf-8")
    receipt = {"prereg": PREREG, "smoke": bool(a.smoke), "reps": info, "seed": SEED,
               "locked_sha256": {f: _sha(HERE / f) for f in ("telepathy_lib.py", "telepathy_search.py",
                                                             "run.py", "run_search.py")},
               "versions": {"python": platform.python_version(), "numpy": np.__version__},
               "seconds": round(time.time() - t0, 1), "result": res}
    sc = rescore(plan, receipt)
    if sc["code"] is not None:
        print(f"run_search.py: the plan's table does not score this run: {sc['code']} {sc['detail']}",
              file=sys.stderr)
        return 2
    receipt.update(verdict=sc["verdict"], gates=sc["gates"], gates_sha256=sc["gates_sha256"])
    out = Path(a.out) if a.out else HERE / ("receipt_search_smoke.json" if a.smoke else "receipt_search.json")
    if out.exists() and not a.smoke:
        print(f"run_search.py: {out} exists; a committed receipt is not rewritten. Pass --out.", file=sys.stderr)
        return 2
    out.write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("recon", "pipe", "S", "same_family")}, indent=1))
    print(f"\nverdict: {sc['verdict']}  gates {sc['gates']}  -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
