"""TELEPATHY v1, told nothing: the landmark search on two word sets.

    python papers/mind-instrument/telepathy-v1/run_landmarks.py --dev     same-family pairs only (development)
    python papers/mind-instrument/telepathy-v1/run_landmarks.py           the sealed run -> receipt_landmarks.json
    python papers/mind-instrument/telepathy-v1/run_landmarks.py --smoke   made-up worlds, code check only

Arena J: the June arrays (../telepathy_reps.npz): ten models, 96 anchors in 8 categories of 12, 96 probes.
Arena A: the August bank (papers/disjoint-worlds/_b31v2_pts*.npz, _b35b_ptsA_qwen3b.npz): five models, 462
hand-typed concepts read at the end of whole sentences; 392 anchors and 70 probes by b34v3's split (seed 343).
numpy only. Plan: PREREG_telepathy_v1_landmarks_2026_12_21.md.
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

import run as v1                    # noqa: E402
import telepathy_landmarks as lm    # noqa: E402
import telepathy_lib as lib         # noqa: E402
import telepathy_search as ts       # noqa: E402

PREREG = "papers/mind-instrument/telepathy-v1/PREREG_telepathy_v1_landmarks_2026_12_21.md"
SEED = 20261223
N_NULL = 1000
DW = REPO / "papers" / "disjoint-worlds"
A_FILES = {"Llama-3.2-3B": "_b31v2_ptsA.npz", "gemma-2-2b": "_b31v2_pts_gemma_2b.npz",
           "Llama-3.2-1B": "_b31v2_pts_llama_1b.npz", "Qwen2.5-1.5B": "_b31v2_pts_qwen_1p5b.npz",
           "Qwen2.5-3B": "_b35b_ptsA_qwen3b.npz"}
A_MINDS = list(A_FILES)
B34V3_SEED, N_PROBE = 343, 70               # run_b34v3.py: idx = default_rng(343).permutation(462); fin = idx[:70]
FAMILY = dict(v1.FAMILY)
_ARENA = {}                                 # arena -> {"pre": {model: (anchor D, probe-to-anchor D)}, "june": {...}}


def _r(x, nd=6):
    return None if x is None else round(float(x), nd)


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def profiles_split(R: np.ndarray, anchors, probes):
    """June's frame for any anchor/probe split: centre on the anchor mean, unit rows, Euclidean distances
    (computed from inner products, so 392 anchors fit in memory)."""
    R = np.asarray(R, dtype=np.float64)
    mu = R[anchors].mean(0)

    def prep(X):
        X = X - mu
        return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    b, p = prep(R[anchors]), prep(R[probes])
    Dbb = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * (b @ b.T)))
    np.fill_diagonal(Dbb, 0.0)
    Dpb = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * (p @ b.T)))
    return Dbb, Dpb


def top_k(S: np.ndarray) -> dict:
    truth = np.arange(S.shape[0])
    order = np.argsort(-S, axis=1)
    return {"top1": float((order[:, 0] == truth).mean()),
            "top5": float((order[:, :5] == truth[:, None]).any(1).mean())}


def load_arena_a(smoke=False):
    if smoke:
        r = np.random.default_rng(11)
        sizes = [40, 30, 25, 25, 20, 20, 15, 15, 12, 10, 10, 8, 6, 4]
        cents = r.standard_normal((len(sizes), 40))
        Z = np.concatenate([cents[i] + 0.6 * r.standard_normal((s, 40)) for i, s in enumerate(sizes)])
        Z = Z[r.permutation(len(Z))]
        reps = {}
        for m in A_MINDS:
            Q, _ = np.linalg.qr(r.standard_normal((40, 40)))
            reps[m] = (Z + 0.3 * r.standard_normal(Z.shape)) @ Q
        n = len(Z)
        idx = np.random.default_rng(B34V3_SEED).permutation(n)
        return reps, idx[40:], idx[:40]
    reps = {m: np.load(DW / f, allow_pickle=True)["pts"] for m, f in A_FILES.items()}
    idx = np.random.default_rng(B34V3_SEED).permutation(462)
    return reps, idx[N_PROBE:], idx[:N_PROBE]


def _job(arg):
    arena, x, y, idx = arg
    pre, june = _ARENA[arena]["pre"], _ARENA[arena]["june"]
    n = pre[x][0].shape[0]
    rng = np.random.default_rng([SEED, idx])
    sa, sb = rng.permutation(n), rng.permutation(n)             # hidden position p holds true anchor s[p]
    inv_b = np.argsort(sb)
    DA, DB = pre[x][0][sa][:, sa], pre[y][0][sb][:, sb]
    ident = np.arange(n)
    j_true = june.get((x, y))
    t = time.time()
    out = lm.search(DA, DB, [SEED, idx, 1], v0=(inv_b[j_true[sa]] if j_true is not None else None))
    found = np.empty(n, dtype=np.int64)
    found[sa] = sb[out["pi"]]
    A, B = ts.standardise(DA), ts.standardise(DB)
    rd = top_k(lib.decode_scores(pre[x][1], pre[y][1], found))
    orc = top_k(lib.decode_scores(pre[x][1], pre[y][1], ident))
    row = {"arena": arena, "a": x, "b": y, "xfam": FAMILY[x] != FAMILY[y],
           "s_top1": _r(rd["top1"], 4), "s_top5": _r(rd["top5"], 4),
           "s_dict_acc": _r((found == ident).mean(), 4),
           "oracle_top1": _r(orc["top1"], 4),
           "agreement_search": _r(out["agreement"]), "agreement_june": _r(out["agreement_june"]),
           "agreement_truth": _r(ts.agreement(A, B, inv_b[sa])),
           "chosen": out["chosen"], "chosen_k": out["chosen_k"], "seconds": round(time.time() - t, 1)}
    if j_true is not None:
        r0 = top_k(lib.decode_scores(pre[x][1], pre[y][1], j_true))
        row.update({"june_top1": _r(r0["top1"], 4), "june_dict_acc": _r((j_true == ident).mean(), 4)})
    return row


def _june_a(arg):
    x, y, idx = arg
    pre = _ARENA["A"]["pre"]
    n = pre[x][0].shape[0]
    perm = np.random.default_rng([SEED, 500 + idx]).permutation(n)       # the receiver's anchors hidden
    return (x, y), perm[lib.translate_v0(pre[x][0].astype(np.float32), pre[y][0][perm][:, perm].astype(np.float32))]


def _summ(rows, arena):
    X = [r for r in rows if r["arena"] == arena and r["xfam"]]

    def mean(f):
        return float(np.mean([r[f] for r in X]))
    names = sorted({r["a"] for r in X})
    by = {(r["a"], r["b"]): r for r in X}
    wins = losses = ties = 0
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            if (x, y) not in by:
                continue
            s = (by[(x, y)]["s_top1"] + by[(y, x)]["s_top1"]) / 2.0
            v = (by[(x, y)]["june_top1"] + by[(y, x)]["june_top1"]) / 2.0
            wins += int(s > v + 1e-12)
            losses += int(s < v - 1e-12)
            ties += int(abs(s - v) <= 1e-12)
    return {"n_pairs": len(X), "top1": _r(mean("s_top1")), "top5": _r(mean("s_top5")),
            "june_top1": _r(mean("june_top1")), "true_dictionary_top1": _r(mean("oracle_top1")),
            "top1_gain_over_june": _r(mean("s_top1") - mean("june_top1")),
            "top1_over_true_dictionary": _r(mean("s_top1") / max(mean("oracle_top1"), 1e-12)),
            "dict_acc": _r(mean("s_dict_acc")), "june_dict_acc": _r(mean("june_dict_acc")),
            "pairs_better": wins, "pairs_worse": losses, "pairs_tied": ties,
            "sign_p": _r(lib.sign_test_p(wins, losses)),
            "agreement_search": _r(mean("agreement_search")), "agreement_truth": _r(mean("agreement_truth")),
            "pairs_dictionary_fully_right": int(sum(r["s_dict_acc"] == 1.0 for r in X)),
            "pairs_search_agreement_above_truth": int(sum(
                r["agreement_search"] > r["agreement_truth"] + 1e-9 and r["s_dict_acc"] < 1.0 for r in X)),
            "pairs_chose_june": int(sum(r["chosen"].startswith("june") and "anneal" not in r["chosen"]
                                        for r in X))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    t0 = time.time()

    # arena J
    if a.smoke:
        repsJ = v1.smoke_world()
    else:
        z = np.load(v1.REPS)
        repsJ = {m: z[m] for m in v1.MINDS}
    preJ = {m: lib.profiles(repsJ[m]) for m in v1.MINDS}
    _ARENA["J"] = {"pre": preJ, "june": v1.v0_dictionaries(preJ)}
    # arena A
    repsA, anchors, probes = load_arena_a(a.smoke)
    preA = {m: profiles_split(repsA[m], anchors, probes) for m in A_MINDS}
    _ARENA["A"] = {"pre": preA, "june": {}}
    pairsA = [(x, y) for x in A_MINDS for y in A_MINDS if x != y]
    pairsJ = [(x, y) for x in v1.MINDS for y in v1.MINDS if x != y]
    if a.dev:
        pairsA = [(x, y) for (x, y) in pairsA if FAMILY[x] == FAMILY[y]]
        pairsJ = [(x, y) for (x, y) in pairsJ if FAMILY[x] == FAMILY[y]]
    with Pool(a.procs) as pool:
        _ARENA["A"]["june"].update(dict(pool.map(_june_a, [(x, y, i) for i, (x, y) in enumerate(pairsA)])))
    jobs = ([("A", x, y, 2000 + i) for i, (x, y) in enumerate(pairsA)]
            + [("J", x, y, i) for i, (x, y) in enumerate(pairsJ)])
    selfs = ([("A", m, m, 3000 + i) for i, m in enumerate(A_MINDS)]
             + [("J", m, m, 1000 + i) for i, m in enumerate(v1.MINDS)])
    with Pool(a.procs) as pool:                      # forked after _ARENA is filled
        rows = pool.map(_job, jobs, chunksize=1)
        self_rows = [] if a.dev else pool.map(_job, selfs, chunksize=1)

    if a.dev:
        for r in rows:
            print(f"{r['arena']} {r['a']:13s}->{r['b']:13s} june acc {r['june_dict_acc']:.2f} top1 {r['june_top1']:.2f}"
                  f" | search acc {r['s_dict_acc']:.2f} top1 {r['s_top1']:.2f} (true dict {r['oracle_top1']:.2f};"
                  f" {r['chosen']} k={r['chosen_k']}) | agreement {r['agreement_search']:.3f} truth "
                  f"{r['agreement_truth']:.3f} | {r['seconds']:.0f}s")
        for ar in ("A", "J"):
            rs = [r for r in rows if r["arena"] == ar]
            print("dev %s means: june acc %.4f top1 %.4f | search acc %.4f top1 %.4f" % (
                ar, np.mean([r["june_dict_acc"] for r in rs]), np.mean([r["june_top1"] for r in rs]),
                np.mean([r["s_dict_acc"] for r in rs]), np.mean([r["s_top1"] for r in rs])))
        return 0

    res = {}
    res["recon"] = v1.reconcile(preJ, _ARENA["J"]["june"]) if not a.smoke else {"ok": 1, "note": "made-up"}
    smin = min(r["s_dict_acc"] for r in self_rows)
    res["pipe"] = {"self_search_dictionary_min": _r(smin), "ok": int(smin >= 0.99),
                   "self_search_dictionary": {r["arena"] + ":" + r["a"]: r["s_dict_acc"] for r in self_rows}}
    res["J"] = _summ(rows, "J")
    res["A"] = _summ(rows, "A")
    # broken-channel null for arena A: each draw gives every cross-family pair a dictionary with no fixed point
    rng = np.random.default_rng([SEED, 9])
    XA = [(r["a"], r["b"]) for r in rows if r["arena"] == "A" and r["xfam"]]
    nA = preA[A_MINDS[0]][0].shape[0]
    null = np.empty(N_NULL)
    for d in range(N_NULL):
        null[d] = np.mean([top_k(lib.decode_scores(preA[x][1], preA[y][1], lib.derangement(nA, rng)))["top1"]
                           for (x, y) in XA])
    res["A"].update({"p_broken": _r(lib.null_p(res["A"]["top1"], null)), "broken_mean": _r(null.mean()),
                     "broken_max": _r(null.max()), "chance": _r(1.0 / len(probes)),
                     "n_anchors": int(len(anchors)), "n_probes": int(len(probes))})
    if not a.smoke:
        told = json.loads((HERE / "receipt_search.json").read_text(encoding="utf-8"))["result"]["S"]
        res["J"]["told_search_top1"] = told["top1"]
        res["J"]["told_search_dict_acc"] = told["dict_acc"]
    res["pairs"] = rows
    res["n_null"] = N_NULL

    from styxx.prereg_ci import rescore  # noqa: E402
    plan = (REPO / PREREG).read_text(encoding="utf-8")
    locked = ("telepathy_landmarks.py", "run_landmarks.py", "telepathy_search.py", "telepathy_lib.py", "run.py")
    receipt = {"prereg": PREREG, "smoke": bool(a.smoke), "seed": SEED,
               "arrays": ({} if a.smoke else {"J": _sha(v1.REPS), **{m: _sha(DW / f) for m, f in A_FILES.items()}}),
               "locked_sha256": {f: _sha(HERE / f) for f in locked},
               "versions": {"python": platform.python_version(), "numpy": np.__version__},
               "seconds": round(time.time() - t0, 1), "result": res}
    sc = rescore(plan, receipt)
    if sc["code"] is not None:
        print(f"run_landmarks.py: the plan's table does not score this run: {sc['code']} {sc['detail']}",
              file=sys.stderr)
        return 2
    receipt.update(verdict=sc["verdict"], gates=sc["gates"], gates_sha256=sc["gates_sha256"])
    out = Path(a.out) if a.out else HERE / ("receipt_landmarks_smoke.json" if a.smoke else "receipt_landmarks.json")
    if out.exists() and not a.smoke:
        print(f"run_landmarks.py: {out} exists; a committed receipt is not rewritten. Pass --out.", file=sys.stderr)
        return 2
    out.write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("recon", "pipe", "J", "A")}, indent=1))
    print(f"\nverdict: {sc['verdict']}  gates {sc['gates']}  -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
