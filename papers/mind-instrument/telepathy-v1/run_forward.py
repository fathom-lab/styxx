"""TELEPATHY v1, the forward test: models and words nobody has read, scored against a plan sealed first.

    python papers/mind-instrument/telepathy-v1/run_forward.py           the sealed run -> receipt_forward.json
    python papers/mind-instrument/telepathy-v1/run_forward.py --smoke   made-up world, code check only

Reads `reps_fresh.npz` and `extract_fresh_meta.json` (written by `extract_reps_fresh.py` on a machine with
the models) and the committed `reps_clean.npz`. Sixteen models at most: June's ten and up to six of
families June's study never held. Three word sets of 96 anchors and 96 probes: J, June's words; N, new
kinds; R, words drawn by seed from the lab's recorded pool.

For every ordered pair of models on every word set, the told-nothing search (`telepathy_landmarks.search`,
unchanged) finds a dictionary from the two anchor distance tables in hidden orders. The network vote
(`telepathy_vote.vote`, unchanged) is read as in the vote study. Impostors are models holding their probe
words in the place of their anchor words. A fixed line on a pair's mean share, set from the clean run
before this one, sorts honest pairs from impostor pairs.
numpy only. Plan: PREREG_telepathy_v1_forward_2026_12_22.md.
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

import extract_reps_fresh as xf     # noqa: E402  (imports no torch at module level)
import fresh_words as fw            # noqa: E402
import run as v1                    # noqa: E402
import run_landmarks as rl          # noqa: E402
import run_vote as rv               # noqa: E402
import telepathy_landmarks as lm    # noqa: E402
import telepathy_lib as lib         # noqa: E402
import telepathy_vote as tv         # noqa: E402

PREREG = "papers/mind-instrument/telepathy-v1/PREREG_telepathy_v1_forward_2026_12_22.md"
FRESH = HERE / "reps_fresh.npz"
FRESH_META = HERE / "extract_fresh_meta.json"
CLEAN = HERE / "reps_clean.npz"
SEED = 20261225
CODE = {"J": 1, "N": 2, "R": 3}
NB = lib.NB
MIN_NEW = 4                         # new models that must be present, each of its own new family
# The fixed line on a pair's mean share. Set before this run from `receipt_clean_searches.json`: half way
# between the lowest honest cross-family pair (0.768519) and the highest impostor pair (0.385417).
LINE = 0.577
CONTROL_TABLE_TOL = 0.01            # largest allowed difference between the two extractions' distance tables
OLD = list(v1.MINDS)
NEW_ALL = [n for n, _, _ in xf.NEW]
FAMILY = dict(v1.FAMILY)
FAMILY.update(xf.NEW_FAMILY)

_PRE = {}                           # arena -> model -> (anchor distance table, probe-to-anchor distances)
_IMP = {}                           # arena -> model -> the impostor's anchor distance table


def _r(x, nd=6):
    return None if x is None else round(float(x), nd)


def _init(pre, imp):
    _PRE.update(pre)
    _IMP.update(imp)


def _hidden(DA, DB, seed, use_v0):
    """One search between two distance tables, both in hidden orders. Returns the dictionary in true order."""
    n = DA.shape[0]
    rng = np.random.default_rng(seed)
    sa, sb = rng.permutation(n), rng.permutation(n)
    A, B = DA[sa][:, sa], DB[sb][:, sb]
    v0 = lib.translate_v0(A, B) if use_v0 else None              # June's finder, as one of the search's starts
    out = lm.search(A, B, list(seed) + [1], v0=v0)
    found = np.empty(n, dtype=np.int64)
    found[sa] = sb[out["pi"]]
    return found


def _find(arg):
    arena, x, y, idx = arg
    return _hidden(_PRE[arena][x][0], _PRE[arena][y][0], [SEED, CODE[arena], idx], True)


def _find_impostor(arg):
    """side 0: the impostor sends. As in the vote study, the search gets no start from June's finder here."""
    arena, t, y, side, idx = arg
    DI, DY = _IMP[arena][t], _PRE[arena][y][0]
    DA, DB = (DI, DY) if side == 0 else (DY, DI)
    return _hidden(DA, DB, [SEED, 10 + CODE[arena], idx], False)


def smoke_world(seed=7):
    """Eight made-up 'models' (five 'old', three 'new') on three made-up word sets. J and N: 8 + 8 clusters
    of 12. R: no clusters, shared directions of unequal strength. The 'new' models are noisier."""
    r = np.random.default_rng(seed)
    names = OLD[:5] + NEW_ALL[:3]                                # eight, to keep the code check short
    Z = {}
    for s in ("J", "N"):
        cents = r.standard_normal((16, 40))
        Z[s] = np.repeat(cents, 12, 0) + 0.6 * r.standard_normal((192, 40))
    Z["R"] = r.standard_normal((192, 40)) * np.linspace(2.0, 0.4, 40)[None, :]
    reps = {s: {} for s in Z}
    for m in names:
        Q, _ = np.linalg.qr(r.standard_normal((40, 40)))
        noise = 0.3 if m in OLD else 0.4
        for s in Z:
            reps[s][m] = ((Z[s] + noise * r.standard_normal(Z[s].shape)) @ Q).astype(np.float32)
    return reps, names


def load():
    """(reps: arena -> model -> 192 x d, the models in order, the control block)."""
    z = np.load(FRESH)
    clean = np.load(CLEAN)
    meta = json.loads(FRESH_META.read_text(encoding="utf-8"))
    new = [n for n in NEW_ALL if all(f"{s}|{n}" in z.files for s in ("J", "N", "R"))]
    old_ok = all(f"N|{n}" in z.files and f"R|{n}" in z.files and f"P|J|{n}" in z.files for n in OLD)
    names = OLD + new
    reps = {"J": {}, "N": {}, "R": {}}
    worst = None
    if old_ok:
        worst = 0.0
        for n in OLD:
            reps["J"][n] = clean[n]                              # the clean run's own arrays, as scored there
            want = np.stack(lib.profiles(clean[n]))
            worst = max(worst, float(np.abs(want - z[f"P|J|{n}"]).max()))
            reps["N"][n] = z[f"N|{n}"].astype(np.float64)
            reps["R"][n] = z[f"R|{n}"].astype(np.float64)
        for n in new:
            for s in ("J", "N", "R"):
                reps[s][n] = z[f"{s}|{n}"].astype(np.float64)
    sets = fw.word_sets()
    words_ok = all(meta.get("words_sha256", {}).get(s) == fw.sha(sets[s]) for s in ("J", "N", "R"))
    finite = old_ok and all(np.isfinite(reps[s][n]).all() for s in reps for n in names)
    control = {"old_models_present": int(old_ok), "new_models": new, "n_new_models": len(new),
               "new_models_failed": sorted(meta.get("failed", {})),
               "extraction_control_ok": int(bool(meta.get("control_ok"))),
               "partial_extraction": int(bool(meta.get("partial"))),
               "words_match_the_plan": int(words_ok), "arrays_finite": int(bool(finite)),
               "june_tables_largest_difference": _r(worst),
               "june_tables_match_the_clean_run": int(worst is not None and worst <= CONTROL_TABLE_TOL),
               "fresh_arrays_sha256": hashlib.sha256(FRESH.read_bytes()).hexdigest(),
               "clean_arrays_sha256": hashlib.sha256(CLEAN.read_bytes()).hexdigest()}
    control["inputs_ok"] = int(old_ok and len(new) >= MIN_NEW and control["extraction_control_ok"] == 1
                               and control["partial_extraction"] == 0 and words_ok and bool(finite)
                               and control["june_tables_match_the_clean_run"] == 1)
    return reps, names, control


def _cell(rows, n=NB):
    """Readings over the cross-family ordered pairs of `rows` (rows of run_vote._read)."""
    X = [r for r in rows if r["xfam"]]
    if not X:
        return {"n_pairs": 0}

    def mean(f):
        return float(np.mean([r[f] for r in X]))
    got = sum(r["n_certified"] for r in X)
    hit = sum(r["n_certified_right"] for r in X)
    true = mean("oracle_top1")
    return {"n_pairs": len(X), "top1": _r(mean("search_top1")), "true_dictionary_top1": _r(true),
            "top1_over_true_dictionary": _r(mean("search_top1") / max(true, 1e-12)),
            "dict_acc": _r(mean("search_dict_acc")), "top1_min": _r(min(r["search_top1"] for r in X), 4),
            "pairs_at_or_above_half_true": int(sum(r["search_top1"] >= 0.5 * true for r in X)),
            "pairs_dictionary_fully_right": int(sum(r["search_dict_acc"] == 1.0 for r in X)),
            "vote_top1": _r(mean("vote_top1")), "top1_gain_vote": _r(mean("vote_top1") - mean("search_top1")),
            "vote_dict_acc": _r(mean("vote_dict_acc")), "mean_share": _r(mean("mean_share")),
            "share_min": _r(min(r["mean_share"] for r in X)),
            "certified": int(got), "certified_right": int(hit), "cert_coverage": _r(got / (len(X) * n)),
            "cert_precision": _r(hit / got) if got else 0.0}


def _phase(pool, cache, name, fn, jobs, stamp):
    """One batch of searches. With --cache, a finished batch is kept and read back on a rerun; every job's
    draws come from its own seed, so a batch read back is the batch a whole rerun would find. `stamp` names
    the arrays, so a batch found on other arrays is never read back."""
    tag = hashlib.sha256(json.dumps([stamp, jobs]).encode("utf-8")).hexdigest()
    f = None if cache is None else Path(cache) / f"{name}.npz"
    if f is not None and f.exists():
        z = np.load(f)
        if str(z["tag"]) == tag:
            return list(z["out"])
    out = pool.map(fn, [tuple(j) for j in jobs], chunksize=1)
    if f is not None:
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, tag=np.array(tag), out=np.stack(out))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--cache", default=None, help="a directory for finished batches of searches")
    a = ap.parse_args()
    t0 = time.time()

    if a.smoke:
        reps, names = smoke_world()
        control = {"inputs_ok": 1, "note": "made-up", "new_models": [m for m in names if m in NEW_ALL]}
    else:
        reps, names, control = load()
    new = [m for m in names if m in NEW_ALL]
    res = {"control": control}
    if not a.smoke and control["inputs_ok"] != 1:
        control["ok"] = 0                                        # nothing else is computed or read
        for k in ("models", "kinds", "drawn"):
            res[k] = {"not_computed": 1, "top1_over_true_dictionary": 0.0}
        res["network"] = {"not_computed": 1, "top1_gain_vote": 0.0, "cert_ok": 0, "line_balanced_accuracy": 0.0}
        return _write(a, res, t0, {})

    arenas = ("J", "N", "R")
    pre = {s: {m: lib.profiles(np.asarray(reps[s][m])) for m in names} for s in arenas}
    imp = {s: {m: lib.profiles(np.concatenate([np.asarray(reps[s][m])[NB:], np.asarray(reps[s][m])[:NB]]))[0]
               for m in names} for s in ("J", "N")}
    _init(pre, imp)
    for s in arenas:
        rl._ARENA[s] = {"pre": pre[s], "june": {}}               # run_vote._read reads the tables from here
    rv.FAMILY.update(FAMILY)

    pairs = [(x, y) for x in names for y in names if x != y]
    find_jobs = {s: [[s, x, y, i] for i, (x, y) in enumerate(pairs)] for s in arenas}
    self_jobs = ([["J", m, m, 5000 + names.index(m)] for m in new]
                 + [["N", m, m, 5000 + names.index(m)] for m in names])
    imp_jobs = {"J": [], "N": []}
    for s, who in (("J", new), ("N", names)):
        for t in who:
            for y in names:
                if y != t:
                    for side in (0, 1):
                        imp_jobs[s].append([s, t, y, side, 1000 * names.index(t) + 10 * names.index(y) + side])
    stamp = "made-up" if a.smoke else [control["fresh_arrays_sha256"], control["clean_arrays_sha256"]]
    with Pool(a.procs, initializer=_init, initargs=(pre, imp)) as pool:
        found = {s: _phase(pool, a.cache, f"find_{s}", _find, find_jobs[s], stamp) for s in arenas}
        selfs = _phase(pool, a.cache, "self", _find, self_jobs, stamp)
        imps = {s: _phase(pool, a.cache, f"impostor_{s}", _find_impostor, imp_jobs[s], stamp)
                for s in ("J", "N")}

    ident = np.arange(NB)
    self_acc = [float((pi == ident).mean()) for pi in selfs]
    control.update({"self_recovery_min": _r(min(self_acc)), "self_recovery_n": len(self_acc)})
    control["ok"] = int(control["inputs_ok"] == 1 and min(self_acc) >= 0.99)

    # the vote on every word set, in private orders, read in true order
    rng = np.random.default_rng([SEED, 99])
    P, rows = {}, {}
    for s in arenas:
        P[s] = {(x, y): found[s][i] for i, (x, y) in enumerate(pairs)}
        V = rv._arena(s, names, P[s], NB, rng)
        rows[s] = rv._read(s, names, P[s], V)
        for r in rows[s]:
            r["new"] = bool(r["a"] in new or r["b"] in new)
            r["both_new"] = bool(r["a"] in new and r["b"] in new)

    j_new = [r for r in rows["J"] if r["new"]]
    res["models"] = _cell(j_new)                                 # new models, June's words
    res["kinds"] = _cell(rows["N"])                              # every model, the new kinds
    res["drawn"] = _cell(rows["R"])                              # every model, the drawn words
    res["breakdown"] = {
        "J_old_with_old": _cell([r for r in rows["J"] if not r["new"]]),
        "J_new_with_old": _cell([r for r in rows["J"] if r["new"] and not r["both_new"]]),
        "J_new_with_new": _cell([r for r in rows["J"] if r["both_new"]]),
        "N_old_with_old": _cell([r for r in rows["N"] if not r["new"]]),
        "N_new_with_old": _cell([r for r in rows["N"] if r["new"] and not r["both_new"]]),
        "N_new_with_new": _cell([r for r in rows["N"] if r["both_new"]]),
        "R_old_with_old": _cell([r for r in rows["R"] if not r["new"]]),
        "R_with_a_new_model": _cell([r for r in rows["R"] if r["new"]]),
        "per_new_model": {m: {s: _cell([r for r in rows[s] if m in (r["a"], r["b"])]) for s in arenas}
                          for m in new}}

    # impostors: on June's words each new model in turn; on the new kinds every model in turn
    imp_rows = []
    for s, who in (("J", new), ("N", names)):
        seat = {t: {} for t in who}
        for (_s, t, y, side, _idx), f in zip(imp_jobs[s], imps[s]):
            seat[t][(t, y) if side == 0 else (y, t)] = f
        honest = {(r["a"], r["b"]): r["mean_share"] for r in rows[s]}
        for t in who:
            P2 = dict(P[s])
            P2.update(seat[t])
            pr = [k for k in P2 if t in k]
            orders = {m: rng.permutation(NB) for m in names}
            Vt = tv.vote(tv.hide(P2, orders), names, NB, pairs=pr)
            for (x, y) in pr:
                imp_rows.append({"arena": s, "impostor": t, "a": x, "b": y,
                                 "mean_share": _r(Vt[(x, y)][1].mean()), "honest_mean_share": honest[(x, y)],
                                 "share_certified": _r((Vt[(x, y)][1] >= rv.TAU).mean(), 4)})

    # the network readings, pooled over the forward cells: new models on June's words, every model on new kinds
    fwd = [r for r in j_new + rows["N"] if r["xfam"]]
    got = sum(r["n_certified"] for r in fwd)
    hit = sum(r["n_certified_right"] for r in fwd)
    h = np.array([r["mean_share"] for r in fwd])
    i_all = np.array([r["mean_share"] for r in imp_rows])
    cov, prec = got / (len(fwd) * NB), (hit / got if got else 0.0)
    net = {"n_pairs": len(fwd), "impostor_pairs": len(imp_rows),
           "search_top1": _r(np.mean([r["search_top1"] for r in fwd])),
           "vote_top1": _r(np.mean([r["vote_top1"] for r in fwd])),
           "top1_gain_vote": _r(np.mean([r["vote_top1"] - r["search_top1"] for r in fwd])),
           "certified": int(got), "certified_right": int(hit), "cert_coverage": _r(cov),
           "cert_precision": _r(prec), "cert_ok": int(prec >= 0.95 and cov >= 0.2),
           "line": LINE, "honest_at_or_above_line": _r((h >= LINE).mean()),
           "impostor_below_line": _r((i_all < LINE).mean()),
           "line_balanced_accuracy": _r(0.5 * ((h >= LINE).mean() + (i_all < LINE).mean())),
           "impostor_auc": _r(tv.auc(list(h), list(i_all))),
           "honest_share_min": _r(h.min()), "honest_share_mean": _r(h.mean()),
           "impostor_share_max": _r(i_all.max()), "impostor_share_mean": _r(i_all.mean()),
           "impostor_below_its_honest_pair": int(sum(r["mean_share"] < r["honest_mean_share"] for r in imp_rows)),
           "impostor_anchors_certified": _r(np.mean([r["share_certified"] for r in imp_rows]))}
    for s in ("J", "N"):
        hs = np.array([r["mean_share"] for r in (j_new if s == "J" else rows["N"]) if r["xfam"]])
        ii = np.array([r["mean_share"] for r in imp_rows if r["arena"] == s])
        net[f"{s}_only"] = {"honest_pairs": len(hs), "impostor_pairs": len(ii),
                            "honest_at_or_above_line": _r((hs >= LINE).mean()),
                            "impostor_below_line": _r((ii < LINE).mean()),
                            "impostor_auc": _r(tv.auc(list(hs), list(ii))),
                            "honest_share_min": _r(hs.min()), "impostor_share_max": _r(ii.max())}
    res["network"] = net
    res["pairs"] = [r for s in arenas for r in rows[s]]
    res["impostor_pairs"] = imp_rows
    dicts = {f"{s}|{x}|{y}": P[s][(x, y)].astype(np.int16) for s in arenas for (x, y) in pairs}
    return _write(a, res, t0, dicts)


def _write(a, res, t0, dicts) -> int:
    from styxx.prereg_ci import rescore
    plan = (REPO / PREREG).read_text(encoding="utf-8")
    locked = ("run_forward.py", "extract_reps_fresh.py", "fresh_words.py", "extract_reps_clean.py",
              "telepathy_vote.py", "run_vote.py", "telepathy_landmarks.py", "run_landmarks.py",
              "telepathy_search.py", "telepathy_lib.py", "run.py")
    receipt = {"prereg": PREREG, "smoke": bool(a.smoke), "seed": SEED, "line": LINE,
               "locked_sha256": {f: rl._sha(HERE / f) for f in locked},
               "versions": {"python": platform.python_version(), "numpy": np.__version__},
               "seconds": round(time.time() - t0, 1), "result": res}
    sc = rescore(plan, receipt)
    if sc["code"] is not None:
        print(f"run_forward.py: the plan's table does not score this run: {sc['code']} {sc['detail']}",
              file=sys.stderr)
        return 2
    receipt.update(verdict=sc["verdict"], gates=sc["gates"], gates_sha256=sc["gates_sha256"])
    out = Path(a.out) if a.out else HERE / ("receipt_forward_smoke.json" if a.smoke else "receipt_forward.json")
    if out.exists() and not a.smoke:
        print(f"run_forward.py: {out} exists; a committed receipt is not rewritten. Pass --out.", file=sys.stderr)
        return 2
    out.write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
    if dicts and not a.smoke:
        np.savez(out.with_name("dictionaries_forward.npz" if a.out is None else out.stem + "_dictionaries.npz"),
                 **dicts)
    print(json.dumps({k: res[k] for k in ("control", "models", "kinds", "drawn", "network") if k in res}, indent=1))
    print(f"\nverdict: {sc['verdict']}  gates {sc['gates']}  -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
