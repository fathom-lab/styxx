"""Text against insides: the locked scorer (numpy and scipy only).

Staged order (fixed choice 29): stage 1 text apparatus G0T from records alone; stage 2 hidden apparatus G0H,
template-half reliabilities and twin testability, before any text-to-hidden number; stage 3 part A (the
join: told-nothing searches, uniform nulls, impostors, hidden-to-hidden ceiling); stage 4 part B at the
0.66 layer (fit matrix, residual model R3, G2, G3, G3b); stage 5 part C (layer chosen on J, second look on
N and R, G_L1); stage 6 part E (shares, G_EQ); stage 7 part D (GC0 to GC3 from the steering outputs);
stage 8 the verdict and the receipt in the lab's form (styxx.prereg_ci.rescore over the plan's fence).

The cell statistic (ruling C of round 3): P[m,k] = partial Spearman of the text record t_m and the hidden
vector h_k with controls [1, X0_m, the full span of the hidden vectors of pool(k)], pool(k) = every hidden
model that passed stage 2 outside fam(k), sorted by model index (the row model is not taken out; no seed).
The same rule holds at every call site: look 1, look 2 and the depth profile of part C (pool vectors at
matched depth), the twin cells of stage 2 and part E.

    python tvi_score.py --out OUT (--smoke | --prereg PLAN) [--stage 1..8|all] [--procs 4] [--receipt PATH]
    python tvi_score.py --selftest          CPU, made-up data only

Every gate records its bar, its observed value and pass or fail; a gate that cannot be computed is recorded
as such (pass 0, computable false, with the reason), never guessed. Contract: TVI_CONTRACT.md.
"""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")      # one BLAS thread per process (search workers inherit it)

import sys                                # noqa: E402
from pathlib import Path                  # noqa: E402

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import tvi_common as C                    # noqa: E402

import argparse                           # noqa: E402
import hashlib                            # noqa: E402
import json                               # noqa: E402
import math                               # noqa: E402
import re                                 # noqa: E402
import time                               # noqa: E402
from multiprocessing import Pool          # noqa: E402

import numpy as np                        # noqa: E402
from scipy import stats as sst            # noqa: E402

import tvi_stats as S                     # noqa: E402

TviError = C.TviError

# ------------------------------------------------------------------------------------------ sealed constants

# Set by the lead from G-PRE (made_up_tvi.py) before the seal: the smallest of GEQ_CANDIDATES whose pass rate
# at s=0 is at least 0.8; None means G-EQ is dropped (G_EQ = 0, G_EQ_dropped = 1). In sealed mode the scorer
# refuses to run when this value differs from the bound in the locked G-PRE summary GPRE_NAME (ruling G-d).
GEQ_BOUND = None
GPRE_NAME = "tvi_gpre.json"
GPRE_MIN_DRAWS = 200          # ruling D16: the locked G-PRE summary must come from full mode, with at
GPRE_MIN_POWER_DRAWS = 100    # least this many draws per card with own 0 and per power card
GEQ_CANDIDATES = (0.01, 0.02, 0.03, 0.05)

N_BOOT = 2000               # word and item bootstraps
N_NULL = 10000              # part A: uniform within-kind (J, N) or 96-way (R) permutations
CONS_SIZE = 10              # sealed mode: the least pool size (ruling C1); the pool is never cut to a size
SMOKE_POOL_MIN = 3          # smoke mode: the least pool size
G0T_MIN_RECORDS = 9
REL_MIN = {"J": 0.4, "N": 0.4, "S": 0.4, "R": 0.5}
MASS_MIN = 0.5
VALID_RATE_MIN = 0.90
G0H_COS = 0.999
HALF_REL_MIN = 0.8
G1_FLOOR, G1_MARGIN, G1_MIN_RIGHT_KIND = 0.25, 0.08, 24
G1R_FLOOR, G1R_MARGIN = 0.10, 0.05
G2_ALPHA, G3_ALPHA = 0.005, 0.025
G2_MIN_FAMILIES = S.G2_MIN_FAMILIES     # G2 sign flip over text families: untestable below 8 families
G3B_MIN_PAIRS = 5           # ruling G-b: size 1/32 under fixed cell deviations of random sign
GC0_TOL, GC0_SPLIT_MIN = 1e-3, 0.30
D2_MIN_MODELS, GC1_MIN, GC3_MIN = 3, 3, 3
D2_SET_INDEX = 3            # item bootstrap stream rng(seed, 3, 4, 7, model.index)
PURPOSE = {"G2": 1, "G3": 2, "G3b": 3, "G_EQ": 4, "G_L1": 5, "D1": 6}
IMPOSTORS = (("kind_block", 0), ("trigram", 1), ("length", 2))
PEAK_WIDTH = 0.2
SLOT_066 = C.D2_FRACS.index(C.D2_TRANSPORT_FRAC)
STAGE_FILES = {1: "stage1_g0t.json", 2: "stage2_hidden.json", 3: "stage3_join.json", 4: "stage4_own_066.json",
               5: "stage5_depth.json", 6: "stage6_equiv.json", 7: "stage7_causal.json"}
GATE_IDS = ("G0T", "G0H", "G1", "G1R", "G2", "G2_untestable", "G3", "G3b", "G3b_untestable", "G_EQ", "G_EQ_dropped",
            "G_L1", "GC0", "GC1", "GC2", "GC3")


class Refused(TviError):
    """An output exists already (exit 2)."""


# ------------------------------------------------------------------------------------------ small helpers

def _clean(o):
    """JSON-safe copy: numpy to Python, non-finite floats to None."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        f = float(o)
        return f if math.isfinite(f) else None
    return o


def gate(bar: str, observed, passed, computable: bool = True, reason=None) -> dict:
    """A gate record. An uncomputable gate passes 0 and says why."""
    return {"bar": bar, "observed": _clean(observed), "pass": int(bool(passed) and bool(computable)),
            "computable": bool(computable), "reason": reason}


def _si(set_name: str) -> int:
    return C.SMOKE_SET_INDEX if set_name == "S" else C.SET_INDEX[set_name]


def _n_of(set_name: str) -> int:
    return len(C.SMOKE_WORDS) if set_name == "S" else C.NB


def _cells_of(set_name: str) -> np.ndarray:
    n = _n_of(set_name)
    return (C.within_kind_pairs(n) if C.has_kinds(set_name) else C.all_pairs(n)).astype(np.int64)


def _fam_idx(inp: dict, keys) -> tuple:
    fam = inp.get("fam") or {}
    idx = inp.get("idx") or {}
    f = {k: fam.get(k, C.FAMILY_OF.get(k)) for k in keys}
    i = {k: idx.get(k, C.BY_KEY[k].index if k in C.BY_KEY else None) for k in keys}
    bad = [k for k in keys if f[k] is None or i[k] is None]
    if bad:
        raise TviError(f"no family or index for {bad}")
    return f, i


def _lb(vals) -> float:
    return S.boot_bounds(vals)[0]


def _ub(vals) -> float:
    return S.boot_bounds(vals)[1]


# ------------------------------------------------------------------------------------------ fit engine

def pool_keys(k: str, eligible: list, fam: dict, idx: dict, strict: bool = True) -> list:
    """Ruling C1: pool(k) = every key of eligible (the hidden models that passed stage 2) outside fam(k), sorted
    by model index. It depends on the family of the column only; the row model is not taken out; no seed and
    no subset. Sealed (strict) mode needs at least CONS_SIZE pool models, smoke mode at least SMOKE_POOL_MIN."""
    pool = sorted([j for j in eligible if fam[j] != fam[k]], key=lambda j: idx[j])
    need = CONS_SIZE if strict else SMOKE_POOL_MIN
    if len(pool) < need:
        raise TviError(f"pool of column {k} holds {len(pool)} models, under {need}")
    return pool


def family_spec(h, tk: list, hk: list, fam: dict, idx: dict, strict: bool) -> dict:
    """The look-1 cell statistic structure of one set: h (H,K) the hidden vectors at 0.66 in hk order; every
    cell (m,k) is controlled by the full span of pool(k); one Gram block (all hidden vectors), one pool per
    hidden family (at most 11 control bases per replicate, ruling C4)."""
    h = np.asarray(h, dtype=np.float64)
    pos = {k: j for j, k in enumerate(hk)}
    pools = {k: tuple(pool_keys(k, hk, fam, idx, strict)) for k in hk}
    cells = [(i, j, i, k, pools[k], 0) for i in range(len(tk)) for j, k in enumerate(hk)]
    sp = S.build_pool_spec((len(tk), len(hk)), cells, lambda key: h[pos[key]])
    sp["pools_by_column"] = {k: list(v) for k, v in pools.items()}
    return sp


def observed_P(T, X0, spec: dict, check: bool = True) -> np.ndarray:
    """Observed fit matrix through the fast path tvi_stats.pool_partial; with check, every cell is computed again
    by the slow reference tvi_stats.pool_partial_ref and the two must agree to 1e-8."""
    P = S.pool_partial(T, X0, spec)
    if check:
        Pr = S.pool_partial_ref(T, X0, spec)
        ok = np.isfinite(P)
        diff = float(np.abs(P[ok] - Pr[ok]).max()) if ok.any() else 0.0
        if diff > 1e-8 or not np.array_equal(ok, np.isfinite(Pr)):
            raise TviError(f"fast cell statistic differs from tvi_stats.pool_partial_ref by {diff:.2e}")
    return P


def boot_P(T, X0, spec: dict, widx, pairs_kept, n: int, kinds: bool) -> np.ndarray:
    """(B,M,H) fit matrices over word resamples (cells mapped by tvi_stats.boot_cells, self-copies dropped); the
    control columns are taken at the resampled items."""
    lut = S.kept_lookup(pairs_kept, np.ones(pairs_kept.shape[0], dtype=bool), n)
    M, Hn = spec["shape"]
    out = np.empty((widx.shape[0], M, Hn))
    for b in range(widx.shape[0]):
        ix = S.boot_cells(widx[b], pairs_kept, None, kinds, lut)
        out[b] = S.pool_partial(T, X0, spec, ix)
    return out


def omo_batch(Pb, diag, rfam, cfam) -> tuple:
    """Vectorised tvi_stats.own_minus_other over a batch (B,M,H): (B,) means and (B,R) per-row values."""
    Pb = np.asarray(Pb, dtype=np.float64)
    d = np.asarray(diag, dtype=np.int64)
    fams = list(dict.fromkeys(cfam))
    F = np.zeros((len(cfam), len(fams)))
    for j, f in enumerate(cfam):
        F[j, fams.index(f)] = 1.0
    F /= F.sum(0, keepdims=True)
    Pf = Pb @ F
    rows = np.flatnonzero(d >= 0)
    if rows.size == 0:
        raise TviError("omo_batch: no row has an own column")
    per = np.empty((Pb.shape[0], rows.size))
    for r, m in enumerate(rows):
        other = [i for i, f in enumerate(fams) if f != rfam[m]]
        if not other:
            raise TviError(f"omo_batch: row {m} has no other-family column")
        per[:, r] = Pb[:, m, d[m]] - Pf[:, m, other].mean(1)
    return per.mean(1), per


def row_covariates(inp: dict, keys) -> tuple:
    """(instruct, size score) arrays for keys: inp['instruct'] and inp['n_params'] ({key: value}) override the
    model table (tvi_stats.covariates)."""
    return S.covariates(list(keys), inp.get("instruct"), inp.get("n_params"))


def rel_covariate(rho_t) -> np.ndarray:
    """a_m = sqrt(max(rel_m, 0)) for the zA term of R3. rel_m is the text record's split-half reliability on the
    set being scored: the records' summary field rel_margin (tvi_records.channel_rel, Spearman-Brown of the
    template-half correlation), the value the G0T bar reads; stage 1 passes it on as per_set[set].rho_t and
    _q2_inp as sets[set].rho_t. Held fixed over bootstrap replicates."""
    r = np.asarray(rho_t, dtype=np.float64)
    if not np.all(np.isfinite(r)):
        raise TviError("rel_covariate: a text reliability is not finite")
    return np.sqrt(np.maximum(r, 0.0))


def part_b_tests(P, diag, rfam, cfam, cov: tuple) -> dict:
    """Observed residual model R3 on the off-family cells, the G2 sign flip over text families and the exact
    within-family G3 enumeration on E (no refits). cov = (i_row, i_col, s_row, s_col[, a_row])."""
    Wf = S.offfamily_mask(rfam, cfam)
    fit = S.resid_R(P, Wf, *cov)
    E = fit["E"]
    d = np.asarray(diag, dtype=np.int64)
    out = {"W": Wf, "fit": fit, "E": E}
    out["signflip"] = S.signflip_G2(E, d, rfam) if np.any(d >= 0) else None
    has_sib = bool(S._sibling_mask(d, rfam, cfam).any())
    out["enum_B"] = S.enum_test_B(E, d, rfam, cfam) if has_sib else None
    return out


def _set_rows(inp: dict, s: str) -> tuple:
    d = inp["sets"][s]
    tk = list(d.get("text_keys", inp["text_keys"]))
    hk = list(d.get("hidden_keys", inp["hidden_keys"]))
    return d, tk, hk


def twin_testability(inp: dict, sets, n_boot: int) -> dict:
    """Stage 2 rule: per pair and gated set, crossover of partial Spearman over template halves with the
    instruct twin's X0 and the full span of pool(b) (the (i, b) cell's controls under ruling C: the stage-2
    hidden models outside the twins' family, all consensus components); word-bootstrap lower bound above 0
    and both records entered; testable iff on every gated set. Bootstrap stream rng(seed, si, 4, 3, 0, pair)."""
    seed = int(inp["seed"])
    strict = bool(inp.get("strict", True))
    twins = inp.get("twins") or [(p, i, b) for p, (i, b) in C.TWIN_PAIRS.items()]
    out = {}
    for p, ki, kb in twins:
        rec = {"instruct": ki, "base": kb, "by_set": {}}
        ok_all = True
        for s in sets:
            d, tk, hk = _set_rows(inp, s)
            si = _si(s)
            entered = ki in tk and kb in tk
            have = ki in hk and kb in hk
            if not have or ki not in tk:
                rec["by_set"][s] = {"computable": False, "entered": entered,
                                    "reason": "a twin lacks a hidden matrix on this set" if not have
                                    else "instruct twin has no record (X0) on this set"}
                ok_all = False
                continue
            fam, idx = _fam_idx(inp, list(set(tk) | set(hk)))
            pos = {k: j for j, k in enumerate(hk)}
            h = np.asarray(d["h"], dtype=np.float64)
            h1, h2 = np.asarray(d["h123"], dtype=np.float64), np.asarray(d["h4567"], dtype=np.float64)
            ck = pool_keys(kb, hk, fam, idx, strict)
            pcs = S.consensus_pcs(h[[pos[c] for c in ck]], None)
            X = np.column_stack([np.asarray(d["x0"], dtype=np.float64)[tk.index(ki)], pcs])
            a, b = pos[ki], pos[kb]
            Tm = np.stack([h1[a], h1[b], h1[a], h1[b]])
            Hm = np.stack([h2[a], h2[b], h2[b], h2[a]])
            r = S.partial_spearman_batch(Tm, Hm, X)
            obs = float(r[0] + r[1] - r[2] - r[3])
            ref = S.half_crossover(h1[a], h2[a], h1[b], h2[b], X)
            if abs(obs - ref) > 1e-8:
                raise TviError(f"twin testability: batch and single crossovers differ ({obs} vs {ref})")
            pairs = np.asarray(d["pairs"], dtype=np.int64)
            n, kinds = _n_of(s), C.has_kinds(s)
            widx = S.word_bootstrap(C.rng(seed, si, 4, PURPOSE["G3b"], 0, int(p)), n_boot, n, kinds)
            lut = S.kept_lookup(pairs, np.ones(pairs.shape[0], dtype=bool), n)
            vals = np.empty(n_boot)
            for bb in range(n_boot):
                ix = S.boot_cells(widx[bb], pairs, None, kinds, lut)
                rb = S.partial_spearman_batch(Tm[:, ix], Hm[:, ix], X[ix])
                vals[bb] = rb[0] + rb[1] - rb[2] - rb[3]
            lb = _lb(vals)
            ok = bool(lb > 0 and entered)
            rec["by_set"][s] = {"computable": True, "obs": obs, "lb": lb, "entered": entered, "ok": ok,
                                "pool": ck}
            ok_all = ok_all and ok
        rec["testable"] = bool(ok_all)
        out[str(p)] = rec
    return out


def _score_q2_set(inp: dict, s: str, look: int, testable: dict, gated: bool) -> dict:
    d, tk, hk = _set_rows(inp, s)
    seed = int(inp["seed"])
    si = _si(s)
    n, kinds = _n_of(s), C.has_kinds(s)
    strict = bool(inp.get("strict", True))
    if strict and d.get("rho_t") is None:
        raise TviError(f"part B {s}: strict mode needs rho_t (the text reliabilities of ruling R6); none given")
    n_boot = int(inp.get("n_boot", N_BOOT))
    fam, idx = _fam_idx(inp, list(set(tk) | set(hk)))
    T = np.asarray(d["t"], dtype=np.float64)
    X0 = np.asarray(d["x0"], dtype=np.float64)
    pairs = np.asarray(d["pairs"], dtype=np.int64)
    spec = d["spec"] if "spec" in d else family_spec(d["h"], tk, hk, fam, idx, strict)
    M, H = len(tk), len(hk)
    if T.shape[0] != M or X0.shape[:2] != T.shape or tuple(spec["shape"]) != (M, H) or \
            spec["Hd"].shape[1] != T.shape[1]:
        raise TviError(f"part B {s}: shapes t {T.shape} x0 {X0.shape} spec {spec['shape']} for {M}x{H}")
    rfam = [fam[m] for m in tk]
    cfam = [fam[k] for k in hk]
    diag = np.array([hk.index(m) if m in hk else -1 for m in tk], dtype=np.int64)
    P = observed_P(T, X0, spec)
    ir, sr = row_covariates(inp, tk)
    ic, sc = row_covariates(inp, hk)
    a_row = rel_covariate(d["rho_t"]) if d.get("rho_t") is not None else None
    if a_row is not None and a_row.shape != (M,):
        raise TviError(f"part B {s}: rho_t has shape {a_row.shape}, expected ({M},)")
    cov = (ir, ic, sr, sc, a_row)
    pbt = part_b_tests(P, diag, rfam, cfam, cov)
    Wf, fit, E = pbt["W"], pbt["fit"], pbt["E"]
    res = {"set": s, "look": look, "text_keys": tk, "hidden_keys": hk, "diag": diag, "P": P, "E": E,
           "R": {k: fit[k] for k in ("theta_T", "delta_I", "delta_S", "delta_N", "theta_U", "gamma_A", "sv_Z",
                                     "rank", "full_rank", "rank_deficient", "zero_variance", "n_fit_cells",
                                     "resid_sd_W", "skew_E_W")},
           "covariates": {"instruct_rows": ir, "instruct_cols": ic, "size_rows": sr, "size_cols": sc,
                          "rel_a_rows": a_row, "rel_source": "sets[set].rho_t (records rel_margin via stage 1)"},
           "pool_size": {"min": int(spec["pool_size"].min()), "max": int(spec["pool_size"].max()),
                         "n_pools": int(spec["pool_size"].size)}, "gated": gated}
    rows_own = int((diag >= 0).sum())
    res["A"] = S.stat_A(E, diag) if rows_own else None
    om_obs, om_per = S.own_minus_other(P, diag, rfam, cfam) if rows_own else (None, None)
    res["own_minus_other"] = om_obs
    has_sib = bool(S._sibling_mask(diag, rfam, cfam).any())
    res["B"] = S.stat_B(E, diag, rfam, cfam) if has_sib else None
    twins = inp.get("twins") or [(p, i, b) for p, (i, b) in C.TWIN_PAIRS.items()]
    tw = {}
    for p, ki, kb in twins:
        r_ok = ki in tk and kb in tk and ki in hk and kb in hk
        x = S.twin_crossover(E, tk.index(ki), tk.index(kb), hk.index(ki), hk.index(kb)) if r_ok else None
        tw[str(p)] = {"X": x, "testable": bool(testable.get(str(p), {}).get("testable", False)), "rows": r_ok}
    res["twin"] = tw
    if not gated:
        res["note"] = "reported only: no permutation test or bootstrap on this set"
        return res
    if not rows_own:
        res.update(p_G2=None, G2_lb=None, p_B=None, G3_lb=None, G2=False, G2_testable=False, G3=False,
                   G3b_set=False, reason="no row has an own column")
        return res
    om_check = omo_batch(P[None], diag, rfam, cfam)[0][0]
    if abs(om_check - om_obs) > 1e-10:
        raise TviError("omo_batch differs from tvi_stats.own_minus_other")
    sg = pbt["signflip"]
    res.update(p_G2=sg["p"], G2_testable=sg["testable"],
               signflip={k: sg[k] for k in ("families", "A_F", "F", "T", "p", "n_patterns", "testable", "reason",
                                            "min_families", "A_pooled")})
    res["signflip"]["skew_E_W"] = fit["skew_E_W"]       # ruling G-a: F, the family means and the skewness of E on W
    if has_sib:
        eb = pbt["enum_B"]
        if abs(res["B"] - eb["obs"]) > 1e-12:
            raise TviError(f"part B {s}: reported B {res['B']!r} is not the B the exact test used {eb['obs']!r}")
        res["B"] = eb["obs"]
        res.update(p_B=eb["p_exact"], enum_B={k: eb[k] for k in eb if k != "null"})
    else:
        res.update(p_B=None, enum_B={"reason": "no row has a sibling column"})
    # G2 bootstrap (purpose 1)
    w1 = S.word_bootstrap(C.rng(seed, si, 4, PURPOSE["G2"], look), n_boot, n, kinds)
    P1 = boot_P(T, X0, spec, w1, pairs, n, kinds)
    res["G2_lb"] = _lb(omo_batch(P1, diag, rfam, cfam)[0])
    # G3 bootstrap (purpose 2)
    if has_sib:
        w2 = S.word_bootstrap(C.rng(seed, si, 4, PURPOSE["G3"], look), n_boot, n, kinds)
        P2 = boot_P(T, X0, spec, w2, pairs, n, kinds)
        E2 = S.resid_R_batch(P2, Wf, *cov)["E"]
        res["G3_lb"] = _lb(S._stat_B_batch(E2, diag, S._sibling_mask(diag, rfam, cfam)))
    else:
        res["G3_lb"] = None
    # G3b bootstrap (purpose 3), pooled over testable pairs
    tp = [p for p, v in tw.items() if v["testable"] and v["rows"]]
    res["testable_pairs"] = tp
    if tp:
        w3 = S.word_bootstrap(C.rng(seed, si, 4, PURPOSE["G3b"], 1, look), n_boot, n, kinds)
        P3 = boot_P(T, X0, spec, w3, pairs, n, kinds)
        E3 = S.resid_R_batch(P3, Wf, *cov)["E"]
        xs = []
        for p in tp:
            pi_, pb_ = next((i, b) for q, i, b in twins if str(q) == p)
            ri, rb, ci, cb = tk.index(pi_), tk.index(pb_), hk.index(pi_), hk.index(pb_)
            xb = E3[:, ri, ci] + E3[:, rb, cb] - E3[:, ri, cb] - E3[:, rb, ci]
            tw[p]["X_lb"] = _lb(xb)
            xs.append(xb)
        res["G3b_lb"] = _lb(np.mean(xs, axis=0))
    else:
        res["G3b_lb"] = None
    res["G2"] = bool(sg["testable"] and sg["p"] <= G2_ALPHA and res["G2_lb"] > 0)
    if not sg["testable"]:
        res["G2_reason"] = sg["reason"]
    res["G3"] = bool(res["p_B"] is not None and res["p_B"] <= G3_ALPHA and res["G3_lb"] is not None
                     and res["G3_lb"] > 0)
    res["G3b_set"] = bool(len(tp) >= G3B_MIN_PAIRS and all(tw[p]["X"] > 0 for p in tp)
                          and res["G3b_lb"] is not None and res["G3b_lb"] > 0)
    return res


def score_q2(inp: dict, look: int) -> dict:
    """Part B at one look. inp: {sets {set: {t (M,k), h (H,k), h123, h4567, x0 (M,k,5), pairs (k,2), rho_t (M,)
    [, text_keys, hidden_keys, spec (a tvi_stats.build_pool_spec structure; default family_spec of h)]}},
    text_keys, hidden_keys, seed, n_boot [, gated, testable, twins, fam, idx, strict, instruct, n_params]}.
    rho_t feeds the zA term of R3 (rel_covariate). Gated sets: inp['gated'] or every set but J. Returns per-set
    P, the R3 record, E, A, the G2 sign flip (p_G2, F, family means, skewness of E on W), G2_lb, B, p_B, G3_lb,
    twin crossovers, and G2, G3, G3b, G3b_untestable, G2_untestable_sets."""
    sets = list(inp["sets"])
    gated = list(inp.get("gated") or [s for s in sets if s != "J"])
    if not gated:
        raise TviError("score_q2: no gated set")
    testable = inp.get("testable")
    if testable is None:
        testable = twin_testability(inp, gated, int(inp.get("n_boot", N_BOOT)))
    n_test = sum(1 for v in testable.values() if v.get("testable"))
    per = {s: _score_q2_set(inp, s, look, testable, s in gated) for s in sets}
    out = {"look": look, "per_set": per, "testable": testable, "n_testable": n_test,
           "G2": bool(all(per[s].get("G2") for s in gated)),
           "G2_untestable_sets": [s for s in gated if not per[s].get("G2_testable")],
           "G3": bool(all(per[s].get("G3") for s in gated)),
           "G3b_untestable": bool(n_test < G3B_MIN_PAIRS)}
    out["G3b"] = bool(not out["G3b_untestable"] and all(per[s].get("G3b_set") for s in gated))
    return out


# ------------------------------------------------------------------------------------------ part E

def score_geq(inp: dict, bound) -> dict:
    """Part E shares on the gated sets (N, R): blocks X0, S (the full span of pool(m) at 0.66, all consensus
    components, ruling C3, plus the mean text record of entering records outside fam(m)), F (mean hidden
    vector of fam(m) without m),
    O (H_m); cross-fitted R2 by folds; shares; word-bootstrap upper bound of own/rho_t (purpose 4).
    G_EQ passes if the bound holds on every gated set in at least ceil(2n/3) of n models."""
    sets = list(inp.get("gated") or [s for s in inp["sets"] if s != "J"])
    seed = int(inp["seed"])
    n_boot = int(inp.get("n_boot", N_BOOT))
    strict = bool(inp.get("strict", True))
    per_set, per_model = {}, {}
    for s in sets:
        d, tk, hk = _set_rows(inp, s)
        si, n, kinds = _si(s), _n_of(s), C.has_kinds(s)
        fam, idx = _fam_idx(inp, list(set(tk) | set(hk)))
        T = np.asarray(d["t"], dtype=np.float64)
        Hh = np.asarray(d["h"], dtype=np.float64)
        X0 = np.asarray(d["x0"], dtype=np.float64)
        pairs = np.asarray(d["pairs"], dtype=np.int64)
        rho = np.asarray(d["rho_t"], dtype=np.float64)
        pos = {k: j for j, k in enumerate(hk)}
        if kinds:
            groups = C.kind_blocks(n)
        else:
            perm = C.rng(seed, 2, 4, 777).permutation(n)
            groups = [perm[g * C.GROUP:(g + 1) * C.GROUP].tolist() for g in range(n // C.GROUP)]
        train, test = S.fold_masks(pairs, groups)
        lut = S.kept_lookup(pairs, np.ones(pairs.shape[0], dtype=bool), n)
        res = {}
        for i, m in enumerate(tk):
            if m not in pos:
                res[m] = {"computable": False, "reason": "no own hidden matrix on this set"}
                continue
            if not (rho[i] > 0):
                res[m] = {"computable": False, "reason": f"rho_t {rho[i]} not positive"}
                continue
            ck = pool_keys(m, hk, fam, idx, strict)
            others = [j for j, k in enumerate(tk) if fam[k] != fam[m]]
            if not others:
                res[m] = {"computable": False, "reason": "no entering record outside the family"}
                continue
            Sb = np.column_stack([S.consensus_pcs(Hh[[pos[c] for c in ck]], None), T[others].mean(0)])
            sib = [pos[k] for k in hk if fam[k] == fam[m] and k != m]
            Fb = Hh[sib].mean(0)[:, None] if sib else np.zeros((T.shape[1], 0))
            Ob = Hh[pos[m]][:, None]
            blocks = [X0[i], Sb, Fb, Ob]
            r2 = S.crossfit_r2(T[i], blocks, train, test)
            sh = S.shares(r2, rho[i])
            wb = S.word_bootstrap(C.rng(seed, si, 4, PURPOSE["G_EQ"], idx[m]), n_boot, n, kinds)
            vals = np.empty(n_boot)
            short = 0
            for b in range(n_boot):
                ix = S.boot_cells(wb[b], pairs, None, kinds, lut)
                fo = [(tr[ix], te[ix]) for tr, te in zip(train, test)]
                keep = [(a_, b_) for a_, b_ in fo if a_.sum() >= 2 and b_.sum() >= 1]
                if len(keep) < len(fo):
                    short += 1          # a resample holding one distinct word of a fold group: fold left out
                if len(keep) < 2:
                    raise TviError(f"part E {s} {m}: resample {b} leaves {len(keep)} usable folds")
                rb = S.crossfit_r2(T[i][ix], [bl[ix] for bl in blocks], [k_[0] for k_ in keep],
                                   [k_[1] for k_ in keep])
                vals[b] = (rb[3] - rb[2]) / rho[i]
            ub = _ub(vals)
            rho_h = d.get("rho_h", {}).get(m) if isinstance(d.get("rho_h"), dict) else None
            res[m] = {"computable": True, "r2": r2, "shares": sh, "own_norm_ub": ub, "rho_t": rho[i],
                      "rho_h": rho_h, "pool": ck, "family_columns": len(sib), "resamples_short_a_fold": short,
                      "pass_by_bound": {str(c): bool(ub < c) for c in GEQ_CANDIDATES}}
        per_set[s] = res
    # n = every model entering on at least one gated set; a model not computable on every gated set (no record
    # on a set, no own hidden matrix, rho_t not positive) counts as failing, never leaves the denominator.
    keys = sorted({m for s in sets for m in per_set[s]}, key=lambda k: inp.get("idx", {}).get(
        k, C.BY_KEY[k].index if k in C.BY_KEY else 10 ** 6))
    comp = [m for m in keys if all(per_set[s].get(m, {}).get("computable") for s in sets)]
    n = len(keys)
    need = S.ceil23(n)
    by_bound = {}
    for c in GEQ_CANDIDATES:
        npass = sum(1 for m in comp if all(per_set[s][m]["own_norm_ub"] < c for s in sets))
        by_bound[str(c)] = {"n_pass": npass, "pass": bool(n >= 1 and npass >= need)}
    if bound is None:
        g_eq, dropped, npass = False, True, None
    else:
        npass = sum(1 for m in comp if all(per_set[s][m]["own_norm_ub"] < bound for s in sets))
        g_eq, dropped = bool(n >= 1 and npass >= need), False
    for m in comp:
        per_model[m] = {s: per_set[s][m]["own_norm_ub"] for s in sets}
    return {"sets": sets, "per_set": per_set, "n_models": n, "n_computable": len(comp), "need": need,
            "n_pass": npass, "bound": bound,
            "G_EQ": g_eq, "G_EQ_dropped": dropped, "by_bound": by_bound, "own_norm_ub": per_model}


# ------------------------------------------------------------------------------------------ part A

_MATS: dict = {}


def _init_mats(mats: dict) -> None:
    _MATS.clear()
    _MATS.update(mats)


def _rf():
    import run_forward
    return run_forward


def _search_job(job) -> np.ndarray:
    a, b, seed, use_v0 = job[0], job[1], job[2], job[3]
    return np.asarray(_rf()._hidden(_MATS[a], _MATS[b], [int(x) for x in seed], bool(use_v0)), dtype=np.int64)


class _Serial:
    def map(self, fn, it, chunksize=1):
        return [fn(x) for x in it]


def _impostor(name: str, words: list, n: int, seed: int, si: int) -> np.ndarray:
    if name == "kind_block":
        kd = np.arange(n) // C.GROUP
        J = C.rng(seed, si, C.STRATA["search"], 900).random((n, n)) * 1e-3
        M = (kd[:, None] != kd[None, :]).astype(np.float64) + (J + J.T) / 2.0
    elif name == "trigram":
        M = np.array([[S.trigram_dist(words[i], words[j]) for j in range(n)] for i in range(n)])
    elif name == "length":
        L = np.array([len(w) for w in words[:n]], dtype=np.float64)
        M = np.abs(L[:, None] - L[None, :])
    else:
        raise TviError(f"unknown impostor {name}")
    np.fill_diagonal(M, 0.0)
    return M


def _gated_value(pi, kinds: bool):
    m = S.join_metrics(pi, kinds)
    if kinds:
        return m, (m["acc_given_kind"] if m["n_right_kind"] >= G1_MIN_RIGHT_KIND else None)
    return m, m["exact"]


def join_set(q1: dict, hidden: dict, set_name: str, seed: int, procs: int = 4, cache=None, *, words=None,
             fam=None, idx=None, stored=None, dicts=None, n_null: int = N_NULL, ceiling: bool = True) -> dict:
    """Part A for one set. q1: text key -> (n,n) Q1 matrix of entering records; hidden: key -> (n,n) hidden
    anchor matrix at 0.66. Searches run_forward._hidden(Q1, H, [seed,6,si,m,k], True); impostors
    [seed,6,si,100+imp,k]; ceiling from dictionaries_forward (dicts) else [seed,6,si,200+a,b]; nulls
    rng(seed,si,5,2,m,k), pi_null = sigma[pi]. Returns metrics, nulls, impostors and the G1 (kinds) or G1R
    (no kinds) pieces."""
    fam = fam or dict(C.FAMILY_OF)
    idx = idx or {k: C.BY_KEY[k].index for k in C.KEYS}
    stored = stored or {}
    kinds = C.has_kinds(set_name)
    si = _si(set_name)
    texts = sorted(q1, key=lambda k: idx[k])
    hids = sorted(hidden, key=lambda k: idx[k])
    if not hids:
        raise TviError(f"part A {set_name}: no hidden matrix")
    n = hidden[hids[0]].shape[0]
    if words is None:
        words = C.word_sets()[set_name][:n] if set_name in C.SETS else list(C.SMOKE_WORDS)
    if len(words) < n:
        raise TviError(f"part A {set_name}: {len(words)} words for {n} anchors")
    mats = {}
    for k, M in list(q1.items()) + list(hidden.items()):
        M = np.asarray(M, dtype=np.float64)
        if M.shape != (n, n) or not np.all(np.isfinite(M)) or not np.allclose(M, M.T, atol=1e-6):
            raise TviError(f"part A {set_name}: matrix of {k} is not a finite symmetric {n}x{n}")
    for k in texts:
        mats["t|" + k] = np.asarray(q1[k], dtype=np.float64)
    for k in hids:
        mats["h|" + k] = np.asarray(hidden[k], dtype=np.float64)
    imps = [(nm, c) for nm, c in IMPOSTORS if kinds or nm != "kind_block"]
    for nm, c in imps:
        mats["i|" + nm] = _impostor(nm, words, n, seed, si)
    rec_jobs = [["t|" + m, "h|" + k, [seed, C.STRATA["search"], si, idx[m], idx[k]], True]
                for m in texts for k in hids]
    imp_jobs = [["i|" + nm, "h|" + k, [seed, C.STRATA["search"], si, 100 + c, idx[k]], True]
                for nm, c in imps for k in hids]
    ceil_pairs = [(a, b) for a in hids for b in hids if fam[a] != fam[b]] if ceiling else []
    ceil_found, ceil_jobs, ceil_src = {}, [], {}
    for a, b in ceil_pairs:
        dk = f"{set_name}|{stored.get(a, '')}|{stored.get(b, '')}"
        if dicts is not None and stored.get(a) and stored.get(b) and dk in dicts:
            ceil_found[(a, b)] = np.asarray(dicts[dk], dtype=np.int64)
            ceil_src[f"{a}|{b}"] = "dictionaries_forward"
        else:
            ceil_jobs.append(["h|" + a, "h|" + b, [seed, C.STRATA["search"], si, 200 + idx[a], idx[b]], True])
            ceil_src[f"{a}|{b}"] = "search"
    stamp = hashlib.sha256(json.dumps([sorted((k, C.array_sha256(v)) for k, v in mats.items()), int(seed),
                                       set_name]).encode("ascii")).hexdigest()
    rf = _rf()
    t0 = time.time()
    all_jobs = len(rec_jobs) + len(imp_jobs) + len(ceil_jobs)
    print(f"[score A {set_name}] {len(rec_jobs)} record, {len(imp_jobs)} impostor, {len(ceil_jobs)} ceiling "
          f"searches on {procs} process(es)", flush=True)
    if procs <= 1:
        _init_mats(mats)
        pool = _Serial()
        found = rf._phase(pool, cache, f"join_{set_name}_records", _search_job, rec_jobs, stamp)
        imp_found = rf._phase(pool, cache, f"join_{set_name}_impostors", _search_job, imp_jobs, stamp)
        cf = rf._phase(pool, cache, f"join_{set_name}_ceiling", _search_job, ceil_jobs, stamp) if ceil_jobs else []
    else:
        with Pool(procs, initializer=_init_mats, initargs=(mats,)) as pool:
            found = rf._phase(pool, cache, f"join_{set_name}_records", _search_job, rec_jobs, stamp)
            print(f"[score A {set_name}] records done ({time.time() - t0:.0f} s)", flush=True)
            imp_found = rf._phase(pool, cache, f"join_{set_name}_impostors", _search_job, imp_jobs, stamp)
            cf = rf._phase(pool, cache, f"join_{set_name}_ceiling", _search_job, ceil_jobs, stamp) \
                if ceil_jobs else []
    print(f"[score A {set_name}] {all_jobs} searches in {time.time() - t0:.0f} s", flush=True)
    for j, f in zip(ceil_jobs, cf):
        ceil_found[(j[0][2:], j[1][2:])] = np.asarray(f, dtype=np.int64)
    metric = "acc_given_kind" if kinds else "exact"
    pairs_out, records = [], {}
    pooled = []
    for (job, pi) in zip(rec_jobs, found):
        m, k = job[0][2:], job[1][2:]
        pi = np.asarray(pi, dtype=np.int64)
        if sorted(pi.tolist()) != list(range(n)):
            raise TviError(f"part A {set_name}: search result for ({m},{k}) is not a permutation")
        met, val = _gated_value(pi, kinds)
        cross = fam[m] != fam[k]
        row = {"text": m, "hidden": k, "relation": "cross" if cross else ("own" if m == k else "family"),
               "metrics": met, "gated_value": val, "pi": pi}
        if cross and val is not None:
            g = C.rng(seed, si, C.STRATA["permutation"], 2, idx[m], idx[k])
            sig = S.within_kind_perms(g, n_null, n) if kinds else S.uniform_perms(g, n_null, n)
            row["null"] = S.null_metric(pi, sig, metric)
            row["null_mean"] = float(row["null"].mean())
            pooled.append(val)
        pairs_out.append(row)
    for m in texts:
        rows = [r for r in pairs_out if r["text"] == m and r["relation"] == "cross"]
        gv = [r for r in rows if r["gated_value"] is not None]
        rec = {"n_cross": len(rows), "n_gated": len(gv), "n_excluded": len(rows) - len(gv)}
        if gv:
            mean = float(np.mean([r["gated_value"] for r in gv]))
            nm = np.mean(np.stack([r["null"] for r in gv]), axis=0)
            q99 = S.null_quantile(nm, 0.99)
            rec.update(mean=mean, null_q99=q99, null_mean=float(nm.mean()), above=bool(mean > q99))
        else:
            rec.update(mean=None, null_q99=None, above=False, reason="no cross-family pair passes the floor")
        if kinds:
            rec["kind_acc_mean"] = float(np.mean([r["metrics"]["kind_acc"] for r in rows])) if rows else None
            rec["exact_mean_unconditional"] = float(np.mean([r["metrics"]["exact"] for r in rows])) if rows else None
        records[m] = rec
    imp_out = {}
    for nm, c in imps:
        vals, mets = [], {}
        for job, pi in zip(imp_jobs, imp_found):
            if job[0] != "i|" + nm:
                continue
            met, val = _gated_value(np.asarray(pi, dtype=np.int64), kinds)
            mets[job[1][2:]] = met
            if val is not None:
                vals.append(val)
        imp_out[nm] = {"mean": float(np.mean(vals)) if vals else None, "n_gated": len(vals), "metrics": mets}
    best = max([v["mean"] for v in imp_out.values() if v["mean"] is not None], default=None)
    cvals = []
    for (a, b), pi in ceil_found.items():
        _, val = _gated_value(pi, kinds)
        if val is not None:
            cvals.append(val)
    n_rec = len(texts)
    n_above = sum(1 for m in texts if records[m]["above"])
    need = S.ceil23(n_rec)
    floor, margin = (G1_FLOOR, G1_MARGIN) if kinds else (G1R_FLOOR, G1R_MARGIN)
    mean_all = float(np.mean(pooled)) if pooled else None
    computable = bool(n_rec >= 1 and pooled and best is not None)
    passed = bool(computable and mean_all >= floor and (mean_all - best) >= margin and n_above >= need)
    reason = None if computable else ("no entering record" if n_rec == 0 else
                                      "no gated cross-family pair" if not pooled else "no impostor value")
    for r in pairs_out:
        r.pop("null", None)
    return {"set": set_name, "metric": metric, "n_records": n_rec, "n_pairs_gated": len(pooled),
            "mean": mean_all, "best_impostor": best, "margin": None if (mean_all is None or best is None)
            else mean_all - best, "n_above_null": n_above, "need": need, "records": records,
            "impostors": imp_out, "ceiling": {"mean": float(np.mean(cvals)) if cvals else None,
                                              "n_pairs": len(cvals), "source": ceil_src},
            "pairs": pairs_out, "pass": passed, "computable": computable, "reason": reason,
            "floor": floor, "margin_bar": margin, "seconds": round(time.time() - t0, 1)}


# ------------------------------------------------------------------------------------------ part D

def _d2_cols(passes: list) -> dict:
    out = {}
    for p in passes:
        out[(p["kind"], p["slot"], p["w"], p["a"], p["s"])] = (int(p["col"]), bool(p["cut"]))
    return out


def score_d2(models: dict, seed: int, n_boot: int = N_BOOT) -> dict:
    """Part D from steering outputs. models: key -> {index, source, margin (P,90), passes, items (I,3),
    item_set (I,), prompt_item (P,), prompt_order (P,), q_ok (P,), w (4,I,3), g (4,I,3), ok (4,I), gc0,
    words {set_index: list}}. GC0 per model (zero-hook diff, finite outputs, split-half Spearman of item Gamma
    between orders >= 0.30); GC1, GC2, GC3 per the design; item bootstrap rng(seed, 3, 4, 7, model.index)."""
    per, keys = {}, list(models)
    for key in keys:
        md = models[key]
        cols = _d2_cols(md["passes"])
        mg = np.asarray(md["margin"], dtype=np.float64)
        items = np.asarray(md["items"], dtype=np.int64)
        I = items.shape[0]
        pit = np.asarray(md["prompt_item"], dtype=np.int64)
        por = np.asarray(md["prompt_order"], dtype=np.int64)
        qok = np.asarray(md["q_ok"], dtype=bool)
        okj = np.asarray(md["ok"], dtype=bool)[SLOT_066]
        rows = np.full((I, 2), -1, dtype=np.int64)
        for p in range(pit.size):
            if rows[pit[p], por[p]] != -1:
                raise TviError(f"{key}: item {pit[p]} has two prompts of order {por[p]}")
            rows[pit[p], por[p]] = p
        if np.any(rows < 0):
            raise TviError(f"{key}: an item lacks a prompt of each order")
        live = [c for (kd, sl, w, a, s), (c, cut) in cols.items() if not cut]
        fin = bool(np.all(np.isfinite(mg[qok][:, live]))) if qok.any() else False
        z0 = float(np.abs(mg[qok][:, cols[("zero", SLOT_066, None, 0.0, None)][0]]
                          - mg[qok][:, cols[("unhooked", None, None, None, None)][0]]).max()) if qok.any() else None
        usable = qok[rows[:, 0]] & qok[rows[:, 1]] & okj

        def delta(kind, slot, w, a):
            cp, cutp = cols[(kind, slot, w, a, 1)]
            cm, cutm = cols[(kind, slot, w, a, -1)]
            if cutp or cutm:
                return None
            dd = (mg[:, cp] - mg[:, cm]) / 2.0
            return dd[rows]                                       # (I, 2) per order

        a25 = C.D2_TRANSPORT_STEP
        dp, dn, d0 = delta("own", SLOT_066, "pos", a25), delta("own", SLOT_066, "neg", a25), \
            delta("own", SLOT_066, "0", a25)
        gam_o = dp - dn                                           # (I,2)
        use = usable & np.all(np.isfinite(gam_o), 1)
        ui = np.flatnonzero(use)
        gamma = gam_o[ui].mean(1)
        split = S.spearman(gam_o[ui, 0], gam_o[ui, 1]) if ui.size >= 3 else None
        gc0_meta = md.get("gc0")
        ok0 = bool(gc0_meta is not None and gc0_meta <= GC0_TOL and z0 is not None and z0 <= GC0_TOL and fin
                   and split is not None and split >= GC0_SPLIT_MIN)
        r = {"n_items": I, "n_usable": int(ui.size), "gc0_meta_max_diff": gc0_meta, "zero_hook_label_diff": z0,
             "finite": fin, "split_half": split, "GC0_model": ok0, "gamma_mean": float(gamma.mean()) if ui.size
             else None}
        if ui.size < 2:
            r.update(GC1_model=False, reason="fewer than 2 usable items")
            per[key] = r
            continue
        bidx = C.rng(seed, D2_SET_INDEX, 4, 7, int(md["index"])).integers(0, ui.size, (n_boot, ui.size))
        r["gamma_lb"] = _lb(gamma[bidx].mean(1))
        r["GC1_model"] = bool(r["gamma_lb"] > 0)
        # GC2: Delta(w) on g with item fixed effects, trigram-similarity gap and length gap
        dw = np.stack([dp[ui].mean(1), d0[ui].mean(1), dn[ui].mean(1)], 1)          # (U,3)
        gw = np.asarray(md["g"], dtype=np.float64)[SLOT_066][ui]                     # (U,3)
        wrow = np.asarray(md["w"], dtype=np.int64)[SLOT_066][ui]
        iset = np.asarray(md["item_set"], dtype=np.int64)[ui]
        tg, lg = np.empty((ui.size, 3)), np.empty((ui.size, 3))
        for u in range(ui.size):
            ws = md["words"][int(iset[u])]
            q, b, c = items[ui[u]]
            for j in range(3):
                w = ws[int(wrow[u, j])]
                tg[u, j] = S.trigram_dist(w, ws[c]) - S.trigram_dist(w, ws[b])     # similarity to b minus to c
                lg[u, j] = abs(len(w) - len(ws[b])) - abs(len(w) - len(ws[c]))

        def gcoef(sel):
            Y = dw[sel] - dw[sel].mean(1, keepdims=True)
            X = np.stack([gw[sel], tg[sel], lg[sel]], 2)
            X = X - X.mean(1, keepdims=True)
            beta, *_ = np.linalg.lstsq(X.reshape(-1, 3), Y.reshape(-1), rcond=None)
            return float(beta[0])
        r["gc2_coef"] = gcoef(np.arange(ui.size))
        r["gc2_lb"] = _lb([gcoef(bidx[b]) for b in range(n_boot)])
        r["GC2_model"] = bool(r["gc2_lb"] > 0)
        # GC3: transport against mispaired
        tp_, tn_ = delta("transport", SLOT_066, "pos", a25), delta("transport", SLOT_066, "neg", a25)
        mp_, mn_ = delta("mispaired", SLOT_066, "pos", a25), delta("mispaired", SLOT_066, "neg", a25)
        gtr = (tp_ - tn_)[ui].mean(1)
        gmi = (mp_ - mn_)[ui].mean(1)
        diff = gtr - gmi
        if np.all(np.isfinite(diff)):
            r["gc3_mean"] = float(diff.mean())
            r["gc3_lb"] = _lb(diff[bidx].mean(1))
            r["GC3_model"] = bool(r["gc3_lb"] > 0)
            r["gamma_transport_over_self"] = float(gtr.mean() / gamma.mean()) if gamma.mean() != 0 else None
        else:
            r.update(GC3_model=False, gc3_reason="non-finite transport margins")
        rnd = delta("random", SLOT_066, None, a25)
        r["random_delta_mean"] = None if rnd is None else float(np.nanmean(rnd[ui]))
        r["dose_w0_mean"] = float(d0[ui].mean())
        per[key] = r
    remaining = [k for k in keys if per[k]["GC0_model"]]
    gc0 = len(remaining) >= D2_MIN_MODELS
    gc1_models = [k for k in remaining if per[k].get("GC1_model")]
    gc1 = gc0 and len(gc1_models) >= GC1_MIN
    gc2 = gc0 and bool(gc1_models) and all(per[k].get("GC2_model") for k in gc1_models)
    gc3_pass = [k for k in keys if k in remaining and per[k].get("GC3_model")]
    gc3 = gc0 and len(gc3_pass) >= GC3_MIN
    return {"per_model": per, "remaining": remaining, "GC0": bool(gc0), "GC1": bool(gc1), "GC2": bool(gc2),
            "GC3": bool(gc3), "gc1_models": gc1_models, "gc3_pairs_passing": gc3_pass,
            "pairs": {k: models[k].get("source") for k in keys}}


# ------------------------------------------------------------------------------------------ verdict

def verdict(gate_pass: dict) -> dict:
    """Contract section 5. Every axis INVALID if G0T or G0H fails. Ruling G-c of round 3: an assignment with
    G2_untestable = 1 reads OWN_AXIS_UNTESTABLE on the own axis, whatever G2, G3, G3b and G_EQ say."""
    def g(k):
        return int(gate_pass.get(k, 0)) == 1
    if not g("G0T") or not g("G0H"):
        return {"apparatus": "INVALID", "join": "INVALID", "own": "INVALID", "causal": "INVALID",
                "depth": "INVALID", "combined": "INVALID"}
    if g("G1") and g("G1R"):
        join = "JOINS_WORD_LEVEL"
    elif g("G1R"):
        join = "JOINS_WITHOUT_KINDS_ONLY"
    elif g("G1"):
        join = "JOINS_WITHIN_KINDS_ONLY"
    else:
        join = "NO_WORD_JOIN"
    geq = g("G_EQ") and not g("G_EQ_dropped")
    if g("G2_untestable"):
        own = "OWN_AXIS_UNTESTABLE"
    elif (g("G3") or g("G3b")) and not g("G2"):
        own = "INCONSISTENT"
    elif g("G2") and g("G3") and g("G3b"):
        own = "OWN_SEEN"
    elif g("G2") and g("G3") and g("G3b_untestable"):
        own = "OWN_SEEN_BEYOND_SIZE_SIBLINGS"
    elif g("G2") and not g("G3"):
        own = "SHARED_AND_FAMILY_ONLY" if (geq and not g("G3b")) else "OWN_OR_FAMILY_ONLY"
    elif not g("G2") and geq:
        own = "SHARED_MAP_ONLY"
    else:
        own = "INCONCLUSIVE"
    if not g("GC0"):
        causal = "VOID"
    elif g("GC1") and g("GC2"):
        causal = "READ_GEOMETRY_USED" + ("_AND_TRANSPORTS" if g("GC3") else "")
    else:
        causal = "CORRELATIONAL_ONLY"
    depth = "DEPTH_MATTERS" if g("G_L1") else ""
    return {"apparatus": "VALID", "join": join, "own": own, "causal": causal, "depth": depth,
            "combined": "__".join(x for x in (join, own, causal, depth) if x)}


def plan_gates_fence(smoke_verdict: str = "SMOKE_NOT_SCORED") -> dict:
    """The plan's gates fence, generated from verdict(): one gate per GATE_IDS key reading
    result.gate_pass.<key> >= 1, and outcome rows covering all 2^16 assignments, merged into disjoint cubes
    that share a verdict (row order does not matter). Checked here on every assignment: each assignment lies
    in exactly one row and that row's verdict is verdict() of the assignment."""
    n = len(GATE_IDS)
    cur = {}
    want = []
    for bits in range(1 << n):
        c = tuple((bits >> i) & 1 for i in range(n))
        cur[c] = verdict({g: c[i] for i, g in enumerate(GATE_IDS)})["combined"]
        want.append(cur[c])
    merged = True
    while merged:
        merged = False
        for j in range(n):
            new, used = {}, set()
            for c, vd in cur.items():
                if c in used:
                    continue
                if c[j] != 2:
                    o = c[:j] + (1 - c[j],) + c[j + 1:]
                    if o not in used and cur.get(o) == vd:
                        new[c[:j] + (2,) + c[j + 1:]] = vd
                        used.update((c, o))
                        merged = True
                        continue
                new[c] = vd
            cur = new
    rows = [{"when": {g: bool(c[i]) for i, g in enumerate(GATE_IDS) if c[i] != 2}, "verdict": vd}
            for c, vd in sorted(cur.items())]
    A = ((np.arange(1 << n)[:, None] >> np.arange(n)[None, :]) & 1).astype(bool)
    hits = np.zeros(1 << n, dtype=np.int64)
    want = np.array(want, dtype=object)
    for r in rows:
        mk = np.ones(1 << n, dtype=bool)
        for g, val in r["when"].items():
            mk &= A[:, GATE_IDS.index(g)] == val
        hits += mk
        if np.any(want[mk] != r["verdict"]):
            raise TviError("plan_gates_fence: a merged row disagrees with verdict() on an assignment")
    if not np.all(hits == 1):
        raise TviError("plan_gates_fence: rows are not a disjoint cover of every assignment")
    gates = {g: {"metric": f"result.gate_pass.{g}", "op": ">=", "value": 1} for g in GATE_IDS}
    return {"receipt_pointer": "", "gates": gates, "outcomes": rows, "smoke_verdict": smoke_verdict}


# ------------------------------------------------------------------------------------------ the world

class World:
    """Keys, families, indices, depths and sets of one scoring run (sealed: the model table; smoke: the
    smoke-* outputs under OUT, families and indices from the table when the repository is a table model)."""

    def __init__(self, out, mode: str, seed: int, prereg, n_boot: int, procs: int):
        self.out, self.mode, self.seed, self.prereg = Path(out), mode, int(seed), prereg
        self.n_boot, self.procs = int(n_boot), int(procs)
        self.strict = mode == "sealed"
        self._mats, self._hv = {}, {}
        if mode == "sealed":
            self.sets, self.gated, self.jset = ("J", "N", "R"), ("N", "R"), "J"
            self.kind_join, self.r_join = ("J", "N"), ("R",)
            ws = C.word_sets()
            self.words = {s: ws[s] for s in self.sets}
            self.keys = list(C.KEYS)
            self.fam = dict(C.FAMILY_OF)
            self.idx = {m.key: m.index for m in C.MODELS}
            self.L = {m.key: m.n_layers for m in C.MODELS}
            self.read = {m.key: m.read_layer for m in C.MODELS}
            self.stored = {m.key: m.stored_key for m in C.MODELS}
            self.repo = {m.key: m.repo for m in C.MODELS}
            self.twins = [(p, i, b) for p, (i, b) in C.TWIN_PAIRS.items()]
            self.d2 = list(C.D2_KEYS)
            self.source = {m.key: m.transport_source for m in C.MODELS if m.d2}
            self.instruct = {m.key: m.instruct for m in C.MODELS}
            self.n_params = {m.key: m.n_params for m in C.MODELS}
            # ruling S8 (S6: the table is read once against the plan's line when the prereg carries it)
            exp = prereg.get("sealed_table_sha256") if isinstance(prereg, dict) else None
            self.text_keys = tuple(C.sealed_text_keys(C.load_sealed_table(expect_sha256=exp)))
        else:
            self.sets, self.gated, self.jset = ("S",), ("S",), "S"
            self.kind_join, self.r_join = ("S",), ()
            self.words = {"S": list(C.SMOKE_WORDS)}
            found = {}
            for stage in ("layers", "text", "d2"):
                root = C.stage_dir(out, stage)
                if root.is_dir():
                    for p in sorted(root.glob("smoke-*")):
                        mf = p / "meta.json"
                        if p.is_dir() and mf.is_file():
                            found.setdefault(p.name, json.loads(mf.read_text(encoding="utf-8")).get("repo"))
            if not found:
                raise TviError("smoke: no smoke-* outputs under OUT")
            self.keys = sorted(found, key=lambda k: (C.BY_REPO[found[k]].index if found[k] in C.BY_REPO
                                                     else 10 ** 3, k))
            self.repo = dict(found)
            self.fam, self.idx, self.L, self.read, self.stored = {}, {}, {}, {}, {}
            for i, k in enumerate(self.keys):
                row = C.BY_REPO.get(found[k])
                self.fam[k] = row.family if row else k
                self.idx[k] = row.index if row else 100 + i
                self.stored[k] = ""
                lm = C.stage_dir(out, "layers", k) / "meta.json"
                if lm.is_file():
                    mf = json.loads(lm.read_text(encoding="utf-8"))["model_facts"]
                    self.L[k], self.read[k] = int(mf["n_layers"]), int(mf["read_layer"])
            byrow = {C.BY_REPO[found[k]].key: k for k in self.keys if found[k] in C.BY_REPO}
            self.twins = [(p, byrow[i], byrow[b]) for p, (i, b) in C.TWIN_PAIRS.items() if i in byrow and b in byrow]
            d2root = C.stage_dir(out, "d2")
            self.d2 = [k for k in self.keys if (d2root / k).is_dir()]
            self.source = {k: k for k in self.d2}
            # covariates of R from the table row of the repository; a repository outside the table: 0 and None
            self.instruct = {k: (C.BY_REPO[found[k]].instruct if found[k] in C.BY_REPO else 0) for k in self.keys}
            self.n_params = {k: (C.BY_REPO[found[k]].n_params if found[k] in C.BY_REPO else None)
                             for k in self.keys}
            self.text_keys = tuple(self.keys)
        self.score_dir = C.stage_dir(out, "score")

    def inp_base(self) -> dict:
        return {"seed": self.seed, "fam": self.fam, "idx": self.idx, "twins": self.twins, "strict": self.strict,
                "n_boot": self.n_boot, "gated": list(self.gated), "instruct": dict(self.instruct),
                "n_params": dict(self.n_params)}

    # records
    def records(self) -> dict:
        if not hasattr(self, "_rec"):
            d = C.stage_dir(self.out, "records")
            C.check_done(d)
            extra = json.loads((d / C.DONE_NAME).read_text(encoding="ascii")).get("extra", {})
            if extra.get("mode") != self.mode:
                raise TviError(f"records are mode {extra.get('mode')}, scoring runs as {self.mode}")
            if self.prereg is not None and extra.get("prereg_sha256") != self.prereg["sha256"]:
                raise TviError("records name another plan sha256")
            common = json.loads((d / "common.json").read_text(encoding="utf-8"))
            with np.load(d / "common.npz", allow_pickle=False) as z:
                masks = {s: z[f"{s}|mask"].astype(bool) for s in self.sets}
            summ, arrs = {}, {}
            for k in self.keys:
                if (d / f"{k}.json").is_file():
                    summ[k] = json.loads((d / f"{k}.json").read_text(encoding="utf-8"))["sets"]
                    arrs[k] = np.load(d / f"{k}.npz", allow_pickle=False)
            self._rec = {"common": common, "masks": masks, "summ": summ, "arrs": arrs}
        return self._rec

    # layers
    def layer_meta(self, k: str) -> dict:
        return json.loads((C.stage_dir(self.out, "layers", k) / "meta.json").read_text(encoding="utf-8"))

    def mats(self, k: str, s: str, g: str = "all") -> np.ndarray:
        """(L-1, n, n) float32 matrices of group g; only the 'all' group is cached whole."""
        key = (k, s, g)
        if key in self._mats:
            return self._mats[key]
        with np.load(C.stage_dir(self.out, "layers", k) / "mats.npz", allow_pickle=False) as z:
            M = z[f"{s}|{g}"].astype(np.float32)
        n = _n_of(s)
        if M.shape != (self.L[k] - 1, n, n):
            raise TviError(f"layers/{k} {s}|{g} shape {M.shape}, expected ({self.L[k] - 1},{n},{n})")
        if not np.all(np.isfinite(M)):
            raise TviError(f"layers/{k} {s}|{g} holds non-finite values")
        if g == "all":
            self._mats[key] = M
        return M

    def layer_mat(self, k: str, s: str, l: int, g: str = "all") -> np.ndarray:
        """(n, n) float64 matrix at hidden index l; halves are kept at the read layer only."""
        if g == "all":
            return self.mats(k, s, g)[l - 1].astype(np.float64)
        if l != self.read[k]:
            raise TviError(f"template halves are read at the 0.66 layer only ({k}, {l})")
        key = (k, s, g, "read")
        if key not in self._mats:
            self._mats[key] = self.mats(k, s, g)[l - 1].astype(np.float64)
        return self._mats[key]

    def hvec(self, k: str, s: str, l: int, g: str = "all") -> np.ndarray:
        """Q2 vector of hidden matrix (k, set, layer index l) on the global cells of the set."""
        key = (k, s, l, g)
        if key not in self._hv:
            cells = _cells_of(s)
            mask = self.records()["masks"][s]
            M = self.layer_mat(k, s, l, g)
            self._hv[key] = S.q2_transform(M[cells[:, 0], cells[:, 1]], s, mask, cells)
        return self._hv[key]

    def stage_path(self, n: int) -> Path:
        return self.score_dir / STAGE_FILES[n]

    def input_digest(self) -> dict:
        """sha256 of every input DONE file on disk now: records, and text, layers and d2 per model key."""
        out = {"records": None, "text": {}, "layers": {}, "d2": {}}
        rd = C.stage_dir(self.out, "records") / C.DONE_NAME
        if rd.is_file():
            out["records"] = C.sha256_file(rd)
        for stage in ("text", "layers", "d2"):
            root = C.stage_dir(self.out, stage)
            for k in self.keys:
                dn = root / k / C.DONE_NAME
                if dn.is_file():
                    out[stage][k] = C.sha256_file(dn)
        return out

    def need(self, n: int) -> dict:
        p = self.stage_path(n)
        if not p.is_file():
            raise TviError(f"stage {n} output {p.name} is missing: run the stages in order")
        return json.loads(p.read_text(encoding="utf-8"))

    def write_stage(self, n: int, obj: dict) -> None:
        p = self.stage_path(n)
        if p.exists():
            raise Refused(f"refusing to overwrite {p.name}")
        prior = {}
        for j in range(1, n):
            if not self.stage_path(j).is_file():
                raise TviError(f"stage {j} output is missing; stage {n} refuses to run")
            prior[str(j)] = C.sha256_file(self.stage_path(j))
        obj = dict(obj, prior_stage_sha256=prior)      # the chain: stage n was written after stages 1..n-1
        obj["input_sha256"] = self.input_digest()      # the inputs on disk when stage n was written
        C.write_json_atomic(p, _clean(obj))
        print(f"[score] wrote {p.name}", flush=True)


# ------------------------------------------------------------------------------------------ stages

def stage1(W: World) -> dict:
    """G0T from records alone (no hidden array is read)."""
    rec = W.records()
    out = {"stage": 1, "per_set": {}, "per_model": {}}
    for s in W.sets:
        ent, q1, rho = [], [], {}
        for k in sorted(rec["summ"], key=lambda x: W.idx[x]):
            sm = rec["summ"][k][s]
            mm, vr, rl = sm.get("median_mass"), sm.get("valid_rate"), sm.get("rel_margin")
            mine = bool(mm is not None and mm >= MASS_MIN and vr is not None and vr >= VALID_RATE_MIN
                        and rl is not None and rl >= REL_MIN[s])
            if mine != bool(sm["g0t_pass"]):
                raise TviError(f"G0T of {k} on {s}: records say {sm['g0t_pass']}, the bar gives {mine}")
            out["per_model"].setdefault(k, {})[s] = {"median_mass": mm, "valid_rate": vr, "rel_margin": rl,
                                                     "g0t_pass": mine, "enters_q1": bool(sm["enters_q1"]),
                                                     "reasons": sm.get("reasons", []), "pos_A_rate": sm.get("pos_A_rate"),
                                                     "rel_binary": sm.get("rel_binary")}
            if mine:
                ent.append(k)
                rho[k] = rl
                if sm["enters_q1"]:
                    q1.append(k)
        cm = rec["common"][s]
        q2 = list(cm["entering"])
        if any(k not in ent for k in q2):
            raise TviError(f"{s}: records' Q2 entering list holds a model that fails G0T")
        if C.array_sha256(rec["masks"][s]) != cm["mask_sha256"]:
            raise TviError(f"{s}: common.npz mask differs from common.json")
        out["per_set"][s] = {"g0t_entering": ent, "n_entering": len(ent), "q1_entering": q1, "q2_entering": q2,
                             "dropped_for_cells": cm["dropped_for_cells"], "cells_kept": int(rec["masks"][s].sum()),
                             "n_cells": int(rec["masks"][s].size), "mask_sha256": cm["mask_sha256"], "rho_t": rho}
    counts = {s: out["per_set"][s]["n_entering"] for s in W.sets}
    rmeta = json.loads((C.stage_dir(W.out, "records") / "meta.json").read_text(encoding="utf-8"))
    dropped = dict(rmeta.get("dropped_text") or {})
    out["dropped_text"] = {k: dropped[k] for k in sorted(dropped)}      # a DROPPED.json with its reason
    out["missing_text"] = [k for k in W.keys if k not in rec["summ"] and k not in dropped
                           and (W.mode != "sealed" or k in W.text_keys)]   # no text output at all
    out["text_keys"] = list(W.text_keys)
    out["gate"] = {"G0T": gate(f"at least {G0T_MIN_RECORDS} records enter on each of {list(W.sets)}", counts,
                               all(v >= G0T_MIN_RECORDS for v in counts.values()))}
    return out


def _cos_rows(a, b) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-30)


def _half_rel(W: World, k: str, s: str) -> float:
    cells = _cells_of(s)
    allm = np.ones(cells.shape[0], dtype=bool)
    rl = W.read[k]
    a = W.layer_mat(k, s, rl, "t123")[cells[:, 0], cells[:, 1]]
    b = W.layer_mat(k, s, rl, "t4567")[cells[:, 0], cells[:, 1]]
    return S.spearman_brown(S.spearman(S.q2_transform(a, s, allm, cells), S.q2_transform(b, s, allm, cells)))


def _x0_rows(W: World, keys: list, s: str) -> np.ndarray:
    rec = W.records()
    mask = rec["masks"][s]
    return np.stack([rec["arrs"][k][f"{s}|x0"].astype(np.float64)[mask] for k in keys])


def stage2(W: World) -> dict:
    """G0H controls, template-half reliabilities, twin testability (no text vector is read)."""
    st1 = W.need(1)
    lay_root = C.stage_dir(W.out, "layers")
    loaded, dropped = [], []
    for k in W.keys:
        d = lay_root / k
        if d.is_dir() and (d / C.DONE_NAME).is_file():
            C.check_done(d)
            meta = W.layer_meta(k)
            if meta.get("mode") != W.mode:
                raise TviError(f"layers/{k} is mode {meta.get('mode')}, scoring runs as {W.mode}")
            if W.prereg is not None and (meta.get("prereg") or {}).get("sha256") != W.prereg["sha256"]:
                raise TviError(f"layers/{k} names another plan")
            mf = meta["model_facts"]
            if int(mf["n_layers"]) != W.L[k] or int(mf["read_layer"]) != W.read[k]:
                raise TviError(f"layers/{k}: depth or read layer differs from the table")
            loaded.append(k)
        else:
            dropped.append(k)
    out = {"stage": 2, "loaded": loaded, "dropped": dropped, "controls": {}, "half_rel": {}, "hidden_ok": {}}
    stored_reps = None
    if W.mode == "sealed" and any(W.stored.get(k) for k in loaded):
        stored_reps, _, ctl = _rf().load()
        out["stored_load_control"] = {k: ctl[k] for k in ("old_models_present", "n_new_models", "inputs_ok")}
    all_ok = bool(loaded)
    rep_set = "N" if W.mode == "sealed" else "S"
    for k in loaded:
        with np.load(lay_root / k / "states_read.npz", allow_pickle=False) as z:
            rd = {f: z[f] for f in z.files}
        rc = _cos_rows(rd[f"repeat|{rep_set}|all"], rd[f"{rep_set}|all"][:rd[f"repeat|{rep_set}|all"].shape[0]])
        c = {"repeat_min_cos": float(rc.min()), "repeat_ok": bool(rc.min() >= G0H_COS)}
        if stored_reps is not None and W.stored.get(k):
            mins = {}
            for s in C.SETS:
                ref = stored_reps[s][W.stored[k]]
                if ref.shape != rd[f"{s}|all"].shape:
                    raise TviError(f"{k} {s}: stored shape {ref.shape} vs extracted {rd[f'{s}|all'].shape}")
                mins[s] = float(_cos_rows(rd[f"{s}|all"], ref).min())
            c["stored_min_cos"] = mins
            c["stored_ok"] = bool(min(mins.values()) >= G0H_COS)
        else:
            c["stored_ok"] = None
        c["ok"] = bool(c["repeat_ok"] and c["stored_ok"] is not False)
        all_ok = all_ok and c["ok"]
        out["controls"][k] = c
    for s in W.sets:
        ok = []
        for k in loaded:
            r = _half_rel(W, k, s)
            out["half_rel"].setdefault(k, {})[s] = r
            if r >= HALF_REL_MIN:
                ok.append(k)
        out["hidden_ok"][s] = sorted(ok, key=lambda x: W.idx[x])
    # twin testability on the gated sets
    hin = W.inp_base()
    hin.update(text_keys=[], hidden_keys=[], sets={})
    for s in W.gated:
        tk = st1["per_set"][s]["q2_entering"]
        hk = out["hidden_ok"][s]
        if not hk:
            raise TviError(f"stage 2: no hidden matrix passes the template-half bar on {s}")
        hin["sets"][s] = {"text_keys": tk, "hidden_keys": hk, "x0": _x0_rows(W, tk, s) if tk else np.zeros((0, 0, 5)),
                          "pairs": _cells_of(s)[W.records()["masks"][s]],
                          "h": np.stack([W.hvec(k, s, W.read[k]) for k in hk]),
                          "h123": np.stack([W.hvec(k, s, W.read[k], "t123") for k in hk]),
                          "h4567": np.stack([W.hvec(k, s, W.read[k], "t4567") for k in hk])}
    out["twins"] = twin_testability(hin, W.gated, W.n_boot)
    out["n_testable"] = sum(1 for v in out["twins"].values() if v["testable"])
    nc = {}
    for s in W.sets:
        for k, rt in st1["per_set"][s]["rho_t"].items():
            rh = out["half_rel"].get(k, {}).get(s)
            nc.setdefault(k, {})[s] = math.sqrt(rt * rh) if (rh is not None and rt > 0 and rh > 0) else None
    out["noise_ceiling"] = nc
    out["gate"] = {"G0H": gate("every loaded model: repeat rows cosine >= 0.999; every stored model: per-word "
                               "cosine >= 0.999 against run_forward.load() on all 576 words",
                               {k: out["controls"][k]["ok"] for k in loaded}, all_ok, computable=bool(loaded),
                               reason=None if loaded else "no hidden extraction loaded")}
    return out


def stage3(W: World) -> dict:
    st1, st2 = W.need(1), W.need(2)
    rec = W.records()
    cache = W.score_dir / "search_cache"
    dicts = None
    if W.mode == "sealed":
        with np.load(HERE / "dictionaries_forward.npz", allow_pickle=False) as z:
            dicts = {k: z[k] for k in z.files}
    out = {"stage": 3, "per_set": {}}
    for s in W.sets:
        q1 = {k: rec["arrs"][k][f"{s}|Q1"].astype(np.float64) for k in st1["per_set"][s]["q1_entering"]}
        hid = {k: W.layer_mat(k, s, W.read[k]) for k in st2["hidden_ok"][s]}
        if not q1 or not hid:
            out["per_set"][s] = {"computable": False, "pass": False,
                                 "reason": "no Q1 record" if not q1 else "no hidden matrix"}
            continue
        out["per_set"][s] = join_set(q1, hid, s, W.seed, W.procs, cache, words=W.words[s][:_n_of(s)], fam=W.fam,
                                     idx=W.idx, stored=W.stored, dicts=dicts)
    g1 = [out["per_set"][s] for s in W.kind_join]
    g1r = [out["per_set"][s] for s in W.r_join]
    out["gate"] = {
        "G1": gate("J and N: pooled within-kind accuracy given the right kind >= 0.25, >= 0.08 above the best "
                   "impostor, ceil(2n/3) records above their 99th null percentile",
                   {s: {k: out["per_set"][s].get(k) for k in ("mean", "best_impostor", "n_above_null", "need",
                                                              "n_records")} for s in W.kind_join},
                   all(r.get("pass") for r in g1), computable=bool(g1) and all(r.get("computable") for r in g1),
                   reason=None if g1 else "no kinds set"),
        "G1R": gate("R: pooled exact top-1 >= 0.10, >= 0.05 above the best impostor, ceil(2n/3) records above "
                    "their 99th null percentile",
                    {s: {k: out["per_set"][s].get(k) for k in ("mean", "best_impostor", "n_above_null", "need",
                                                               "n_records")} for s in W.r_join},
                    all(r.get("pass") for r in g1r), computable=bool(g1r) and all(r.get("computable") for r in g1r),
                    reason=None if g1r else "no set without kinds in this run")}
    return out


def _q2_inp(W: World, sets, st1: dict, st2: dict) -> dict:
    rec = W.records()
    inp = W.inp_base()
    inp.update(text_keys=[], hidden_keys=[], sets={}, testable=st2["twins"])
    for s in sets:
        tk = list(st1["per_set"][s]["q2_entering"])
        hk = list(st2["hidden_ok"][s])
        mask = rec["masks"][s]
        cells = _cells_of(s)
        T = np.stack([S.q2_transform(rec["arrs"][k][f"{s}|q2_raw"].astype(np.float64), s, mask, cells)
                      for k in tk]) if tk else np.zeros((0, int(mask.sum())))
        inp["sets"][s] = {"text_keys": tk, "hidden_keys": hk, "t": T, "x0": _x0_rows(W, tk, s) if tk else None,
                          "pairs": cells[mask], "rho_t": np.array([st1["per_set"][s]["rho_t"][k] for k in tk]),
                          "h": np.stack([W.hvec(k, s, W.read[k]) for k in hk]),
                          "rho_h": {k: st2["half_rel"][k][s] for k in hk}}
    return inp


def _q2_ready(inp: dict, sets) -> str | None:
    for s in sets:
        d = inp["sets"][s]
        if len(d["text_keys"]) < 2 or len(d["hidden_keys"]) < SMOKE_POOL_MIN + 1:
            return f"{s}: {len(d['text_keys'])} records, {len(d['hidden_keys'])} hidden matrices"
    return None


def _strip_q2(res: dict) -> dict:
    out = dict(res)
    out["per_set"] = {}
    for s, r in res["per_set"].items():
        out["per_set"][s] = {k: v for k, v in r.items()}
    return out


def _g2_untestable_sets(inp: dict, fam: dict, sets) -> list:
    """Gated sets on which fewer than G2_MIN_FAMILIES text families have a row with an own hidden column (the
    sign flip of G2 cannot be tested there), counted from the entering keys alone."""
    out = []
    for s in sets:
        d = inp["sets"][s]
        hk = set(d["hidden_keys"])
        if len({fam[m] for m in d["text_keys"] if m in hk}) < G2_MIN_FAMILIES:
            out.append(s)
    return out


def stage4(W: World) -> dict:
    st1, st2 = W.need(1), W.need(2)
    W.need(3)
    sets = [W.jset] + [s for s in W.gated if s != W.jset] if W.mode == "sealed" else list(W.gated)
    inp = _q2_inp(W, sets, st1, st2)
    if W.jset in inp["sets"] and W.jset not in W.gated and _q2_ready(inp, [W.jset]):
        del inp["sets"][W.jset]
    why = _q2_ready(inp, W.gated)
    out = {"stage": 4, "look": 1}
    if why:
        out.update(computable=False, reason=why, G2=False, G3=False, G3b=False,
                   G3b_untestable=bool(st2["n_testable"] < G3B_MIN_PAIRS),
                   G2_untestable_sets=_g2_untestable_sets(inp, W.fam, W.gated))
        return out
    t0 = time.time()
    res = score_q2(inp, 1)
    out.update(computable=True, result=_strip_q2(res), G2=res["G2"], G3=res["G3"], G3b=res["G3b"],
               G3b_untestable=res["G3b_untestable"], G2_untestable_sets=res["G2_untestable_sets"],
               seconds=round(time.time() - t0, 1))
    return out


def _vec_of(W, s: str):
    """vec(key) for tvi_stats.build_pool_spec: key = (hidden key, hidden index l) -> W.hvec(key, s, l)."""
    return lambda key: W.hvec(key[0], s, key[1])


def _depth_pool(W, s: str, k: str, l: int, pool: list) -> tuple:
    """Pool vector keys of a hidden cell (k, l) at matched depth: (j, matched_index(l, L_k, L_j)) for j in pool."""
    return tuple((j, S.matched_index(l, W.L[k], W.L[j])) for j in pool)


def stage5(W: World) -> dict:
    """Part C: l*(m,k) chosen on J (argmax over indices, ties lower; every cell (m, (k, l)) controlled by the
    full span of pool(k) read at matched depth), second look on the gated sets at l*, depth gain G(m) with
    bootstrap (purpose 5), profiles and the D1 peak (purpose 6)."""
    st1, st2, st4 = W.need(1), W.need(2), W.need(4)
    W.need(3)
    out = {"stage": 5}
    if not st4.get("computable"):
        out.update(computable=False, reason="part B at 0.66 was not computable", G2=False, G3=False, G3b=False,
                   G_L1=False)
        return out
    J = W.jset
    rec = W.records()
    tkJ = list(st1["per_set"][J]["q2_entering"])
    hkJ = list(st2["hidden_ok"][J])
    maskJ = rec["masks"][J]
    cellsJ = _cells_of(J)
    lstar, curves = {}, {}
    t0 = time.time()
    if tkJ:
        TJ = np.stack([S.q2_transform(rec["arrs"][m][f"{J}|q2_raw"].astype(np.float64), J, maskJ, cellsJ)
                       for m in tkJ])
        XJ = _x0_rows(W, tkJ, J)
        for k in hkJ:
            pk = pool_keys(k, hkJ, W.fam, W.idx, W.strict)
            cl = [(i, l - 1, i, (k, l), _depth_pool(W, J, k, l, pk), l) for l in range(1, W.L[k])
                  for i in range(len(tkJ))]
            Pk = S.pool_partial(TJ, XJ, S.build_pool_spec((len(tkJ), W.L[k] - 1), cl, _vec_of(W, J)))
            for i, m in enumerate(tkJ):
                lstar[f"{m}|{k}"] = S.peak_index(Pk[i], 1)
                curves[f"{m}|{k}"] = Pk[i]
    print(f"[score C] l* chosen on {J} for {len(lstar)} cells in {time.time() - t0:.0f} s", flush=True)
    out["lstar"] = lstar
    out["J_curves"] = {k: v for k, v in curves.items()}
    # second look on the gated sets
    inp = _q2_inp(W, list(W.gated), st1, st2)
    out["fallback"] = _matched_cells(W, inp, lambda m, k: lstar.get(f"{m}|{k}"))
    why = _q2_ready(inp, W.gated)
    if why:
        out.update(computable=False, reason=why, G2=False, G3=False, G3b=False, G_L1=False)
        return out
    res2 = score_q2(inp, 2)
    out["look2"] = _strip_q2(res2)
    out.update(G2=res2["G2"], G3=res2["G3"], G3b=res2["G3b"], G3b_untestable=res2["G3b_untestable"],
               G2_untestable_sets=res2["G2_untestable_sets"])
    # depth gain G(m): the 0.66 term uses the l* term's matched-depth pool rule (gate G-L1), so G(m) is
    # exactly 0 when l* is the 0.66 layer in every cell; stage 4 (part B) keeps its own 0.66 pools.
    inp0 = _q2_inp(W, list(W.gated), st1, st2)
    _matched_cells(W, inp0, lambda m, k: W.read[k])
    gains = _depth_gains(W, inp, inp0, {s: res2["per_set"][s]["P"] for s in W.gated})
    # n = every model entering Q2 on at least one gated set; a model without a gain on every gated set (no
    # record on a set, or no own hidden matrix there) counts as failing, never leaves the denominator.
    ent = sorted({m for s in W.gated for m in inp["sets"][s]["text_keys"]}, key=lambda k: W.idx[k])
    comp = [m for m in ent if m in gains and all(s in gains[m] for s in W.gated)]
    npass = sum(1 for m in comp if all(gains[m][s]["lb"] > 0 for s in W.gated))
    out["depth_gain"] = gains
    out["G_L1_counts"] = {"n": len(ent), "n_computable": len(comp), "n_pass": npass, "need": S.ceil23(len(ent))}
    out["G_L1"] = bool(ent and npass >= S.ceil23(len(ent)))
    # profiles against relative depth (reported) and the D1 peak on J
    prof = {}
    for s in list(W.sets):
        tk = list(st1["per_set"][s]["q2_entering"])
        hk = list(st2["hidden_ok"][s])
        mask = rec["masks"][s]
        cells = _cells_of(s)
        pools = {k: pool_keys(k, hk, W.fam, W.idx, W.strict) for k in hk}
        nk = len(hk)
        for m in tk:
            if m not in hk:
                continue
            t = S.q2_transform(rec["arrs"][m][f"{s}|q2_raw"].astype(np.float64), s, mask, cells)
            x0m = rec["arrs"][m][f"{s}|x0"].astype(np.float64)[mask]
            cl = [(k, S.matched_index(l, W.L[m], W.L[k]) if k != m else l) for l in range(1, W.L[m]) for k in hk]
            pc = [(0, c, 0, (k, lk), _depth_pool(W, s, k, lk, pools[k]), c // nk) for c, (k, lk) in enumerate(cl)]
            spec_m = S.build_pool_spec((1, len(cl)), pc, _vec_of(W, s))
            P = S.pool_partial(t[None], x0m[None], spec_m)[0]
            prof_m = _profile(P, cl, m, hk, W.fam, W.L[m])
            entry = {"rel_depth": [l / W.L[m] for l in range(1, W.L[m])], "own_minus_other": prof_m,
                     "selection_contaminated": s == J}
            # D1 peak interval on every set; only N and R may claim a located peak (J chose the layers)
            n, kinds = _n_of(s), C.has_kinds(s)
            pairs = cells[mask]
            lut = S.kept_lookup(pairs, np.ones(pairs.shape[0], dtype=bool), n)
            wb = S.word_bootstrap(C.rng(W.seed, _si(s), 4, PURPOSE["D1"], W.idx[m]), W.n_boot, n, kinds)
            peaks = np.empty(W.n_boot)
            for b in range(W.n_boot):
                ix = S.boot_cells(wb[b], pairs, None, kinds, lut)
                Pb = S.pool_partial(t[None], x0m[None], spec_m, ix)[0]
                peaks[b] = (int(np.argmax(_profile(Pb, cl, m, hk, W.fam, W.L[m]))) + 1) / W.L[m]
            lo, hi = S.boot_bounds(peaks)
            entry.update(peak_rel_depth=(int(np.argmax(prof_m)) + 1) / W.L[m], peak_interval=[lo, hi],
                         peak_located=bool(s != J and hi - lo < PEAK_WIDTH))
            prof.setdefault(m, {})[s] = entry
    out["profiles"] = prof
    out["computable"] = True
    out["seconds"] = round(time.time() - t0, 1)
    return out


def _matched_cells(W, inp, layer_of) -> dict:
    """Fill spec of every gated set of inp: hidden model k read at layer_of(m, k) (None: the 0.66 layer,
    recorded as a fallback), its pool(k) read at S.matched_index(that layer, L_k, L_c) for each pool model c;
    cells with the same pool vectors share one Gram block. Returns the fallbacks."""
    fallback = {}
    for s in W.gated:
        d = inp["sets"][s]
        tk, hk = d["text_keys"], d["hidden_keys"]
        pools = {k: pool_keys(k, hk, W.fam, W.idx, W.strict) for k in hk}
        cl = []
        for i, m in enumerate(tk):
            for j, k in enumerate(hk):
                ls = layer_of(m, k)
                if ls is None:
                    ls = W.read[k]
                    fallback[f"{s}|{m}|{k}"] = "no choice on J: 0.66 layer used"
                pv = _depth_pool(W, s, k, ls, pools[k])
                cl.append((i, j, i, (k, ls), pv, pv))
        d["spec"] = S.build_pool_spec((len(tk), len(hk)), cl, _vec_of(W, s))
    return fallback


def _depth_gains(W, inp2, inp0, P2_of: dict) -> dict:
    """G(m) per gated set: own-minus-other at l* (inp2, observed P2_of[s]) minus own-minus-other at the 0.66
    layer (inp0, both filled by _matched_cells), with the word bootstrap of purpose 5."""
    gains = {}
    for s in W.gated:
        d0, d2 = inp0["sets"][s], inp2["sets"][s]
        tk, hk = d2["text_keys"], d2["hidden_keys"]
        rfam = [W.fam[m] for m in tk]
        cfam = [W.fam[k] for k in hk]
        P1 = observed_P(d0["t"], d0["x0"], d0["spec"])
        P2 = np.asarray(P2_of[s], dtype=np.float64)
        n, kinds = _n_of(s), C.has_kinds(s)
        pairs = d2["pairs"]
        lut = S.kept_lookup(pairs, np.ones(pairs.shape[0], dtype=bool), n)
        for i, m in enumerate(tk):
            if m not in hk:
                continue
            dg = np.array([hk.index(m)])
            om1 = omo_batch(P1[i:i + 1][None], dg, [rfam[i]], cfam)[0][0]
            om2 = omo_batch(P2[i:i + 1][None], dg, [rfam[i]], cfam)[0][0]
            sp0, sp2 = S.spec_rows(d0["spec"], [i]), S.spec_rows(d2["spec"], [i])
            wb = S.word_bootstrap(C.rng(W.seed, _si(s), 4, PURPOSE["G_L1"], W.idx[m]), W.n_boot, n, kinds)
            vals = np.empty(W.n_boot)
            for b in range(W.n_boot):
                ix = S.boot_cells(wb[b], pairs, None, kinds, lut)
                p1 = S.pool_partial(d0["t"][i:i + 1], d0["x0"][i:i + 1], sp0, ix)
                p2 = S.pool_partial(d2["t"][i:i + 1], d2["x0"][i:i + 1], sp2, ix)
                vals[b] = omo_batch(p2[None], dg, [rfam[i]], cfam)[0][0] - omo_batch(p1[None], dg, [rfam[i]], cfam)[0][0]
            gains.setdefault(m, {})[s] = {"G": om2 - om1, "lb": _lb(vals), "at_lstar": om2, "at_066": om1}
    return gains


def _profile(P, cl, m, hk, fam, Lm) -> np.ndarray:
    """Own-minus-other-family curve over m's own indices 1..Lm-1 from partials over cells cl."""
    P = np.asarray(P)
    nk = len(hk)
    out = np.empty(Lm - 1)
    for li in range(Lm - 1):
        row = {hk[c % nk]: P[li * nk + c % nk] for c in range(nk)}
        fams = {}
        for k, v in row.items():
            if fam[k] != fam[m]:
                fams.setdefault(fam[k], []).append(v)
        out[li] = row[m] - float(np.mean([np.mean(v) for v in fams.values()]))
    return out


def stage6(W: World) -> dict:
    st1, st2 = W.need(1), W.need(2)
    for j in (3, 4, 5):
        W.need(j)
    inp = _q2_inp(W, list(W.gated), st1, st2)
    out = {"stage": 6, "bound": GEQ_BOUND}
    why = _q2_ready(inp, W.gated)
    if why:
        out.update(computable=False, reason=why, G_EQ=False, G_EQ_dropped=GEQ_BOUND is None)
        return out
    res = score_geq(inp, GEQ_BOUND)
    out.update(computable=True, result=res, G_EQ=res["G_EQ"], G_EQ_dropped=res["G_EQ_dropped"])
    return out


def _load_d2(W: World, k: str) -> dict:
    d = C.stage_dir(W.out, "d2", k)
    C.check_done(d)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    if meta.get("mode") != W.mode:
        raise TviError(f"d2/{k} is mode {meta.get('mode')}, scoring runs as {W.mode}")
    if W.mode == "sealed" and (meta.get("prereg") or {}).get("sha256") != W.prereg["sha256"]:
        raise TviError(f"d2/{k} was made under another plan (prereg sha256 differs from this run's)")
    passes = json.loads((d / "passes.json").read_text(encoding="utf-8"))["passes"]
    with np.load(d / "d2_items.npz", allow_pickle=False) as z:
        it = {f: z[f] for f in z.files}
    with np.load(d / "choices.npz", allow_pickle=False) as z:
        ch = {f: z[f] for f in z.files}
    with np.load(d / "logits.npz", allow_pickle=False) as z:
        mg = z["margin"]
    nl = len(C.D2_FRACS)
    if W.mode == "sealed":
        ws = C.word_sets()
        words = {C.SET_INDEX["J"]: ws["J"], C.SET_INDEX["N"]: ws["N"]}
    else:
        words = {C.SMOKE_SET_INDEX: list(C.SMOKE_WORDS)}
    return {"index": W.idx[k], "source": W.source.get(k), "margin": mg, "passes": passes, "items": it["items"],
            "item_set": it["item_set"], "prompt_item": it["prompt_item"], "prompt_order": it["prompt_order"],
            "q_ok": it["q_ok"], "w": np.stack([ch[f"w|{j}"] for j in range(nl)]),
            "g": np.stack([ch[f"g|{j}"] for j in range(nl)]), "ok": np.stack([ch[f"ok|{j}"] for j in range(nl)]),
            "gc0": meta.get("gc0_max_abs_diff"), "words": words}


def stage7(W: World) -> dict:
    for j in range(1, 7):
        W.need(j)
    out = {"stage": 7}
    have = [k for k in W.d2 if (C.stage_dir(W.out, "d2", k) / C.DONE_NAME).is_file()]
    missing = [k for k in W.d2 if k not in have]
    models = {k: _load_d2(W, k) for k in have}
    out["missing"] = missing
    if not models:
        out.update(computable=False, reason="no steering outputs", GC0=False, GC1=False, GC2=False, GC3=False)
        return out
    res = score_d2(models, W.seed, W.n_boot)
    # a missing D2 model is a dropped model: it counts against GC0 (3 of 4) and as a failing GC3 pair
    res["dropped"] = missing
    out.update(computable=True, result=res, GC0=res["GC0"], GC1=res["GC1"], GC2=res["GC2"], GC3=res["GC3"])
    return out


def _g2_untestable(st4: dict, st5: dict) -> bool:
    """Ruling G-c (and the note adv2C-4): G2 is untestable when look 1 names an untestable gated set and look 2
    either names one too or was not computed. Stage 4 names its untestable sets also when part B was not
    computable (counted from the entering keys)."""
    u1 = bool(st4.get("G2_untestable_sets"))
    u2 = (not st5.get("computable")) or bool(st5.get("G2_untestable_sets"))
    return bool(u1 and u2)


def gate_pass_from(W: World) -> tuple:
    st = {n: W.need(n) for n in range(1, 8)}
    gp = {"G0T": st[1]["gate"]["G0T"]["pass"], "G0H": st[2]["gate"]["G0H"]["pass"],
          "G1": st[3]["gate"]["G1"]["pass"], "G1R": st[3]["gate"]["G1R"]["pass"]}
    for g in ("G2", "G3", "G3b"):
        gp[g] = int(bool(st[4].get(g)) or bool(st[5].get(g)))
    gp["G2_untestable"] = int(_g2_untestable(st[4], st[5]))
    gp["G3b_untestable"] = int(bool(st[2]["n_testable"] < G3B_MIN_PAIRS))
    gp["G_EQ"] = int(bool(st[6].get("G_EQ")) and GEQ_BOUND is not None)
    gp["G_EQ_dropped"] = int(GEQ_BOUND is None)
    gp["G_L1"] = int(bool(st[5].get("G_L1")))
    for g in ("GC0", "GC1", "GC2", "GC3"):
        gp[g] = int(bool(st[7].get(g)))
    status = {
        "G0T": st[1]["gate"]["G0T"], "G0H": st[2]["gate"]["G0H"], "G1": st[3]["gate"]["G1"],
        "G1R": st[3]["gate"]["G1R"],
        "G2": gate("on N and R at one look: sign flip over text families (F >= 8) p <= 0.005 and bootstrap lower "
                   "bound of own-minus-other > 0",
                   {"look1": st[4].get("G2"), "look2": st[5].get("G2"),
                    "untestable_sets_look1": st[4].get("G2_untestable_sets"),
                    "untestable_sets_look2": st[5].get("G2_untestable_sets")}, gp["G2"],
                   computable=bool(st[4].get("computable")) and not gp["G2_untestable"],
                   reason=st[4].get("reason") or ("fewer than 8 text families with an own cell"
                                                  if gp["G2_untestable"] else None)),
        "G2_untestable": gate("fewer than 8 text families with an own cell on a gated set at look 1, and the same at "
                              "look 2 or look 2 not computed (own axis OWN_AXIS_UNTESTABLE)",
                              {"look1": st[4].get("G2_untestable_sets"), "look2": st[5].get("G2_untestable_sets"),
                               "look2_computable": bool(st[5].get("computable"))}, gp["G2_untestable"]),
        "G3": gate("on N and R at one look: exact within-family p(B) <= 0.025 and pooled lower bound > 0",
                   {"look1": st[4].get("G3"), "look2": st[5].get("G3")}, gp["G3"],
                   computable=bool(st[4].get("computable")), reason=st[4].get("reason")),
        "G3b": gate(f"at least {G3B_MIN_PAIRS} testable pairs; crossover > 0 in each and pooled lower bound > 0 on N "
                    "and R at one look", {"look1": st[4].get("G3b"), "look2": st[5].get("G3b"),
                                 "n_testable": st[2]["n_testable"]}, gp["G3b"],
                    computable=bool(st[4].get("computable")), reason=st[4].get("reason")),
        "G3b_untestable": gate(f"fewer than {G3B_MIN_PAIRS} testable twin pairs", st[2]["n_testable"],
                               gp["G3b_untestable"]),
        "G_EQ": gate("upper bound of own/rho_t below the sealed bound on N and R in ceil(2n/3) of n models",
                     {"bound": GEQ_BOUND, "n_pass": (st[6].get("result") or {}).get("n_pass"),
                      "n": (st[6].get("result") or {}).get("n_models")}, gp["G_EQ"],
                     computable=GEQ_BOUND is not None and bool(st[6].get("computable")),
                     reason="G-EQ dropped before the seal" if GEQ_BOUND is None else st[6].get("reason")),
        "G_EQ_dropped": gate("GEQ_BOUND is None", GEQ_BOUND, gp["G_EQ_dropped"]),
        "G_L1": gate("depth gain lower bound > 0 on N and R in ceil(2n/3) of n models", st[5].get("G_L1_counts"),
                     gp["G_L1"], computable=bool(st[5].get("computable")), reason=st[5].get("reason")),
    }
    r7 = st[7].get("result") or {}
    for g, bar in (("GC0", "zero hook <= 1e-3, finite, split-half >= 0.30; at least 3 of 4 models remain"),
                   ("GC1", "item-bootstrap lower bound of mean Gamma > 0 in at least 3 models"),
                   ("GC2", "g coefficient lower bound > 0 in every GC1-passing model"),
                   ("GC3", "lower bound of mean(Gamma_transport - Gamma_mispaired) > 0 in at least 3 of 4 pairs")):
        status[g] = gate(bar, {"remaining": r7.get("remaining"), "gc1_models": r7.get("gc1_models"),
                               "gc3_pairs_passing": r7.get("gc3_pairs_passing")}, gp[g],
                         computable=bool(st[7].get("computable")), reason=st[7].get("reason"))
    return gp, status, st


def _under(f, top: Path) -> bool:
    if not f:
        return False
    try:
        Path(f).resolve().relative_to(top)
    except ValueError:
        return False
    return True


def _prereg_rescore():
    """styxx.prereg_ci.rescore from this work tree, never from another styxx install on the path."""
    top = C._repo_top(HERE).resolve()
    if not sys.path or sys.path[0] != str(top):
        sys.path.insert(0, str(top))
    mod = sys.modules.get("styxx")
    if mod is not None and not _under(getattr(mod, "__file__", None), top):
        raise TviError("styxx is already imported from outside the work tree; prereg_ci cannot be trusted")
    try:
        import styxx.prereg_ci as pc
    except ImportError as e:
        raise TviError(f"styxx.prereg_ci does not import from the work tree: {e}")
    if not _under(getattr(pc, "__file__", None), top):
        raise TviError("styxx.prereg_ci resolves outside the work tree")
    return pc.rescore


def _fence_mismatch(sc: dict, v: dict):
    """None when the plan's fence agrees with verdict() and covers every gate assignment, else the reasons."""
    bad = []
    if not sc.get("smoke") and sc.get("verdict") != v["combined"]:
        bad.append(f"fence verdict {sc.get('verdict')!r}, verdict() gives {v['combined']!r}")
    if sc.get("total") is not True:
        bad.append(f"fence not total (holes {sc.get('holes')})")
    if sc.get("cover_code") is not None:
        bad.append(f"cover {sc.get('cover_code')}")
    if sc.get("unreachable_rows"):
        bad.append(f"unreachable rows {sc.get('unreachable_rows')}")
    return "; ".join(bad) or None


def _input_mismatch(st: dict, cur: dict, d2_keys) -> str | None:
    """None when the inputs on disk now are the inputs the stages read, else the reasons. st: {n: stage n
    output} for n = 1..7; cur: World.input_digest() now. Rules: every stage names its inputs; no input a stage
    named has changed or gone; nothing was added after stage 7; the layers on disk are exactly stage 2's
    loaded list; the d2 outputs on disk are exactly the D2 models stage 7 did not list as missing."""
    bad = []
    for n in range(1, 8):
        snap = st[n].get("input_sha256")
        if not isinstance(snap, dict):
            bad.append(f"stage {n} names no input_sha256")
            continue
        if snap.get("records") != cur.get("records"):
            bad.append(f"records DONE differs from the one stage {n} read")
        for stage in ("text", "layers", "d2"):
            for k, h in (snap.get(stage) or {}).items():
                if cur[stage].get(k) != h:
                    bad.append(f"{stage}/{k} DONE differs from the one stage {n} read")
        if n == 7:
            for stage in ("text", "layers", "d2"):
                extra = sorted(set(cur[stage]) - set(snap.get(stage) or {}))
                if extra:
                    bad.append(f"{stage} outputs added after stage 7: {extra}")
    if sorted(cur["layers"]) != sorted(st[2].get("loaded") or []):
        bad.append(f"layers on disk {sorted(cur['layers'])} are not stage 2's loaded list "
                   f"{sorted(st[2].get('loaded') or [])}")
    want_d2 = sorted(k for k in d2_keys if k not in (st[7].get("missing") or []))
    have_d2 = sorted(k for k in cur["d2"] if k in d2_keys)
    if have_d2 != want_d2:
        bad.append(f"d2 outputs on disk {have_d2} are not the ones stage 7 read {want_d2}")
    return "; ".join(dict.fromkeys(bad)) or None


def stage8(W: World, receipt_path, plan_path, gpre_path, t_start: float) -> int:
    gp, status, st = gate_pass_from(W)
    moved = _input_mismatch(st, W.input_digest(), list(W.d2))
    if moved:
        print(f"FAIL: the inputs on disk are not the inputs the stages read: {moved}; no receipt written",
              file=sys.stderr)
        return 2
    v = verdict(gp)
    inputs = {"text": {}, "layers": {}, "d2": {}, "records": {}, "prompt_hashes": {}}
    for stage in ("text", "layers", "d2"):
        root = C.stage_dir(W.out, stage)
        for k in W.keys:
            dn = root / k / C.DONE_NAME
            if dn.is_file():
                inputs[stage][k] = C.sha256_file(dn)
                if stage == "text":
                    inputs["prompt_hashes"][k] = json.loads((root / k / "prompt_hashes.json").read_text(encoding="utf-8"))
    inputs["records"]["all"] = C.sha256_file(C.stage_dir(W.out, "records") / C.DONE_NAME)
    inputs["stage_files"] = {str(n): C.sha256_file(W.stage_path(n)) for n in range(1, 8)}
    for n in range(2, 8):
        want = {str(j): inputs["stage_files"][str(j)] for j in range(1, n)}
        if st[n].get("prior_stage_sha256") != want:
            raise TviError(f"stage {n} does not name the stage files 1..{n - 1} on disk: the staged order is broken")
    if W.mode == "sealed":
        gp_file = HERE / GPRE_NAME             # the locked G-PRE summary (ruling G-d); --gpre is smoke only
    else:
        gp_file = Path(gpre_path) if gpre_path else C.stage_dir(W.out, "gpre") / "gpre.json"
    inputs["gpre_sha256"] = C.sha256_file(gp_file) if gp_file.is_file() else None
    result = {"gate_pass": gp, "gate_status": status, "verdicts": v,
              "stage1": st[1], "stage2": st[2], "partA": st[3], "partB": st[4], "partC": st[5], "partE": st[6],
              "partD": st[7]}
    receipt = {"prereg": W.prereg["path"] if W.prereg else None,
               "prereg_sha256": W.prereg["sha256"] if W.prereg else None,
               "seed": W.seed if W.mode == "sealed" else None,
               "smoke_seed_label": None if W.mode == "sealed" else C.SMOKE_SEED_LABEL,
               "smoke": W.mode != "sealed", "locked_sha256": C.locked_sha256(), "inputs": inputs,
               "versions": C.env_facts(None), "seconds": round(time.time() - t_start, 1), "result": _clean(result)}
    if plan_path is not None:
        rescore = _prereg_rescore()
        plan = Path(plan_path).read_bytes()
        sc = rescore(plan, receipt)
        if sc["code"] is not None:
            print(f"FAIL: the plan's table does not score this run: {sc['code']} {sc['detail']}", file=sys.stderr)
            return 2
        bad = _fence_mismatch(sc, v)
        if bad:
            print(f"FAIL: the plan's fence disagrees with the scorer: {bad}; no receipt written", file=sys.stderr)
            return 2
        receipt.update(verdict=sc["verdict"], gates=sc["gates"], gates_sha256=sc["gates_sha256"])
    else:
        receipt.update(verdict=None, gates={}, gates_sha256=None,
                       rescore={"code": "not_run", "detail": "smoke run without a plan"})
    rp = Path(receipt_path) if receipt_path else W.score_dir / "receipt_tvi.json"
    if rp.exists():
        raise Refused(f"refusing to overwrite {rp.name}")
    C.write_json_atomic(rp, receipt)
    print(f"[score] verdicts {v['combined']}  gates {gp}", flush=True)
    print(f"[score] receipt -> {rp.name} (verdict {receipt['verdict']})", flush=True)
    return 0


BOUND_LINE_RE = re.compile(rb"^GEQ_BOUND = (None|[0-9]+\.[0-9]+)$", re.M)


def bound_free_sha256(path=None) -> str:
    """Ruling D7: sha256 of the bytes of tvi_score.py (default: this file) with its one GEQ_BOUND assignment
    line replaced by "GEQ_BOUND = None". Refuses a file with a carriage return (LF line ends only) and a file
    where the line ^GEQ_BOUND = (None|[0-9]+.[0-9]+)$ is absent or occurs more than once."""
    p = HERE / "tvi_score.py" if path is None else Path(path)
    raw = p.read_bytes()
    if b"\r" in raw:
        raise TviError(f"{p.name}: carriage return found; the bound-free hash needs LF line ends")
    hits = BOUND_LINE_RE.findall(raw)
    if len(hits) != 1:
        raise TviError(f"{p.name}: the GEQ_BOUND assignment line occurs {len(hits)} times, not once")
    return hashlib.sha256(BOUND_LINE_RE.sub(b"GEQ_BOUND = None", raw, count=1)).hexdigest()


def locked_now(folder=None) -> dict:
    """{file: sha256 or None if absent} for C.LOCKED_FILES in folder (default: this folder, the same values as
    C.locked_sha256())."""
    d = HERE if folder is None else Path(folder)
    return {f: (C.sha256_file(d / f) if (d / f).is_file() else None) for f in C.LOCKED_FILES}


def check_gpre_bound(path=None, summary: dict | None = None, bound="unset", strict: bool = True,
                     text_keys=None, folder=None) -> dict:
    """Ruling G-d: in sealed mode the scorer refuses when GEQ_BOUND differs from the G-EQ bound in the locked
    G-PRE summary (made_up_tvi full mode writes it; the plan locks it). Returns the summary. summary and
    bound stand in for the file and GEQ_BOUND in the selftest.
    strict (sealed mode; rulings D7, D8, D9 of round 4) also refuses unless (a) every name of the summary's
    locked_sha256 other than tvi_score.py has the same sha256 now, (b) its set of names equals C.LOCKED_FILES,
    (c) the bound-free sha256 of the present tvi_score.py equals tvi_score_bound_free_sha256, (d)
    text_keys_source is "sealed_table" and text_keys equal (as an ordered list) the sealed text keys the
    scorer uses (text_keys; default: read from the sealed table in folder), (e) any_blocking is present and
    false and no row of per_set_bars or point_bar_rows is marked blocking, (f) mode is "full" with at least
    GPRE_MIN_DRAWS draws and GPRE_MIN_POWER_DRAWS power draws (ruling D16). folder (default: this folder)
    holds the locked files, tvi_score.py and the sealed table."""
    p = HERE / GPRE_NAME if path is None else Path(path)
    if summary is None:
        if not p.is_file():
            raise TviError(f"{p.name} not found: the sealed scorer needs the locked G-PRE summary")
        g = json.loads(p.read_text(encoding="ascii"))
    else:
        g = summary
    GEQ_BOUND_ = GEQ_BOUND if bound == "unset" else bound
    if "geq_bound" not in g:
        raise TviError(f"{p.name} names no geq_bound")
    gb = g["geq_bound"]
    same = (gb is None and GEQ_BOUND_ is None) or (gb is not None and GEQ_BOUND_ is not None
                                                  and float(gb) == float(GEQ_BOUND_))
    if not same:
        raise TviError(f"GEQ_BOUND {GEQ_BOUND_!r} in tvi_score.py differs from the bound {gb!r} in {p.name}")
    if not strict:
        return g
    d = HERE if folder is None else Path(folder)
    rec = g.get("locked_sha256")
    if not isinstance(rec, dict):
        raise TviError(f"{p.name} carries no locked_sha256")
    if set(rec) != set(C.LOCKED_FILES):
        raise TviError(f"{p.name}: locked_sha256 names {sorted(set(rec) ^ set(C.LOCKED_FILES))} not shared with "
                       f"the present LOCKED_FILES")
    now = locked_now(d)
    moved = sorted(f for f in rec if f != "tvi_score.py" and rec[f] != now[f])
    if moved:
        raise TviError(f"{p.name}: locked files changed since the G-PRE run: {moved}")
    bf = g.get("tvi_score_bound_free_sha256")
    if not bf:
        raise TviError(f"{p.name} carries no tvi_score_bound_free_sha256")
    if bound_free_sha256(d / "tvi_score.py") != bf:
        raise TviError(f"tvi_score.py differs from the one G-PRE ran on in more than its GEQ_BOUND line")
    if g.get("text_keys_source") != "sealed_table":
        raise TviError(f"{p.name}: text keys came from {g.get('text_keys_source')!r}, not the sealed table")
    if text_keys is None:
        text_keys = C.sealed_text_keys(C.load_sealed_table(d / C.SEALED_TABLE_NAME))
    if list(g.get("text_keys") or []) != list(text_keys):
        raise TviError(f"{p.name}: its text keys differ from the sealed text keys the scorer uses")
    if g.get("any_blocking") is not False:
        raise TviError(f"{p.name}: any_blocking is {g.get('any_blocking')!r}; a blocking G-PRE bar stops the seal")
    if any(r.get("blocking") for r in list(g.get("per_set_bars") or []) + list(g.get("point_bar_rows") or [])):
        raise TviError(f"{p.name}: a bar row is marked blocking although any_blocking is false; a blocking G-PRE "
                       f"bar stops the seal")
    nd, npw = g.get("draws"), g.get("power_draws")
    counts_ok = all(isinstance(v, int) and not isinstance(v, bool) for v in (nd, npw))
    if g.get("mode") != "full" or not counts_ok or nd < GPRE_MIN_DRAWS or npw < GPRE_MIN_POWER_DRAWS:
        raise TviError(f"{p.name}: mode {g.get('mode')!r}, draws {nd!r}, power draws {npw!r}; the sealed scorer "
                       f"needs a full-mode G-PRE with at least {GPRE_MIN_DRAWS} and {GPRE_MIN_POWER_DRAWS}")
    return g


def run(out, mode: str, stages, procs: int = 4, receipt=None, prereg=None, plan=None, gpre=None,
        n_boot: int = N_BOOT) -> int:
    """Run the given stages (ints 1..8) in order. mode 'sealed' (prereg: the assert_sealed dict) or 'smoke'."""
    t0 = time.time()
    if mode == "sealed" and gpre is not None:
        raise TviError("--gpre is smoke-only: sealed mode reads the locked G-PRE summary tvi_gpre.json next to "
                       "tvi_score.py and nothing else (ruling D13)")
    seed = prereg["seed"] if mode == "sealed" else C.SMOKE_SEED
    W = World(out, mode, seed, prereg, n_boot, procs)
    if mode == "sealed":
        check_gpre_bound(text_keys=W.text_keys)
    W.score_dir.mkdir(parents=True, exist_ok=True)
    fns = {1: stage1, 2: stage2, 3: stage3, 4: stage4, 5: stage5, 6: stage6, 7: stage7}
    for n in stages:
        if n == 8:
            rc = stage8(W, receipt, plan, gpre, t0)
            if rc:
                return rc
            continue
        if W.stage_path(n).exists():
            raise Refused(f"refusing to overwrite {W.stage_path(n).name}")
        ts = time.time()
        res = fns[n](W)
        res["seconds_stage"] = round(time.time() - ts, 1)
        W.write_stage(n, res)
    return 0


# ------------------------------------------------------------------------------------------ selftest

def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise TviError(f"selftest: {msg}")
    print(f"  ok  {msg}", flush=True)


def selftest() -> int:
    print("tvi_score selftest (CPU, made-up data only)", flush=True)
    t0 = time.time()
    g = np.random.default_rng([C.SMOKE_SEED, 300])
    # the cell statistic: pools by column family, full span, fast path against the slow reference
    keys20, rows19 = list(C.KEYS), list(C.TEXT_KEYS)
    K = 300
    Hh = g.standard_normal((20, K))
    T = g.standard_normal((19, K)) + 0.3 * Hh[:19]
    X0 = g.standard_normal((19, K, 5))
    X0[:, :, 3] = (X0[:, :, 3] > 1.5).astype(float)
    fam20 = dict(C.FAMILY_OF)
    idx20 = {m.key: m.index for m in C.MODELS}
    sp = family_spec(Hh, rows19, keys20, fam20, idx20, True)
    P = observed_P(T, X0, sp)
    ix = g.integers(0, K, 250)
    Pf = S.pool_partial(T, X0, sp, ix)
    ref = S.pool_partial_ref(T, X0, sp, ix)
    _check(np.abs(Pf - ref).max() < 1e-10, f"cell statistic equals tvi_stats.pool_partial_ref on a resample, all 380 "
           f"cells ({np.abs(Pf - ref).max():.1e})")
    pq = sp["pools_by_column"]
    _check(all(pq[k] == sorted([j for j in keys20 if fam20[j] != fam20[k]], key=lambda j: idx20[j]) for k in keys20)
           and len(sp["pool_block"]) == len(set(fam20.values())) and min(len(v) for v in pq.values()) >= CONS_SIZE,
           f"pool(k) = every stage-2 model outside fam(k), sorted by index, the row model kept; "
           f"{len(sp['pool_block'])} control bases; pool sizes {min(len(v) for v in pq.values())}.."
           f"{max(len(v) for v in pq.values())}")
    m0 = rows19.index("gpt2")
    _check("gpt2" in pq["Qwen2.5-0.5B"] and abs(P[m0, keys20.index("Qwen2.5-0.5B")] - S.partial_spearman(
        T[m0], Hh[keys20.index("Qwen2.5-0.5B")], np.column_stack([X0[m0], Hh[[keys20.index(j) for j in
                                                                              pq["Qwen2.5-0.5B"]]].T]))) < 1e-10,
           "an off-family cell keeps the row model's own hidden vector among its controls (raw pool vectors span "
           "the same space as all components)")
    try:
        pool_keys("Qwen2.5-0.5B", keys20[:12], fam20, idx20, True)
        short_ok = False
    except TviError:
        short_ok = True
    _check(short_ok and len(pool_keys("Qwen2.5-0.5B", keys20[:9], fam20, idx20, False)) >= SMOKE_POOL_MIN,
           f"sealed mode refuses a pool under {CONS_SIZE}; smoke mode takes {SMOKE_POOL_MIN} or more")
    try:
        _score_q2_set({"sets": {"S": {}}, "text_keys": rows19, "hidden_keys": keys20, "seed": 1, "strict": True},
                      "S", 1, {}, True)
        rho_ok = False
    except TviError as e:
        rho_ok = "needs rho_t" in str(e)
    _check(rho_ok, "part B in strict mode refuses a set without rho_t (the zA term is never dropped silently)")
    # omo batch and enumeration
    rows, cols = list(C.TEXT_KEYS), list(C.KEYS)
    rfam = [C.FAMILY_OF[m] for m in rows]
    cfam = [C.FAMILY_OF[k] for k in cols]
    diag = np.array([cols.index(m) for m in rows])
    Pm = S._made_up_P(np.random.default_rng([C.SMOKE_SEED, 301]), rows, cols, 0.15, 0.0, 0.02)
    _check(abs(omo_batch(Pm[None], diag, rfam, cfam)[0][0] - S.own_minus_other(Pm, diag, rfam, cfam)[0]) < 1e-12,
           "vectorised own-minus-other equals tvi_stats.own_minus_other")
    cov = row_covariates({}, rows) + row_covariates({}, cols)
    a_rel = rel_covariate(np.random.default_rng([C.SMOKE_SEED, 305]).uniform(0.3, 0.9, len(rows)))
    cov = (cov[0], cov[2], cov[1], cov[3], a_rel)
    t1 = time.time()
    pb = part_b_tests(Pm, diag, rfam, cfam, cov)
    tp_ = time.time() - t1
    Wm = S.offfamily_mask(rfam, cfam)
    Eb = S.resid_R_batch(np.stack([Pm, Pm + 0.01]), Wm, *cov)["E"]
    _check(np.abs(pb["E"] - S.resid_R(Pm, Wm, *cov)["E"]).max() == 0.0 and np.abs(Eb[0] - pb["E"]).max() < 1e-10
           and not any(z.startswith("A") for z in pb["fit"]["zero_variance"]),
           "part B reads E from the residual model R3 with the reliability term (single and batch agree)")
    _check(pb["signflip"]["F"] == len(set(rfam)) and pb["enum_B"]["n_perm"] == 34560,
           f"part B tests: sign flip over {pb['signflip']['F']} families (p {pb['signflip']['p']:.4f}), exact G3 "
           f"over {pb['enum_B']['n_perm']} relabels (p {pb['enum_B']['p_exact']:.4f}) in {tp_:.2f} s")
    # covariates come from the model table, with overrides for keys outside it
    ci, cs = row_covariates({"instruct": {"made-up": 1}, "n_params": {"made-up": None}}, ["made-up", rows[0]])
    _check(ci[0] == 1 and cs[0] == 0.0 and ci[1] == C.BY_KEY[rows[0]].instruct, "covariate overrides")
    # verdict table
    base = {k: 0 for k in GATE_IDS}
    base.update(G0T=1, G0H=1)
    _check(verdict(dict(base, G0T=0))["combined"] == "INVALID", "INVALID when G0T fails")
    v = verdict(dict(base, G1=1, G1R=1, G2=1, G3=1, G3b=1, GC0=1, GC1=1, GC2=1, GC3=1, G_L1=1))
    _check(v["combined"] == "JOINS_WORD_LEVEL__OWN_SEEN__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS",
           f"full pass reads {v['combined']}")
    _check(verdict(dict(base, G2=1, G3=1, G3b_untestable=1))["own"] == "OWN_SEEN_BEYOND_SIZE_SIBLINGS", "untestable")
    _check(verdict(dict(base, G2=1, G_EQ=1))["own"] == "SHARED_AND_FAMILY_ONLY", "G2 without G3 with G_EQ")
    _check(verdict(dict(base, G2=1, G3b=1, G_EQ=1))["own"] == "OWN_OR_FAMILY_ONLY",
           "G2=1, G3=0, G3b=1 with G_EQ reads OWN_OR_FAMILY_ONLY (ruling A7)")
    _check(verdict(dict(base, G2=1, G3b=1))["own"] == "OWN_OR_FAMILY_ONLY",
           "G2=1, G3=0, G3b=1 without G_EQ reads OWN_OR_FAMILY_ONLY")
    _check(verdict(dict(base, G2=1))["own"] == "OWN_OR_FAMILY_ONLY", "G2=1, G3=0, G3b=0 without G_EQ")
    _check(verdict(dict(base, G2=1, G_EQ=1, G_EQ_dropped=1))["own"] == "OWN_OR_FAMILY_ONLY", "G_EQ dropped")
    _check(verdict(dict(base, G3=1))["own"] == "INCONSISTENT", "G3 without G2")
    _check(verdict(dict(base, G_EQ=1))["own"] == "SHARED_MAP_ONLY", "G_EQ alone")
    _check(verdict(dict(base, G2=1, G3=1))["own"] == "INCONCLUSIVE", "G2, G3, G3b failing and testable")
    _check(verdict(dict(base, G1R=1, GC0=1, GC1=1))["causal"] == "CORRELATIONAL_ONLY"
           and verdict(base)["causal"] == "VOID", "causal axis")
    for extra in ({}, {"G2": 1, "G3": 1, "G3b": 1}, {"G3": 1}, {"G_EQ": 1}, {"G2": 1, "G_EQ": 1}):
        if verdict(dict(base, G2_untestable=1, **extra))["own"] != "OWN_AXIS_UNTESTABLE":
            raise TviError(f"selftest: G2_untestable with {extra} does not read OWN_AXIS_UNTESTABLE")
    _check(verdict(dict(base, G0T=0, G2_untestable=1))["own"] == "INVALID",
           "G2_untestable reads OWN_AXIS_UNTESTABLE whatever G2, G3, G3b and G_EQ say; INVALID still wins")
    _check(_g2_untestable({"computable": True, "G2_untestable_sets": ["N"]}, {"computable": False})
           and not _g2_untestable({"computable": True, "G2_untestable_sets": ["N"]},
                                  {"computable": True, "G2_untestable_sets": []})
           and _g2_untestable({"computable": False, "G2_untestable_sets": ["N", "R"]}, {"computable": False}),
           "G2_untestable: look 1 untestable and look 2 untestable or not computed (adv2C-4)")
    # ruling G-d: the sealed scorer refuses when GEQ_BOUND differs from the locked G-PRE summary's bound
    gd = []
    for summ, bnd in (({"geq_bound": 0.02}, 0.02), ({"geq_bound": None}, None), ({"geq_bound": 0.02}, 0.03),
                      ({"geq_bound": None}, 0.02), ({"geq_bound": 0.02}, None), ({}, None)):
        try:
            check_gpre_bound(summary=summ, bound=bnd, strict=False)
            gd.append(True)
        except TviError:
            gd.append(False)
    try:
        check_gpre_bound(path=HERE / "no_such_gpre_summary.json", strict=False)
        gd.append(True)
    except TviError:
        gd.append(False)
    _check(gd == [True, True, False, False, False, False, False],
           f"GEQ_BOUND check against the G-PRE summary: equal bounds pass, a differing bound, a missing bound and "
           f"a missing file refuse ({gd})")
    _selftest_gpre_strict()
    # the plan's gates fence from verdict(), rescored through the work tree's prereg_ci
    t1 = time.time()
    fence = plan_gates_fence()
    rows = fence["outcomes"]
    gfull = np.random.default_rng([C.SMOKE_SEED, 303])
    nG = len(GATE_IDS)
    full = {bits: {gk: (bits >> i) & 1 for i, gk in enumerate(GATE_IDS)} for bits in range(1 << nG)}
    vv = np.array([verdict(full[bits])["combined"] for bits in range(1 << nG)], dtype=object)
    Aall = ((np.arange(1 << nG)[:, None] >> np.arange(nG)[None, :]) & 1).astype(bool)
    landed = np.zeros(1 << nG, dtype=np.int64)
    for r in rows:
        mk = np.ones(1 << nG, dtype=bool)
        for gk, val in r["when"].items():
            mk &= Aall[:, GATE_IDS.index(gk)] == val
        landed += mk
        if np.any(vv[mk] != r["verdict"]):
            raise TviError(f"selftest: fence row {r} disagrees with verdict() on an assignment")
    if not np.all(landed == 1):
        raise TviError(f"selftest: {int((landed != 1).sum())} assignments land in no row or in two")
    n_unt = int(sum(1 for bits in full if full[bits]["G2_untestable"] and full[bits]["G0T"] and full[bits]["G0H"]))
    _check(all("OWN_AXIS_UNTESTABLE" in vv[bits] for bits in full if full[bits]["G2_untestable"]
               and full[bits]["G0T"] and full[bits]["G0H"]),
           f"fence from verdict(): {len(rows)} disjoint rows give verdict() on all {len(full)} assignments, "
           f"{n_unt} valid G2-untestable ones read OWN_AXIS_UNTESTABLE ({time.time() - t1:.1f} s)")
    rescore = _prereg_rescore()
    import styxx.prereg_ci as _pc
    _check(_under(_pc.__file__, C._repo_top(HERE).resolve()), "prereg_ci imported from the work tree")
    plan_text = "# made-up plan\n\n```gates\n" + json.dumps(fence, indent=1) + "\n```\n"
    sample = [0, (1 << len(GATE_IDS)) - 1] + [int(x) for x in gfull.integers(0, 1 << len(GATE_IDS), 40)]
    for bits in sample:
        gp = full[bits]
        sc = rescore(plan_text, {"smoke": False, "result": {"gate_pass": gp}})
        if sc["code"] is not None or sc["verdict"] != verdict(gp)["combined"] or _fence_mismatch(sc, verdict(gp)):
            raise TviError(f"selftest: rescore of {gp}: {sc['code']} {sc['detail']} {sc['verdict']} "
                           f"{_fence_mismatch(sc, verdict(gp))}")
    _check(True, f"rescore over the fence equals verdict() and the cover is total on {len(sample)} assignments")
    bad_rows = [dict(r) for r in rows]
    bad_rows[-1] = dict(bad_rows[-1], verdict="NOT_THE_TABLE")
    bad_text = "```gates\n" + json.dumps(dict(fence, outcomes=bad_rows)) + "\n```\n"
    hole_text = "```gates\n" + json.dumps(dict(fence, outcomes=rows[:-1])) + "\n```\n"
    gpb = {gk: int(val) for gk, val in rows[-1]["when"].items()}
    gpb.update({gk: 0 for gk in GATE_IDS if gk not in gpb})
    sb = rescore(bad_text, {"smoke": False, "result": {"gate_pass": gpb}})
    sh = rescore(hole_text, {"smoke": False, "result": {"gate_pass": full[0]}})
    _check(_fence_mismatch(sb, verdict(gpb)) is not None and (sh["code"] is not None or _fence_mismatch(sh, verdict(full[0])) is not None),
           "stage 8 check refuses a fence whose verdict differs and a fence with a hole")
    # stage 8 refuses when an input DONE file differs from the one a stage read (made-up digests)
    dg = {"records": "r0", "text": {"a": "t0"}, "layers": {"a": "l0", "b": "l1"}, "d2": {"a": "d0"}}
    sts = {n: {"input_sha256": json.loads(json.dumps(dg))} for n in range(1, 8)}
    sts[1]["input_sha256"]["layers"] = {}
    sts[1]["input_sha256"]["d2"] = {}
    sts[2]["loaded"] = ["a", "b"]
    sts[7]["missing"] = []
    ok0 = _input_mismatch(sts, json.loads(json.dumps(dg)), ["a"]) is None
    cur1 = json.loads(json.dumps(dg))
    cur1["layers"]["b"] = "l1-replaced"
    cur2 = json.loads(json.dumps(dg))
    cur2["records"] = "r1"
    cur3 = json.loads(json.dumps(dg))
    cur3["layers"]["c"] = "l2"
    sts4 = {n: dict(v) for n, v in sts.items()}
    sts4[5] = {k: v for k, v in sts[5].items() if k != "input_sha256"}
    _check(ok0 and all(_input_mismatch(sts, c, ["a"]) for c in (cur1, cur2, cur3))
           and _input_mismatch(sts4, dg, ["a"]) is not None,
           "stage 8 refuses replaced layers, replaced records, a layer added late and a stage without input hashes")
    # G(m) is exactly 0 when l* is the 0.66 layer in every cell (matched-depth pools in both terms)
    from types import SimpleNamespace
    gh = np.random.default_rng([C.SMOKE_SEED, 304])
    cells = _cells_of("S")
    Kc = cells.shape[0]
    hv = {}

    def _hvec(k, s, l, g="all"):
        if (k, l) not in hv:
            hv[(k, l)] = gh.standard_normal(Kc)
        return hv[(k, l)]
    keys = list(C.KEYS)
    Wf = SimpleNamespace(gated=["S"], seed=C.SMOKE_SEED, fam=dict(C.FAMILY_OF), strict=False, n_boot=40,
                         idx={m.key: m.index for m in C.MODELS}, L={m.key: m.n_layers for m in C.MODELS},
                         read={m.key: m.read_layer for m in C.MODELS}, hvec=_hvec)
    tks = [k for k in C.TEXT_KEYS if k in keys][:3]

    def _inp():
        base = gh.standard_normal(Kc)
        return {"sets": {"S": {"text_keys": tks, "hidden_keys": keys, "pairs": cells,
                               "t": np.stack([base + 0.5 * gh.standard_normal(Kc) for _ in tks]),
                               "x0": gh.standard_normal((len(tks), Kc, 5))}}}
    i2 = _inp()
    i0 = {"sets": {"S": {kk: (vv.copy() if isinstance(vv, np.ndarray) else vv) for kk, vv in i2["sets"]["S"].items()}}}
    _matched_cells(Wf, i2, lambda m, k: Wf.read[k])
    _matched_cells(Wf, i0, lambda m, k: Wf.read[k])
    d2s = i2["sets"]["S"]
    gz = _depth_gains(Wf, i2, i0, {"S": observed_P(d2s["t"], d2s["x0"], d2s["spec"])})
    _check(len(gz) == len(tks) and all(v["S"]["G"] == 0.0 and v["S"]["lb"] == 0.0 for v in gz.values()),
           f"G(m) is exactly 0 for all {len(gz)} rows when l* is the 0.66 layer")
    i3 = {"sets": {"S": {kk: (vv.copy() if isinstance(vv, np.ndarray) else vv) for kk, vv in i0["sets"]["S"].items()}}}
    _matched_cells(Wf, i3, lambda m, k: max(1, Wf.read[k] - 2))
    d3s = i3["sets"]["S"]
    g3 = _depth_gains(Wf, i3, i0, {"S": observed_P(d3s["t"], d3s["x0"], d3s["spec"])})
    _check(any(v["S"]["G"] != 0.0 for v in g3.values()), "G(m) moves when l* differs from the 0.66 layer")
    # part D on made-up outputs, planted and null
    import tvi_steer as TS
    gd = np.random.default_rng([C.SMOKE_SEED, 302])
    words = {0: ["w" + "abcdefghij"[i % 10] * (1 + i % 5) + str(i) for i in range(192)]}
    passes = TS.pass_table(C.d2_layers(24))
    for eff, want in ((1.0, True), (0.0, False)):
        models = {}
        for mi in range(4):
            I = 96
            items = np.array([[96 + 12 * (i % 8), 97 + 12 * (i % 8), 98 + 12 * (i % 8)] for i in range(I)])
            g3 = np.stack([gd.uniform(0.05, 0.3, I), gd.uniform(-0.02, 0.02, I), -gd.uniform(0.05, 0.3, I)], 1)
            g4 = np.broadcast_to(g3[None], (4, I, 3)).astype(np.float32)
            wrow = np.broadcast_to(np.array([99, 100, 101])[None, None], (4, I, 3)) + 12 * (np.arange(I) % 8)[None, :, None]
            mg = np.zeros((2 * I, 90))
            for p in passes:
                if p["kind"] in ("own", "transport") and p["w"] is not None:
                    wi = TS.W_NAMES.index(p["w"]) if p["kind"] == "own" else (0 if p["w"] == "pos" else 2)
                    mg[:, p["col"]] = np.repeat(eff * p["s"] * p["a"] * 4 * g3[:, wi], 2)
            mg += 0.01 * gd.standard_normal(mg.shape)
            rel = np.repeat(gd.standard_normal((I, 1)) * 0.05, 2, 0)
            mg += rel * np.array([p["s"] or 0 for p in passes])[None]
            mg[:, 1] = mg[:, 0]
            models[f"m{mi}"] = {"index": mi, "source": f"m{(mi + 1) % 4}", "margin": mg, "passes": passes,
                                "items": items, "item_set": np.zeros(I, int), "prompt_item": np.repeat(np.arange(I), 2),
                                "prompt_order": np.tile([0, 1], I), "q_ok": np.ones(2 * I, bool), "w": wrow,
                                "g": g4, "ok": np.ones((4, I), bool), "gc0": 0.0, "words": words}
        r = score_d2(models, C.SMOKE_SEED, 300)
        _check(r["GC1"] == want, f"part D effect {eff}: GC0 {r['GC0']} GC1 {r['GC1']} GC2 {r['GC2']} GC3 {r['GC3']}")
    print(f"selftest PASS ({time.time() - t0:.1f} s)", flush=True)
    return 0


def _selftest_gpre_strict() -> None:
    """Rulings D7, D8, D9 and D13 of round 4 in a temporary folder (a copy of tvi_score.py and a made-up
    sealed table; the other locked files are absent there, so their recorded and present sha256 are None)."""
    import contextlib
    import io
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        own = (HERE / "tvi_score.py").read_bytes()
        # the copy starts from the bound-free form, so the selftest also passes once GEQ_BOUND is set (D14)
        if len(BOUND_LINE_RE.findall(own)) != 1:
            raise TviError("selftest: tvi_score.py does not carry its GEQ_BOUND line exactly once")
        own = BOUND_LINE_RE.sub(b"GEQ_BOUND = None", own, count=1)
        (d / "tvi_score.py").write_bytes(own)
        C.write_json_atomic(d / C.SEALED_TABLE_NAME, C.made_up_sealed_table())
        tk = list(C.sealed_text_keys(C.load_sealed_table(d / C.SEALED_TABLE_NAME)))
        base = {"geq_bound": 0.02, "locked_sha256": locked_now(d),
                "tvi_score_bound_free_sha256": bound_free_sha256(d / "tvi_score.py"),
                "text_keys": list(tk), "text_keys_source": "sealed_table", "any_blocking": False,
                "mode": "full", "draws": GPRE_MIN_DRAWS, "power_draws": GPRE_MIN_POWER_DRAWS}
        # D7: the bound line alone may change after G-PRE
        line_none, line_set = b"\nGEQ_BOUND = None\n", b"\nGEQ_BOUND = 0.02\n"
        if own.count(line_none) != 1:
            raise TviError("selftest: the bound-free copy of tvi_score.py does not carry its GEQ_BOUND line once")
        (d / "tvi_score.py").write_bytes(own.replace(line_none, line_set))
        check_gpre_bound(summary=dict(base), bound=0.02, folder=d)
        _check(bound_free_sha256(d / "tvi_score.py") == base["tvi_score_bound_free_sha256"],
               "D7: a G-PRE summary is accepted after only the GEQ_BOUND line was set (bound-free sha256 equal)")

        def refused(fn) -> bool:
            try:
                fn()
            except TviError:
                return True
            return False

        def strict_with(**kw):
            s = dict(base)
            s.update(kw)
            s = {k: v for k, v in s.items() if v is not KeyError}
            return lambda: check_gpre_bound(summary=s, bound=0.02, folder=d)
        res = {}
        # (c) tvi_score.py changed outside the bound line
        (d / "tvi_score.py").write_bytes(own.replace(line_none, line_set) + b"# one more line\n")
        res["score_changed"] = refused(strict_with())
        (d / "tvi_score.py").write_bytes(own.replace(line_none, line_set))
        # the bound-free hash refuses a carriage return, an absent line and a repeated line
        bad = d / "bad_score.py"
        bad.write_bytes(own.replace(b"\n", b"\r\n"))
        res["cr"] = refused(lambda: bound_free_sha256(bad))
        bad.write_bytes(own.replace(line_none, b"\nGEQ_BOUND = 0.02  # set\n"))
        res["line_absent"] = refused(lambda: bound_free_sha256(bad))
        bad.write_bytes(own.replace(line_none, line_set + b"GEQ_BOUND = 0.03\n"))
        res["line_twice"] = refused(lambda: bound_free_sha256(bad))
        res["bf_missing"] = refused(strict_with(tvi_score_bound_free_sha256=KeyError))
        # (b) the set of names differs from the present LOCKED_FILES
        rec_extra = dict(base["locked_sha256"], **{"extra_file.py": None})
        rec_less = {k: v for k, v in base["locked_sha256"].items() if k != "tvi_stats.py"}
        res["names_extra"] = refused(strict_with(locked_sha256=rec_extra))
        res["names_less"] = refused(strict_with(locked_sha256=rec_less))
        res["locked_missing"] = refused(strict_with(locked_sha256=KeyError))
        # D8: text keys from the sealed table, in the scorer's order
        res["keys_static"] = refused(strict_with(text_keys_source="static"))
        res["keys_order"] = refused(strict_with(text_keys=[tk[1], tk[0]] + tk[2:]))
        res["keys_fewer"] = refused(strict_with(text_keys=tk[:-1]))
        res["keys_scorer"] = refused(lambda: check_gpre_bound(summary=dict(base), bound=0.02, folder=d,
                                                              text_keys=tk[:-1]))
        # D9: a blocking bar, or no any_blocking field, stops the seal
        res["blocking"] = refused(strict_with(any_blocking=True))
        res["blocking_missing"] = refused(strict_with(any_blocking=KeyError))
        res["blocking_row"] = refused(strict_with(per_set_bars=[{"blocking": False}, {"blocking": True}]))
        res["blocking_point_row"] = refused(strict_with(point_bar_rows=[{"blocking": True}]))
        # D16: full mode with enough draws
        res["mode_quick"] = refused(strict_with(mode="quick"))
        res["mode_missing"] = refused(strict_with(mode=KeyError))
        res["draws_few"] = refused(strict_with(draws=GPRE_MIN_DRAWS - 1))
        res["draws_missing"] = refused(strict_with(draws=KeyError))
        res["draws_not_int"] = refused(strict_with(draws=True))
        res["power_draws_few"] = refused(strict_with(power_draws=GPRE_MIN_POWER_DRAWS - 1))
        # the bound comparison stays
        res["bound_differs"] = refused(lambda: check_gpre_bound(summary=dict(base), bound=0.03, folder=d))
        # back to the accepted case after the edits
        check_gpre_bound(summary=dict(base), bound=0.02, folder=d)
        # (a) another locked file changed since the G-PRE run (it appears in the folder)
        (d / "tvi_stats.py").write_bytes(b"# made-up\n")
        res["locked_changed"] = refused(strict_with())
        # D13: sealed mode refuses --gpre (run and the command line), before the plan is read
        res["d13_run"] = refused(lambda: run(d / "out", "sealed", [8], 1, None, {"seed": 1}, None, "x.json"))
        err = io.StringIO()
        argv = sys.argv
        try:
            sys.argv = ["tvi_score.py", "--out", str(d / "out"), "--prereg", str(d / "no_plan.md"), "--gpre",
                        str(d / "x.json")]
            with contextlib.redirect_stderr(err):
                rc = main()
        finally:
            sys.argv = argv
        res["d13_main"] = rc == 1 and "--gpre is smoke-only" in err.getvalue() and not (d / "out").exists()
    bad_keys = sorted(k for k, v in res.items() if not v)
    _check(not bad_keys, f"D7, D8, D9, D13, D16: {len(res)} refusals hold ({', '.join(sorted(res))})"
           + (f"; NOT refused: {bad_keys}" if bad_keys else ""))


# ------------------------------------------------------------------------------------------ main

def _parse_stages(s: str) -> list:
    if s == "all":
        return list(range(1, 9))
    try:
        v = int(s)
    except ValueError:
        raise TviError(f"--stage {s!r}: give 1..8 or all")
    if not 1 <= v <= 8:
        raise TviError(f"--stage {v}: give 1..8 or all")
    return [v]


def main() -> int:
    ap = argparse.ArgumentParser(description="tvi_score: the locked scorer")
    ap.add_argument("--out")
    gm = ap.add_mutually_exclusive_group()
    gm.add_argument("--smoke", action="store_true")
    gm.add_argument("--prereg", default=None)
    gm.add_argument("--selftest", action="store_true")
    ap.add_argument("--stage", default="all")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--receipt", default=None)
    ap.add_argument("--gpre", default=None, help="smoke only: G-PRE output whose sha256 the receipt carries")
    ap.add_argument("--plan", default=None, help="smoke only: a plan whose fence scores the smoke receipt")
    ap.add_argument("--n-boot", type=int, default=None, help="smoke only")
    a = ap.parse_args()
    try:
        if a.selftest:
            return selftest()
        if not a.out or not (a.smoke or a.prereg):
            ap.error("give --out OUT and --smoke or --prereg PLAN (or --selftest)")
        stages = _parse_stages(a.stage)
        if a.prereg:
            if a.gpre is not None:
                raise TviError("--gpre is smoke-only: sealed mode reads the locked G-PRE summary tvi_gpre.json "
                               "next to tvi_score.py and nothing else (ruling D13)")
            if a.n_boot is not None or a.plan is not None:
                raise TviError("--n-boot and --plan are smoke-only; sealed runs use the sealed counts")
            info = C.assert_sealed(a.prereg)
            C.check_seed_accepted(info["seed"])
            return run(a.out, "sealed", stages, a.procs, a.receipt, info, a.prereg, a.gpre)
        return run(a.out, "smoke", stages, a.procs, a.receipt, None, a.plan, a.gpre,
                   a.n_boot if a.n_boot is not None else N_BOOT)
    except Refused as e:
        print(f"FAIL: {e}", file=sys.stderr)
        return 2
    except TviError as e:
        print(f"FAIL: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
