"""Text against insides: the statistics of parts A (nulls), B, C and E as pure functions (numpy, scipy).

Ranks, Q2 transforms, residualising, consensus components, partial Spearman (single and batched), the cell
statistic with the pool span (pool_partial: every cell of a hidden column k is controlled by the full span of
the hidden vectors of pool(k), the stage-2 hidden models outside fam(k); a fast path through shared Gram
blocks and its slow reference pool_partial_ref), the residual model R3 of part B (closed form: additive fit on
the off-family cells, Tukey's one degree of freedom, an instruct match, a size match, a size nearness, a
text-reliability attenuation with free hidden loadings and one rank-1 term with fitted scores; single and
batched), the G2 sign-flip test over text families, the exact within-family G3 enumeration on E, twin
crossovers, word bootstraps, cross-fitted R2 shares, join nulls.
    python tvi_stats.py --selftest      CPU, made-up data only, prints timings
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import tvi_common as C   # noqa: E402

import argparse          # noqa: E402
import itertools         # noqa: E402
import math              # noqa: E402
import time              # noqa: E402

import numpy as np       # noqa: E402
from scipy import stats as sst   # noqa: E402

TviError = C.TviError
TIE_EPS = 1e-12


# ------------------------------------------------------------------------------------------ basics

def _finite(a, what: str) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    if not np.all(np.isfinite(a)):
        raise TviError(f"{what}: non-finite values")
    return a


def rank(x) -> np.ndarray:
    """Ranks 1..n, average ties."""
    return sst.rankdata(_finite(x, "rank"))


def pearson(x, y) -> float:
    x = _finite(x, "pearson x")
    y = _finite(y, "pearson y")
    if x.shape != y.shape or x.ndim != 1 or x.size < 3:
        raise TviError(f"pearson: shapes {x.shape} {y.shape}")
    xc = x - x.mean()
    yc = y - y.mean()
    den = math.sqrt(float(xc @ xc) * float(yc @ yc))
    if den == 0.0:
        raise TviError("pearson: zero variance")
    return float(xc @ yc) / den


def spearman(x, y) -> float:
    return pearson(rank(x), rank(y))


def spearman_brown(r: float) -> float:
    """2r / (1 + r) for r > 0; 0.0 for r <= 0 (the lead's rule e)."""
    r = float(r)
    if not math.isfinite(r):
        raise TviError(f"spearman_brown: r = {r}")
    if r <= 0.0:
        return 0.0
    return 2.0 * r / (1.0 + r)


def ceil23(n: int) -> int:
    """ceil(2n/3) in integer arithmetic."""
    n = int(n)
    if n < 0:
        raise TviError("ceil23: negative n")
    return (2 * n + 2) // 3


def perm_p(obs: float, null) -> float:
    """(1 + #(null >= obs - 1e-12)) / (1 + N), for sampled permutations."""
    null = _finite(null, "perm_p null").ravel()
    if not math.isfinite(float(obs)) or null.size == 0:
        raise TviError("perm_p: bad observed value or empty null")
    return float(1 + np.count_nonzero(null >= float(obs) - TIE_EPS)) / float(1 + null.size)


def exact_p(obs: float, null) -> float:
    """#(null >= obs - 1e-12) / N, for a complete enumeration that holds the identity."""
    null = _finite(null, "exact_p null").ravel()
    if not math.isfinite(float(obs)) or null.size == 0:
        raise TviError("exact_p: bad observed value or empty null")
    return float(np.count_nonzero(null >= float(obs) - TIE_EPS)) / float(null.size)


def boot_bounds(vals, level: float = 0.95) -> tuple:
    """Two-sided percentile interval (lower, upper) of bootstrap values; level 0.95 -> 2.5th, 97.5th."""
    v = _finite(vals, "boot_bounds").ravel()
    if v.size < 2:
        raise TviError("boot_bounds: fewer than 2 values")
    a = (1.0 - level) / 2.0
    return float(np.quantile(v, a)), float(np.quantile(v, 1.0 - a))


def null_quantile(null, q: float = 0.99) -> float:
    """q-quantile of a null, method 'higher' (an attained null value)."""
    v = _finite(null, "null_quantile").ravel()
    return float(np.quantile(v, q, method="higher"))


def trigram_dist(a: str, b: str) -> float:
    """1 - Jaccard of character trigrams of '^' + w + '$'."""
    def grams(w):
        s = "^" + w + "$"
        return {s[i:i + 3] for i in range(len(s) - 2)}
    ga, gb = grams(a), grams(b)
    u = ga | gb
    if not u:
        return 0.0
    return 1.0 - len(ga & gb) / len(u)


# ------------------------------------------------------------------------------------------ Q2 transform

def _double_centre(M: np.ndarray) -> np.ndarray:
    """Symmetric matrix with NaN off the kept cells: x - rowmean_i - rowmean_j + grand mean (nan-means)."""
    ok = np.isfinite(M)
    cnt = ok.sum(1)
    s = np.where(ok, M, 0.0).sum(1)
    rm = np.full(M.shape[0], np.nan)
    rm[cnt > 0] = s[cnt > 0] / cnt[cnt > 0]
    gm = float(np.where(ok, M, 0.0).sum() / ok.sum())
    return M - rm[:, None] - rm[None, :] + gm


def q2_transform(raw, set_name: str, mask, pairs) -> np.ndarray:
    """Q2 vector on the kept cells. J, N, S: average ranks within each kind, z-scored within kind (ddof 0).
    R: symmetric matrix of kept cells, double-centred with nan-means, cells read back in order, ranked."""
    raw = np.asarray(raw, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    pairs = np.asarray(pairs, dtype=np.int64)
    if raw.ndim != 1 or mask.shape != raw.shape or pairs.shape != (raw.size, 2):
        raise TviError(f"q2_transform: shapes raw {raw.shape} mask {mask.shape} pairs {pairs.shape}")
    kept = _finite(raw[mask], f"q2_transform {set_name} kept cells")
    kp = pairs[mask]
    if kept.size < 3:
        raise TviError("q2_transform: fewer than 3 kept cells")
    if C.has_kinds(set_name):
        k0, k1 = kp[:, 0] // C.GROUP, kp[:, 1] // C.GROUP
        if np.any(k0 != k1):
            raise TviError("q2_transform: a cross-kind cell in a kinds set")
        out = np.empty_like(kept)
        for kd in np.unique(k0):
            sel = k0 == kd
            r = sst.rankdata(kept[sel])
            sd = r.std()
            if sd == 0.0:
                raise TviError(f"q2_transform: kind {int(kd)} has fewer than 2 distinct ranks")
            out[sel] = (r - r.mean()) / sd
        return out
    if set_name == "R":
        n = int(pairs.max()) + 1
        M = np.full((n, n), np.nan)
        M[kp[:, 0], kp[:, 1]] = kept
        M[kp[:, 1], kp[:, 0]] = kept
        D = _double_centre(M)
        return sst.rankdata(D[kp[:, 0], kp[:, 1]])
    raise TviError(f"q2_transform: unknown set {set_name!r}")


# ------------------------------------------------------------------------------------------ residualising

def _design(X, k: int) -> np.ndarray:
    if X is None:
        return np.ones((k, 1))
    X = _finite(X, "design")
    if X.ndim == 1:
        X = X[:, None]
    if X.shape[0] != k:
        raise TviError(f"design has {X.shape[0]} rows, expected {k}")
    return np.column_stack([np.ones(k), X])


def ols_resid(y, X) -> np.ndarray:
    """Residuals of y on [1, X] by least squares (minimum-norm on rank deficiency)."""
    y = _finite(y, "ols_resid y")
    Z = _design(X, y.size)
    beta, *_ = np.linalg.lstsq(Z, y, rcond=None)
    return y - Z @ beta


def partial_spearman(t, h, X) -> float:
    """Rank t and h; X used raw; Pearson of the residuals of both on [1, X]."""
    return pearson(ols_resid(rank(t), X), ols_resid(rank(h), X))


def partial_spearman_batch(T, H, X) -> np.ndarray:
    """Batched partial_spearman. T, H (B, k); X (B, k, p) or (k, p) shared. Returns (B,)."""
    T = _finite(T, "partial batch T")
    H = _finite(H, "partial batch H")
    X = _finite(X, "partial batch X")
    if T.ndim != 2 or T.shape != H.shape:
        raise TviError(f"partial batch: T {T.shape} H {H.shape}")
    B, k = T.shape
    if X.ndim == 2:
        X = np.broadcast_to(X, (B,) + X.shape)
    if X.shape[:2] != (B, k):
        raise TviError(f"partial batch: X {X.shape}")
    Xc = X - X.mean(1, keepdims=True)
    rt = sst.rankdata(T, axis=1)
    rh = sst.rankdata(H, axis=1)
    Y = np.stack([rt - rt.mean(1, keepdims=True), rh - rh.mean(1, keepdims=True)], axis=2)   # (B,k,2)
    G = np.einsum("bkp,bkq->bpq", Xc, Xc)
    Gi = np.linalg.pinv(G, rcond=1e-12, hermitian=True)
    beta = Gi @ np.einsum("bkp,bkq->bpq", Xc, Y)
    R = Y - Xc @ beta
    num = np.einsum("bk,bk->b", R[:, :, 0], R[:, :, 1])
    den = np.sqrt(np.einsum("bk,bk->b", R[:, :, 0], R[:, :, 0]) * np.einsum("bk,bk->b", R[:, :, 1], R[:, :, 1]))
    if np.any(den == 0.0):
        raise TviError("partial batch: zero residual variance")
    return num / den


def consensus_pcs(H, n_pc: int | None = None) -> np.ndarray:
    """H (n_models, k): cells as rows, columns centred, SVD scores U*S of the top n_pc; n_pc None (the rule of
    round 3): all min(k, n_models) components, the full span of the pool. Returns (k, n_pc)."""
    H = _finite(H, "consensus_pcs")
    Z = H.T - H.T.mean(0, keepdims=True)
    if n_pc is None:
        n_pc = min(Z.shape)
    if n_pc > min(Z.shape):
        raise TviError(f"consensus_pcs: n_pc {n_pc} exceeds {Z.shape}")
    U, S, _ = np.linalg.svd(Z, full_matrices=False)
    return U[:, :n_pc] * S[:n_pc]


# ------------------------------------------------------------------------------------------ the cell statistic

POOL_RCOND = 1e-12          # relative eigenvalue cut-off of the pool and X0 Gram pseudo-inverses (fast path)


def build_pool_spec(shape, cells, vec) -> dict:
    """The structure of one cell-statistic computation. shape (M, H'): the output matrix. cells: list of
    (i, j, m, hkey, pool, block): output position (i, j), text row m, the key of the hidden vector h of the
    cell, the keys of its pool vectors (a tuple; the controls are their full span) and a block key (cells
    with equal block keys share one Gram block: the union of their pool vectors). vec(key) -> (K,) raw vector.
    Hidden keys and pool keys are looked up through vec in two dictionaries. Returns arrays only."""
    M, Hn = int(shape[0]), int(shape[1])
    hkeys, vkeys, bkeys = {}, {}, {}
    blocks, pools = [], {}
    cm, ch, cb, crp, chp, cp, cout = [], [], [], [], [], [], []
    seen = set()
    for (i, j, m, hk, pool, bk) in cells:
        if not (0 <= i < M and 0 <= j < Hn) or (i, j) in seen:
            raise TviError(f"build_pool_spec: cell ({i},{j}) outside {shape} or given twice")
        seen.add((i, j))
        if len(pool) < 1:
            raise TviError(f"build_pool_spec: cell ({i},{j}) has an empty pool")
        if hk not in hkeys:
            hkeys[hk] = len(hkeys)
        if bk not in bkeys:
            bkeys[bk] = len(blocks)
            blocks.append({"v": {}, "rows": {}, "h": {}})
        b = bkeys[bk]
        blk = blocks[b]
        for pk in pool:
            if pk not in vkeys:
                vkeys[pk] = len(vkeys)
            if vkeys[pk] not in blk["v"]:
                blk["v"][vkeys[pk]] = len(blk["v"])
        if m not in blk["rows"]:
            blk["rows"][m] = len(blk["rows"])
        if hkeys[hk] not in blk["h"]:
            blk["h"][hkeys[hk]] = len(blk["h"])
        loc = tuple(sorted(blk["v"][vkeys[pk]] for pk in pool))
        if len(set(loc)) != len(loc):
            raise TviError(f"build_pool_spec: cell ({i},{j}) names a pool vector twice")
        pid = pools.setdefault((b, loc), len(pools))
        cm.append(m)
        ch.append(hkeys[hk])
        cb.append(b)
        crp.append(blk["rows"][m])
        chp.append(blk["h"][hkeys[hk]])
        cp.append(pid)
        cout.append(i * Hn + j)
    if not cells:
        raise TviError("build_pool_spec: no cell")
    Hd = np.stack([_finite(vec(k), f"hidden vector {k}") for k in hkeys])
    Vd = np.stack([_finite(vec(k), f"pool vector {k}") for k in vkeys])
    if Hd.shape[1] != Vd.shape[1]:
        raise TviError("build_pool_spec: hidden and pool vectors differ in length")
    nbmax = max(len(b["v"]) for b in blocks)
    Q = max(len(loc) for (_, loc) in pools)
    pb = np.empty(len(pools), dtype=np.int64)
    pidx = np.full((len(pools), Q), nbmax, dtype=np.int64)       # padding: the zero row of a block
    for (b, loc), pid in pools.items():
        pb[pid] = b
        pidx[pid, :len(loc)] = loc
    blk_out = [{"v": np.array(list(b["v"]), dtype=np.int64), "rows": np.array(list(b["rows"]), dtype=np.int64),
                "h": np.array(list(b["h"]), dtype=np.int64)} for b in blocks]
    return {"shape": (M, Hn), "Hd": Hd, "Vd": Vd, "hkeys": list(hkeys), "vkeys": list(vkeys), "blocks": blk_out,
            "pool_block": pb, "pool_idx": pidx, "pool_size": np.array([len(loc) for (_, loc) in pools]),
            "nbmax": int(nbmax), "nrmax": max(len(b["rows"]) for b in blocks),
            "nhmax": max(len(b["h"]) for b in blocks), "cm": np.array(cm, dtype=np.int64),
            "ch": np.array(ch, dtype=np.int64), "cb": np.array(cb, dtype=np.int64),
            "crp": np.array(crp, dtype=np.int64), "chp": np.array(chp, dtype=np.int64),
            "cp": np.array(cp, dtype=np.int64), "cout": np.array(cout, dtype=np.int64)}


def spec_rows(spec: dict, keep) -> dict:
    """The spec restricted to the cells of the text rows keep (renumbered 0..len(keep)-1, output rows likewise);
    pools and Gram blocks are rebuilt from the kept cells."""
    keep = [int(r) for r in keep]
    pos = {r: i for i, r in enumerate(keep)}
    M, Hn = spec["shape"]
    hd = {i: k for i, k in enumerate(spec["hkeys"])}
    vk = spec["vkeys"]
    cells = []
    for c in range(spec["cm"].size):
        m = int(spec["cm"][c])
        if m not in pos:
            continue
        i, j = divmod(int(spec["cout"][c]), Hn)
        if i != m:
            raise TviError("spec_rows: a cell's output row differs from its text row")
        b = int(spec["cb"][c])
        loc = spec["pool_idx"][spec["cp"][c]][:spec["pool_size"][spec["cp"][c]]]
        pool = tuple(vk[int(spec["blocks"][b]["v"][q])] for q in loc)
        cells.append((pos[m], j, pos[m], hd[int(spec["ch"][c])], pool, b))
    hmap = {k: spec["Hd"][i] for i, k in enumerate(spec["hkeys"])}
    vmap = {k: spec["Vd"][i] for i, k in enumerate(spec["vkeys"])}
    return _build_from_maps((len(keep), Hn), cells, hmap, vmap)


def _build_from_maps(shape, cells, hmap, vmap) -> dict:
    """build_pool_spec with separate hidden and pool vector maps (keys may coincide between the two)."""
    tagged = [(i, j, m, ("h", hk), tuple(("v", pk) for pk in pool), bk) for (i, j, m, hk, pool, bk) in cells]

    def vec(k):
        return hmap[k[1]] if k[0] == "h" else vmap[k[1]]
    sp = build_pool_spec(shape, tagged, vec)
    sp["hkeys"] = [k[1] for k in sp["hkeys"]]
    sp["vkeys"] = [k[1] for k in sp["vkeys"]]
    return sp


def _centred(A, axis):
    return A - A.mean(axis=axis, keepdims=True)


def pool_partial(T, X0, spec: dict, idx=None) -> np.ndarray:
    """The cell statistic, fast path (ruling C of round 3). P[i, j] of every cell: rank t_m and h at the cells
    idx (all when None), residualise both on [1, X0_m, the pool vectors of the cell] (raw, taken at idx; the
    constant and the pool vectors span the same space as the full set of consensus_pcs components), Pearson
    of the residuals. Computed from Gram blocks: per block one Gram of its pool vectors and their products with
    the rows' t and X0 and the cells' h; per pool a pseudo-inverse of its sub-Gram (cut-off POOL_RCOND);
    Frisch-Waugh for X0. T (M,K), X0 (M,K,p0). Cells not in the spec are NaN. Equal to pool_partial_ref to
    1e-10 (selftest)."""
    T = np.asarray(T, dtype=np.float64)
    X0 = np.asarray(X0, dtype=np.float64)
    M, Hn = spec["shape"]
    if T.shape[0] != M or X0.shape[:2] != T.shape:
        raise TviError(f"pool_partial: T {T.shape} X0 {X0.shape} for spec rows {M}")
    if idx is None:
        t, x, h, v = T, X0, spec["Hd"], spec["Vd"]
    else:
        idx = np.asarray(idx, dtype=np.int64)
        t, x, h, v = T[:, idx], X0[:, idx, :], spec["Hd"][:, idx], spec["Vd"][:, idx]
    t = _centred(sst.rankdata(t, axis=1), 1)
    h = _centred(sst.rankdata(h, axis=1), 1)
    x = _centred(x, 1)
    v = _centred(v, 1)
    p = x.shape[2]
    cm, ch, cb, crp, chp, cp = spec["cm"], spec["ch"], spec["cb"], spec["crp"], spec["chp"], spec["cp"]
    C_ = cm.size
    Stt = np.einsum("mk,mk->m", t, t)
    St0 = np.einsum("mk,mkp->mp", t, x)
    S00 = np.einsum("mkp,mkq->mpq", x, x)
    Shh = np.einsum("jk,jk->j", h, h)
    if C_ * 2 >= M * h.shape[0]:
        Sth = (t @ h.T)[cm, ch]
        Sh0 = np.einsum("jk,mkp->mjp", h, x)[cm, ch]
    else:
        Sth = np.empty(C_)
        Sh0 = np.empty((C_, p))
        step = 64
        for s0 in range(0, C_, step):
            sl = slice(s0, s0 + step)
            hh = h[ch[sl]]
            Sth[sl] = np.einsum("ck,ck->c", t[cm[sl]], hh)
            Sh0[sl] = np.einsum("ck,ckp->cp", hh, x[cm[sl]])
    nb1 = spec["nbmax"] + 1
    NB = len(spec["blocks"])
    G = np.zeros((NB, nb1, nb1))
    At = np.zeros((NB, nb1, spec["nrmax"]))
    Ax = np.zeros((NB, nb1, spec["nrmax"], p))
    Ah = np.zeros((NB, nb1, spec["nhmax"]))
    xr = np.ascontiguousarray(np.transpose(x, (1, 0, 2)))            # (K, M, p): products through BLAS
    for b, blk in enumerate(spec["blocks"]):
        vb = v[blk["v"]]
        n_, nr, nh = vb.shape[0], blk["rows"].size, blk["h"].size
        G[b, :n_, :n_] = vb @ vb.T
        At[b, :n_, :nr] = vb @ t[blk["rows"]].T
        Ax[b, :n_, :nr] = (vb @ xr[:, blk["rows"], :].reshape(xr.shape[0], nr * p)).reshape(n_, nr, p)
        Ah[b, :n_, :nh] = vb @ h[blk["h"]].T
    pb, pidx = spec["pool_block"], spec["pool_idx"]
    Gp = G[pb[:, None, None], pidx[:, :, None], pidx[:, None, :]]
    Gi = np.linalg.pinv(Gp, rcond=POOL_RCOND, hermitian=True)
    I = pidx[cp]
    at = At[cb[:, None], I, crp[:, None]]
    ax = Ax[cb[:, None], I, crp[:, None]]
    ah = Ah[cb[:, None], I, chp[:, None]]
    Gc = Gi[cp]
    gt = np.einsum("cqr,cr->cq", Gc, at)
    gh = np.einsum("cqr,cr->cq", Gc, ah)
    tt = Stt[cm] - (at * gt).sum(1)
    hh_ = Shh[ch] - (ah * gh).sum(1)
    th = Sth - (at * gh).sum(1)
    tx = St0[cm] - np.einsum("cq,cqp->cp", gt, ax)
    hx = Sh0 - np.einsum("cq,cqp->cp", gh, ax)
    xx = S00[cm] - np.einsum("cqp,cqr,crs->cps", ax, Gc, ax)
    Xi = np.linalg.pinv(xx, rcond=POOL_RCOND, hermitian=True)
    Ctt = tt - np.einsum("cp,cpq,cq->c", tx, Xi, tx)
    Chh = hh_ - np.einsum("cp,cpq,cq->c", hx, Xi, hx)
    Cth = th - np.einsum("cp,cpq,cq->c", tx, Xi, hx)
    den = np.sqrt(Ctt * Chh)
    if np.any(~(den > 0)):
        raise TviError("pool_partial: zero residual variance")
    out = np.full(M * Hn, np.nan)
    out[spec["cout"]] = Cth / den
    return out.reshape(M, Hn)


def pool_partial_ref(T, X0, spec: dict, idx=None, cells=None) -> np.ndarray:
    """Slow reference of pool_partial: per cell tvi_stats.partial_spearman(t_m, h, [X0_m, consensus_pcs(pool
    vectors) with all components]) on the full cells, the components taken at idx. cells: optional list of
    cell numbers (others NaN)."""
    T = np.asarray(T, dtype=np.float64)
    X0 = np.asarray(X0, dtype=np.float64)
    M, Hn = spec["shape"]
    ix = np.arange(T.shape[1]) if idx is None else np.asarray(idx, dtype=np.int64)
    out = np.full(M * Hn, np.nan)
    for c in (range(spec["cm"].size) if cells is None else cells):
        m, b, pid = int(spec["cm"][c]), int(spec["cb"][c]), int(spec["cp"][c])
        loc = spec["pool_idx"][pid][:spec["pool_size"][pid]]
        pv = spec["Vd"][spec["blocks"][b]["v"][loc]]
        pcs = consensus_pcs(pv, None)
        X = np.column_stack([X0[m][ix], pcs[ix]])
        out[spec["cout"][c]] = partial_spearman(T[m][ix], spec["Hd"][spec["ch"][c]][ix], X)
    return out.reshape(M, Hn)


# ------------------------------------------------------------------------------------------ residual model R3

def _log10_mean_all() -> float:
    v = [math.log10(float(m.n_params)) for m in C.MODELS if getattr(m, "n_params", None)]
    if len(v) != len(C.MODELS):
        raise TviError("residual model R3: the model table lacks n_params for some model")
    return float(np.mean(v))


LOG10_NPARAMS_MEAN = _log10_mean_all()     # mean of log10(n_params) over the 20 models of the table


def size_score(n_params) -> float:
    """s = log10(n_params) minus the mean of log10(n_params) over the 20 models; 0.0 when n_params is None."""
    if n_params is None:
        return 0.0
    n = float(n_params)
    if not n > 0:
        raise TviError(f"size_score: n_params {n_params!r}")
    return math.log10(n) - LOG10_NPARAMS_MEAN


def covariates(keys, instruct=None, n_params=None) -> tuple:
    """(i, s) arrays for keys: i = Model.instruct (+1/-1), s = size_score(Model.n_params). instruct and n_params:
    optional {key: value} overrides (made-up keys outside the table: give them, or i = 0 and s = 0)."""
    instruct = instruct or {}
    n_params = n_params or {}
    i = np.empty(len(keys))
    s = np.empty(len(keys))
    for j, k in enumerate(keys):
        row = C.BY_KEY.get(k)
        iv = instruct.get(k, row.instruct if row is not None else 0)
        nv = n_params.get(k, row.n_params if row is not None else None)
        if iv not in (-1, 0, 1):
            raise TviError(f"covariates: instruct of {k} is {iv!r}")
        i[j] = float(iv)
        s[j] = size_score(nv)
    return i, s


def offfamily_mask(row_fam, col_fam) -> np.ndarray:
    """(M,K) bool: fam(row) differs from fam(col)."""
    return np.asarray(row_fam, dtype=object)[:, None] != np.asarray(col_fam, dtype=object)[None, :]


def _r_dummies(rows, cols, M: int, H: int) -> np.ndarray:
    n = rows.size
    X = np.zeros((n, 1 + M + H))
    X[:, 0] = 1.0
    X[np.arange(n), 1 + rows] = 1.0
    X[np.arange(n), 1 + M + cols] = 1.0
    return X


def _r_mask(P, fit_mask) -> np.ndarray:
    W = np.asarray(fit_mask, dtype=bool)
    if W.shape != P.shape[-2:]:
        raise TviError(f"residual model R3: mask {W.shape} for P {P.shape}")
    return W


def _r_check_w(W) -> tuple:
    rows, cols = np.nonzero(W)
    M, H = W.shape
    if np.any(W.sum(1) == 0) or np.any(W.sum(0) == 0):
        raise TviError("residual model R3: a row or column has no off-family cell with data")
    X1 = _r_dummies(rows, cols, M, H)
    rk = int(np.linalg.matrix_rank(X1))
    if rk != M + H - 1:
        raise TviError(f"residual model R3: the off-family cells are not connected (additive rank {rk}, "
                       f"expected {M + H - 1})")
    return rows, cols, X1


def _no_var(v) -> bool:
    v = np.asarray(v, dtype=np.float64)
    return v.size == 0 or float(v.max() - v.min()) <= 1e-12 * max(1.0, float(np.abs(v).max()))


def _r_parts(a1, M: int, H: int) -> tuple:
    """Step-1 coefficients -> (mu, r centred over rows, c centred over columns); unique on a connected W."""
    a = a1[1:1 + M]
    b = a1[1 + M:1 + M + H]
    return float(a1[0] + a.mean() + b.mean()), a - a.mean(), b - b.mean()


R3_FIXED = ("I", "S", "N")      # shared regressors of R3 besides the dummies and the per-column zA terms


def _r3_fixed(rows, cols, M: int, H: int, i_row, i_col, s_row, s_col, a_row) -> tuple:
    """The regressors of R3 that do not depend on P: zI, zS, zN on all cells and one zA_k per hidden column.
    Returns (names with variance on W, W-design columns (n, p), full-cell maps {name: (M,H)}, zero-variance
    names, centred a)."""
    a = np.zeros(M) if a_row is None else _finite(a_row, "R3 a_row")
    if a.shape != (M,):
        raise TviError(f"R3: a_row has shape {a.shape}, expected ({M},)")
    ac = a - a.mean()
    full = {"I": np.outer(i_row, i_col), "S": np.outer(s_row, s_col),
            "N": -np.abs(s_row[:, None] - s_col[None, :])}
    for k in range(H):
        Zk = np.zeros((M, H))
        Zk[:, k] = ac
        full[f"A{k}"] = Zk
    names, zero, colsW = [], [], []
    for nm in list(R3_FIXED) + [f"A{k}" for k in range(H)]:
        w = full[nm][rows, cols]
        if _no_var(w):
            zero.append(nm)
        else:
            names.append(nm)
            colsW.append(w)
    Xs = np.column_stack(colsW) if colsW else np.zeros((rows.size, 0))
    return names, Xs, full, zero, ac


def _r3_record(coef: dict, H: int) -> dict:
    return {"theta_T": coef.get("T", 0.0), "delta_I": coef.get("I", 0.0), "delta_S": coef.get("S", 0.0),
            "delta_N": coef.get("N", 0.0), "theta_U": coef.get("U", 0.0),
            "gamma_A": np.array([coef.get(f"A{k}", 0.0) for k in range(H)])}


def _skew(v) -> float:
    v = np.asarray(v, dtype=np.float64)
    sd = v.std()
    return float(((v - v.mean()) ** 3).mean() / sd ** 3) if sd > 0 else 0.0


def resid_R(P, fit_mask, i_row, i_col, s_row, s_col, a_row=None) -> dict:
    """Residual model R3 (ruling R of round 3). W = fit_mask (the off-family cells of rows with data; P finite
    on W). Regressors on all cells, coefficients by least squares on W (numpy.linalg.lstsq, minimum norm):
    (1) constant, row and column dummies; (2) zT = r_m c_k, r and c from the additive fit on W (Tukey);
    (3) zI = i_m i_k; (4) zS = s_m s_k; (5) zN = -|s_m - s_k|; (6) zA_k = (a_m - mean a) [k' == k], one per hidden
    column, a = a_row (sqrt of the text reliability, held fixed; None: 0, no variance); (7) zU = u_m v_k, u and v
    the top singular vectors of Z = the residual of (1)-(6) on W, 0 elsewhere. Final fit on (1)-(7); E = P -
    fitted on all cells. A regressor without variance on W gets coefficient 0 and is named in 'zero_variance'.
    Records theta_T, delta_I, delta_S, delta_N, theta_U, gamma_A, the two largest singular values of Z, rank,
    resid_sd_W and the skewness of E on W."""
    P = np.asarray(P, dtype=np.float64)
    if P.ndim != 2:
        raise TviError(f"resid_R: P {P.shape}")
    W = _r_mask(P, fit_mask)
    if not np.all(np.isfinite(P[W])):
        raise TviError("resid_R: non-finite value on a fitted cell")
    M, H = P.shape
    i_row, i_col = _finite(i_row, "resid_R i_row"), _finite(i_col, "resid_R i_col")
    s_row, s_col = _finite(s_row, "resid_R s_row"), _finite(s_col, "resid_R s_col")
    if i_row.shape != (M,) or s_row.shape != (M,) or i_col.shape != (H,) or s_col.shape != (H,):
        raise TviError("resid_R: covariate shapes do not match P")
    rows, cols, X1 = _r_check_w(W)
    n = rows.size
    y = P[rows, cols]
    a1, *_ = np.linalg.lstsq(X1, y, rcond=None)
    mu1, r1, c1 = _r_parts(a1, M, H)
    zT = np.outer(r1, c1)
    names, Xs, full, zero, ac = _r3_fixed(rows, cols, M, H, i_row, i_col, s_row, s_col, a_row)
    full["T"] = zT
    if _no_var(zT[rows, cols]):
        zero = ["T"] + zero
    else:
        names = ["T"] + names
        Xs = np.column_stack([zT[rows, cols], Xs])
    X6 = np.column_stack([X1, Xs])
    b6, *_ = np.linalg.lstsq(X6, y, rcond=None)
    Zm = np.zeros((M, H))
    Zm[rows, cols] = y - X6 @ b6
    U_, sv, Vt = np.linalg.svd(Zm)
    zU = np.outer(U_[:, 0], Vt[0])
    full["U"] = zU
    if sv[0] <= 1e-13 * math.sqrt(n) * max(1.0, float(np.abs(y).max())) or _no_var(zU[rows, cols]):
        zero.append("U")
        X7 = X6
    else:
        names.append("U")
        X7 = np.column_stack([X6, zU[rows, cols]])
    beta, _, rank, _ = np.linalg.lstsq(X7, y, rcond=None)
    coef = {}
    for j, k in enumerate(names):
        coef[k] = float(beta[1 + M + H + j])
    fit = beta[0] + beta[1:1 + M][:, None] + beta[1 + M:1 + M + H][None, :]
    for k in names:
        fit = fit + coef[k] * full[k]
    E = P - fit
    sse = float(((y - X7 @ beta) ** 2).sum())
    out = {"E": E, "fit": fit, "rank": int(rank), "full_rank": int(X7.shape[1]),
           "rank_deficient": bool(rank < X7.shape[1]), "zero_variance": zero, "n_fit_cells": int(n),
           "resid_sd_W": math.sqrt(sse / (n - rank)) if n > rank else float("nan"),
           "sv_Z": [float(sv[0]), float(sv[1]) if sv.size > 1 else 0.0], "skew_E_W": _skew(E[rows, cols]),
           "additive": {"mu": mu1, "r": r1, "c": c1}, "a_centred": ac, "U_scores": {"u": U_[:, 0], "v": Vt[0]}}
    out.update(_r3_record(coef, H))
    return out


def resid_R_batch(Pb, fit_mask, i_row, i_col, s_row, s_col, a_row=None) -> dict:
    """resid_R (R3) for B matrices on one shared mask and shared covariates: the dummies, zI, zS, zN and the zA
    terms form one shared design; zT and zU are per matrix (Frisch-Waugh against the shared span, which is
    taken from an SVD of the shared design with the cut-off numpy.linalg.lstsq uses). A matrix whose zT or zU
    is nearly inside the shared span, whose top two singular values of Z nearly tie, or whose two-term solve is
    ill-conditioned is fitted by resid_R itself. E equals resid_R to 1e-10 (selftest). Returns E, fit (B,M,K),
    theta_T, theta_U (B,) and the matrices that fell back to resid_R."""
    Pb = np.asarray(Pb, dtype=np.float64)
    if Pb.ndim != 3:
        raise TviError(f"resid_R_batch: P {Pb.shape}")
    B, M, H = Pb.shape
    W = _r_mask(Pb, fit_mask)
    if not np.all(np.isfinite(Pb[:, W])):
        raise TviError("resid_R_batch: non-finite value on a fitted cell")
    i_row, i_col = _finite(i_row, "i_row"), _finite(i_col, "i_col")
    s_row, s_col = _finite(s_row, "s_row"), _finite(s_col, "s_col")
    rows, cols, X1 = _r_check_w(W)
    n = rows.size
    Y = Pb[:, rows, cols]                                                   # (B,n)
    X1p = np.linalg.pinv(X1, rcond=np.finfo(np.float64).eps * max(X1.shape))
    A1 = Y @ X1p.T
    a = A1[:, 1:1 + M]
    b = A1[:, 1 + M:1 + M + H]
    r1 = a - a.mean(1, keepdims=True)
    c1 = b - b.mean(1, keepdims=True)
    names, Xs, full, zero, ac = _r3_fixed(rows, cols, M, H, i_row, i_col, s_row, s_col, a_row)
    X0 = np.column_stack([X1, Xs])
    U0, s0, _ = np.linalg.svd(X0, full_matrices=False)
    Q0 = U0[:, s0 > np.finfo(np.float64).eps * max(X0.shape[0], X0.shape[1] + 2) * s0[0]]
    X0p = np.linalg.pinv(X0, rcond=np.finfo(np.float64).eps * max(X0.shape[0], X0.shape[1] + 2))

    def proj(A):
        return A - (A @ Q0) @ Q0.T
    zt = r1[:, rows] * c1[:, cols]                                          # (B,n)
    ztr = proj(zt)
    yr = proj(Y)
    nzt = (ztr * ztr).sum(1)
    tvar = np.array([not _no_var(zt[j]) for j in range(B)])
    okt = tvar & (nzt > 1e-16 * np.maximum((zt * zt).sum(1), 1e-300))
    th6 = np.where(okt, (ztr * yr).sum(1) / np.where(okt, nzt, 1.0), 0.0)
    res6 = yr - th6[:, None] * ztr
    Zm = np.zeros((B, M, H))
    Zm[:, rows, cols] = res6
    Uz, sv, Vtz = np.linalg.svd(Zm)
    u, v = Uz[:, :, 0], Vtz[:, 0, :]
    zu = u[:, rows] * v[:, cols]
    zur = proj(zu)
    ymax = np.abs(Y).max(1)
    uvar = (sv[:, 0] > 1e-13 * math.sqrt(n) * np.maximum(1.0, ymax)) & np.array([not _no_var(zu[j]) for j in range(B)])
    nzu = (zur * zur).sum(1)
    oku = uvar & (nzu > 1e-16 * np.maximum((zu * zu).sum(1), 1e-300))
    gap = (sv[:, 0] - sv[:, 1]) / np.maximum(sv[:, 0], 1e-300)
    a11 = np.where(okt, nzt, 1.0)
    a22 = np.where(oku, nzu, 1.0)
    a12 = np.where(okt & oku, (ztr * zur).sum(1), 0.0)
    b1 = np.where(okt, (ztr * yr).sum(1), 0.0)
    b2 = np.where(oku, (zur * yr).sum(1), 0.0)
    det = a11 * a22 - a12 * a12
    cond_ok = det > 1e-10 * a11 * a22
    dsafe = np.where(cond_ok, det, 1.0)
    thT = np.where(okt, (a22 * b1 - a12 * b2) / dsafe, 0.0)
    thU = np.where(oku, (a11 * b2 - a12 * b1) / dsafe, 0.0)
    B0 = (Y - thT[:, None] * zt - thU[:, None] * zu) @ X0p.T                 # (B,p0)
    fit = B0[:, 0][:, None, None] + B0[:, 1:1 + M][:, :, None] + B0[:, 1 + M:1 + M + H][:, None, :]
    for j, nm in enumerate(names):
        fit = fit + B0[:, 1 + M + H + j][:, None, None] * full[nm][None]
    fit = fit + thT[:, None, None] * r1[:, :, None] * c1[:, None, :] + thU[:, None, None] * u[:, :, None] * v[:, None, :]
    fell = np.flatnonzero((tvar & ~okt) | (uvar & ~oku) | ~cond_ok | (uvar & (gap < 1e-6)))
    for j in fell:
        rr = resid_R(Pb[j], W, i_row, i_col, s_row, s_col, a_row)
        fit[j], thT[j], thU[j] = rr["fit"], rr["theta_T"], rr["theta_U"]
    return {"E": Pb - fit, "fit": fit, "theta_T": thT, "theta_U": thU, "fallback": [int(j) for j in fell]}


# ------------------------------------------------------------------------------------------ part B statistics

def _diag(diag, M: int) -> np.ndarray:
    d = np.asarray(diag, dtype=np.int64)
    if d.shape != (M,):
        raise TviError(f"diag has shape {d.shape}, expected ({M},)")
    return d


def stat_A(E, diag) -> float:
    """Mean over rows with an own column (diag >= 0) of E[m, diag[m]]."""
    E = np.asarray(E, dtype=np.float64)
    d = _diag(diag, E.shape[-2])
    rows = np.flatnonzero(d >= 0)
    if rows.size == 0:
        raise TviError("stat_A: no row has an own column")
    return float(_finite(E[rows, d[rows]], "stat_A cells").mean())


def _sibling_mask(diag, row_fam, col_fam) -> np.ndarray:
    d = np.asarray(diag, dtype=np.int64)
    rf = np.asarray(row_fam, dtype=object)
    cf = np.asarray(col_fam, dtype=object)
    S = (rf[:, None] == cf[None, :])
    S[np.arange(d.size), np.where(d >= 0, d, 0)] &= ~(d >= 0)
    S[d < 0, :] = False
    return S


def stat_B(E, diag, row_fam, col_fam) -> float:
    """Mean over rows with an own column and at least one sibling column of E[m,m] - mean sibling E[m,k]."""
    E = np.asarray(E, dtype=np.float64)
    d = _diag(diag, E.shape[0])
    S = _sibling_mask(d, row_fam, col_fam)
    rows = np.flatnonzero((d >= 0) & S.any(1))
    if rows.size == 0:
        raise TviError("stat_B: no row has a sibling column")
    vals = [E[m, d[m]] - E[m, S[m]].mean() for m in rows]
    return float(_finite(vals, "stat_B cells").mean())


def _stat_A_batch(E, d) -> np.ndarray:
    rows = np.flatnonzero(d >= 0)
    return E[:, rows, d[rows]].mean(1)


def _stat_B_batch(E, d, S) -> np.ndarray:
    rows = np.flatnonzero((d >= 0) & S.any(1))
    own = E[:, rows, d[rows]]
    Sr = S[rows].astype(np.float64)
    sib = (E[:, rows, :] * Sr[None]).sum(2) / Sr.sum(1)[None]
    return (own - sib).mean(1)


def own_minus_other(P, diag, row_fam, col_fam) -> tuple:
    """G2 bootstrap quantity: mean over rows with an own column of P[m,m] minus the mean over other families
    (each weighted equally) of the family-mean P[m,k]. Returns (mean, per-row array)."""
    P = np.asarray(P, dtype=np.float64)
    d = _diag(diag, P.shape[0])
    rf = np.asarray(row_fam, dtype=object)
    cf = np.asarray(col_fam, dtype=object)
    fams = list(dict.fromkeys(cf.tolist()))
    per = []
    for m in np.flatnonzero(d >= 0):
        means = [P[m, cf == f].mean() for f in fams if f != rf[m]]
        if not means:
            raise TviError(f"own_minus_other: row {m} has no other-family column")
        per.append(P[m, d[m]] - float(np.mean(means)))
    per = _finite(per, "own_minus_other")
    if per.size == 0:
        raise TviError("own_minus_other: no row has an own column")
    return float(per.mean()), per


def twin_crossover(E, ri: int, rb: int, ci: int, cb: int) -> float:
    """X = E[i,i] + E[b,b] - E[i,b] - E[b,i] (rows ri, rb; own columns ci, cb)."""
    E = np.asarray(E, dtype=np.float64)
    x = E[ri, ci] + E[rb, cb] - E[ri, cb] - E[rb, ci]
    if not math.isfinite(float(x)):
        raise TviError("twin_crossover: non-finite")
    return float(x)


def half_crossover(hi123, hi4567, hb123, hb4567, X) -> float:
    """Twin testability: r(Hi123,Hi4567) + r(Hb123,Hb4567) - r(Hi123,Hb4567) - r(Hb123,Hi4567), r =
    partial_spearman with the given covariates (instruct-twin X0 and the full span of the cell's pool)."""
    return (partial_spearman(hi123, hi4567, X) + partial_spearman(hb123, hb4567, X)
            - partial_spearman(hi123, hb4567, X) - partial_spearman(hb123, hi4567, X))


# ------------------------------------------------------------------------------------------ permutations

def within_kind_perms(g, n_perm: int, n: int = C.NB) -> np.ndarray:
    """(n_perm, n) int16: a fresh g.permutation(12) per kind block, blocks in order."""
    blocks = C.kind_blocks(n)
    out = np.empty((n_perm, n), dtype=np.int16)
    for p in range(n_perm):
        for blk in blocks:
            out[p, blk[0]:blk[0] + C.GROUP] = blk[0] + g.permutation(C.GROUP)
    return out


def uniform_perms(g, n_perm: int, n: int) -> np.ndarray:
    """(n_perm, n) int16: g.permutation(n) per row."""
    out = np.empty((n_perm, n), dtype=np.int16)
    for p in range(n_perm):
        out[p] = g.permutation(n)
    return out


def _check_groups(groups, n):
    flat = [int(i) for gr in groups for i in gr]
    if len(set(flat)) != len(flat) or any(i < 0 for i in flat):
        raise TviError("within-family groups overlap or hold a negative index")
    if n is None:
        n = max(flat) + 1 if flat else 0
    if flat and max(flat) >= n:
        raise TviError("within-family group index out of range")
    return n


def within_family_perms(groups, n: int | None = None):
    """Iterator over every permutation that only moves indices inside their own group (identity at index 0).
    perm[j] = index placed at position j; indices in no group stay fixed."""
    n = _check_groups(groups, n)
    groups = [list(map(int, gr)) for gr in groups]
    for combo in itertools.product(*[itertools.permutations(gr) for gr in groups]):
        perm = np.arange(n, dtype=np.int64)
        for gr, pg in zip(groups, combo):
            perm[gr] = pg
        yield perm


def within_family_count(groups) -> int:
    return int(np.prod([math.factorial(len(gr)) for gr in groups], dtype=object)) if groups else 1


def within_family_perm_array(groups, n: int | None = None) -> np.ndarray:
    n = _check_groups(groups, n)
    cnt = within_family_count(groups)
    out = np.empty((cnt, n), dtype=np.int16)
    for i, p in enumerate(within_family_perms(groups, n)):
        out[i] = p
    return out


def family_groups(col_fam) -> list:
    """Column index groups of families holding at least two columns, in order of appearance."""
    cf = list(col_fam)
    fams = list(dict.fromkeys(cf))
    return [[j for j, f in enumerate(cf) if f == fam] for fam in fams if cf.count(fam) >= 2]

G2_MIN_FAMILIES = 8         # G2 is untestable with fewer text families (ruling A2)


def sign_patterns(F: int) -> np.ndarray:
    """(2^F, F) float: every sign pattern in {+1,-1}^F, the identity (all +1) at index 0."""
    if not 1 <= F <= 20:
        raise TviError(f"sign_patterns: F = {F}")
    bits = (np.arange(1 << F)[:, None] >> np.arange(F)[None, :]) & 1
    return 1.0 - 2.0 * bits


def family_means(E, diag, row_fam) -> tuple:
    """A_F = mean of E[m, own(m)] over the text rows m of family F with an own column (families in order of
    appearance). Returns (family names, A_F array)."""
    E = np.asarray(E, dtype=np.float64)
    d = _diag(diag, E.shape[0])
    rf = list(row_fam)
    fams, vals = [], []
    for f in dict.fromkeys(rf):
        ms = [m for m in range(d.size) if rf[m] == f and d[m] >= 0]
        if ms:
            v = _finite([E[m, d[m]] for m in ms], f"family_means {f}")
            fams.append(f)
            vals.append(float(v.mean()))
    return fams, np.asarray(vals, dtype=np.float64)


def signflip_G2(E, diag, row_fam, min_families: int = G2_MIN_FAMILIES) -> dict:
    """G2 sign-flip test over text families (ruling A2). T = unweighted mean of A_F over the F families with a
    computable A_F; p = #{s in {+1,-1}^F : mean_F(s_F A_F) >= T - 1e-12} / 2^F by full enumeration (identity
    counted). testable iff F >= min_families. The pooled A (mean over rows) is reported beside it."""
    fams, A_F = family_means(E, diag, row_fam)
    F = int(A_F.size)
    out = {"families": fams, "A_F": A_F, "F": F, "min_families": int(min_families),
           "A_pooled": stat_A(E, diag) if F else None}
    if F == 0:
        out.update(T=None, p=None, n_patterns=0, testable=False, reason="no text family has an own cell")
        return out
    T = float(A_F.mean())
    null = sign_patterns(F) @ A_F / F
    out.update(T=T, p=float(np.count_nonzero(null >= T - TIE_EPS)) / float(null.size), n_patterns=int(null.size),
               testable=bool(F >= min_families),
               reason=None if F >= min_families else f"{F} text families with an own cell, fewer than "
                                                     f"{min_families}: G2 untestable")
    return out


def enum_B_null(E, diag, row_fam, col_fam, perms) -> np.ndarray:
    """B of E[:, perm] for every row of perms (within-family relabels), without forming the relabelled
    matrices: with the own column inside its family block, mean sibling E = (block sum - own) / (n_f - 1), so B
    depends on perm[own(m)] only."""
    E = np.asarray(E, dtype=np.float64)
    d = _diag(diag, E.shape[0])
    Sm = _sibling_mask(d, row_fam, col_fam)
    rows = np.flatnonzero((d >= 0) & Sm.any(1))
    if rows.size == 0:
        raise TviError("enum_B_null: no row has a sibling column")
    cf = np.asarray(col_fam, dtype=object)
    rf = np.asarray(row_fam, dtype=object)
    blk = np.array([float(E[m, cf == rf[m]].sum()) for m in rows])
    nf = np.array([float((cf == rf[m]).sum()) for m in rows])
    pp = np.asarray(perms, dtype=np.int64)
    own = E[rows[None, :], pp[:, d[rows]]]                                  # (N,R)
    return (own * (1.0 + 1.0 / (nf - 1.0))[None] - (blk / (nf - 1.0))[None]).mean(1)


def enum_test_B(E, diag, row_fam, col_fam, groups=None) -> dict:
    """G3 exact test on E from R (ruling A3): every within-family relabelling of the columns of E (identity
    included), B recomputed; no refits (R does not depend on the relabelling). p_exact = #(null >= obs)/N."""
    E = np.asarray(E, dtype=np.float64)
    d = _diag(diag, E.shape[0])
    if groups is None:
        groups = family_groups(col_fam)
    perms = within_family_perm_array(groups, E.shape[1])
    obs = stat_B(E, d, row_fam, col_fam)
    null = enum_B_null(E, d, row_fam, col_fam, perms)
    if abs(null[0] - obs) > 1e-12:
        raise TviError(f"enum_test_B: identity relabel gives {null[0]!r}, B is {obs!r}")
    return {"obs": obs, "null": null, "p_exact": exact_p(obs, null), "n_perm": int(null.size)}


# ------------------------------------------------------------------------------------------ bootstraps

def word_bootstrap(g, n_boot: int, n: int = C.NB, kinds: bool = True) -> np.ndarray:
    """(n_boot, n) int16 word resamples. kinds: one call g.integers(0, 12, (n_boot, n)) plus each position's
    block start (within kind blocks); else one call g.integers(0, n, (n_boot, n))."""
    if kinds:
        off = (np.arange(n) // C.GROUP) * C.GROUP
        if n % C.GROUP:
            raise TviError("word_bootstrap: n is not a multiple of 12")
        return (g.integers(0, C.GROUP, size=(n_boot, n)) + off[None, :]).astype(np.int16)
    return g.integers(0, n, size=(n_boot, n)).astype(np.int16)


_TRIU: dict = {}


def kept_lookup(pairs, mask, n: int | None = None) -> np.ndarray:
    """(n,n) int64: index into the kept cells of cell (i,j) (both orders), -1 elsewhere."""
    pairs = np.asarray(pairs, dtype=np.int64)
    mask = np.asarray(mask, dtype=bool)
    n = int(pairs.max()) + 1 if n is None else n
    lut = np.full((n, n), -1, dtype=np.int64)
    kp = pairs[mask]
    idx = np.arange(kp.shape[0])
    lut[kp[:, 0], kp[:, 1]] = idx
    lut[kp[:, 1], kp[:, 0]] = idx
    return lut


def boot_cells(widx, pairs, mask, kinds: bool, lut=None) -> np.ndarray:
    """Indices into the kept cells for one word resample: all position pairs p<q, same kind if kinds, words
    differ, mapped to (min, max), kept cells only, with repetition. lut from kept_lookup may be passed."""
    w = np.asarray(widx, dtype=np.int64)
    n = w.size
    if n not in _TRIU:
        _TRIU[n] = np.triu_indices(n, 1)
    iu, ju = _TRIU[n]
    if lut is None:
        lut = kept_lookup(pairs, mask, max(int(np.asarray(pairs).max()) + 1, int(w.max()) + 1))
    a, b = w[iu], w[ju]
    ok = a != b
    if kinds:
        ok &= (a // C.GROUP) == (b // C.GROUP)
    a, b = a[ok], b[ok]
    idx = lut[np.minimum(a, b), np.maximum(a, b)]
    return idx[idx >= 0]


# ------------------------------------------------------------------------------------------ part E

def fold_masks(pairs, groups) -> tuple:
    """Per fold (a word group): train = cells touching no fold word, test = cells with both words in it."""
    pairs = np.asarray(pairs, dtype=np.int64)
    train, test = [], []
    for gr in groups:
        a = np.isin(pairs[:, 0], gr)
        b = np.isin(pairs[:, 1], gr)
        train.append(~(a | b))
        test.append(a & b)
    return train, test


def crossfit_r2(y, blocks, train, test) -> list:
    """Cumulative cross-fitted R2 per block order: OLS on [1, blocks[:b]] fitted on each fold's train cells,
    pooled over folds as 1 - SSE/SST on the test cells about the training mean. Negative values kept."""
    y = _finite(y, "crossfit y")
    k = y.size
    mats = [np.ones((k, 1))]
    widths = []
    for i, bl in enumerate(blocks):
        bl = _finite(bl, f"crossfit block {i}")
        if bl.ndim == 1:
            bl = bl[:, None]
        if bl.shape[0] != k:
            raise TviError(f"crossfit block {i} has {bl.shape[0]} rows, expected {k}")
        mats.append(bl)
        widths.append(bl.shape[1])
    X = np.concatenate(mats, axis=1)
    ends = 1 + np.cumsum(widths)
    if len(train) != len(test) or not train:
        raise TviError("crossfit: train and test lists differ or are empty")
    sse = np.zeros(len(blocks))
    sstot = 0.0
    for f, (tr, te) in enumerate(zip(train, test)):
        tr, te = np.asarray(tr, dtype=bool), np.asarray(te, dtype=bool)
        if tr.sum() < 2 or te.sum() < 1:
            raise TviError(f"crossfit: fold {f} has {int(tr.sum())} train and {int(te.sum())} test cells")
        Xt, yt = X[tr], y[tr]
        XtX, Xty = Xt.T @ Xt, Xt.T @ yt
        Xe, ye = X[te], y[te]
        sstot += float(((ye - yt.mean()) ** 2).sum())
        for b, q in enumerate(ends):
            beta, *_ = np.linalg.lstsq(XtX[:q, :q], Xty[:q], rcond=1e-12)
            sse[b] += float(((ye - Xe[:, :q] @ beta) ** 2).sum())
    if sstot == 0.0:
        raise TviError("crossfit: zero test variance")
    return [float(1.0 - s / sstot) for s in sse]


def shares(r2, rho_t: float) -> dict:
    """Part E shares from cumulative R2 of (X0, +S, +F, +O) and the text reliability rho_t."""
    r2 = _finite(r2, "shares r2")
    if r2.shape != (4,):
        raise TviError("shares: need 4 cumulative R2 values")
    rho_t = float(rho_t)
    if not (rho_t > 0):
        raise TviError(f"shares: rho_t {rho_t} not positive")
    out = {"nuisance": r2[0], "shared": r2[1] - r2[0], "family": r2[2] - r2[1], "own": r2[3] - r2[2],
           "text_specific": rho_t - r2[3], "noise": 1.0 - rho_t, "own_raw_r2": r2[3] - r2[2]}
    out = {k: float(v) for k, v in out.items()}
    for k in ("nuisance", "shared", "family", "own", "text_specific"):
        out[k + "_norm"] = out[k] / rho_t
    return out


# ------------------------------------------------------------------------------------------ part A, C helpers

def join_metrics(pi, kinds: bool = True) -> dict:
    """pi[i] = hidden anchor found for text anchor i. kinds: kind accuracy, right-kind count, accuracy given
    the right kind; always exact top-1."""
    pi = np.asarray(pi, dtype=np.int64)
    i = np.arange(pi.size)
    out = {"exact": float((pi == i).mean())}
    if kinds:
        rk = (pi // C.GROUP) == (i // C.GROUP)
        out["kind_acc"] = float(rk.mean())
        out["n_right_kind"] = int(rk.sum())
        out["acc_given_kind"] = float((pi[rk] == i[rk]).mean()) if rk.any() else float("nan")
    return out


def null_metric(pi, sigmas, metric: str) -> np.ndarray:
    """Null values of a join metric for pi_null = sigma[pi], one per row of sigmas.
    metric: 'acc_given_kind' (J, N) or 'exact' (R)."""
    pi = np.asarray(pi, dtype=np.int64)
    pn = np.asarray(sigmas, dtype=np.int64)[:, pi]
    i = np.arange(pi.size)[None, :]
    hit = pn == i
    if metric == "exact":
        return hit.mean(1)
    if metric == "acc_given_kind":
        rk = (pn // C.GROUP) == (i // C.GROUP)
        cnt = rk.sum(1)
        if np.any(cnt == 0):
            raise TviError("null_metric: a null dictionary has no right-kind anchor")
        return (hit & rk).sum(1) / cnt
    raise TviError(f"null_metric: unknown metric {metric!r}")


def matched_index(l: int, L_k: int, L_j: int) -> int:
    """int(floor(l / L_k * L_j + 0.5)) clipped to 1..L_j-1."""
    v = int(math.floor(l / L_k * L_j + 0.5))
    return min(max(v, 1), L_j - 1)


def peak_index(curve, first_index: int = 1) -> int:
    """Hidden index of the maximum of a curve over indices first_index.., ties to the lower index."""
    c = _finite(curve, "peak_index")
    return int(np.argmax(c)) + first_index


# ------------------------------------------------------------------------------------------ selftest

def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise TviError(f"selftest: {msg}")


def _made_up_P(g, rows, cols, quality: float, diag_eff: float, noise: float, fam_eff: float = 0.0,
               instr: float = 0.0):
    """Fit matrix rows = text keys, cols = hidden keys: mu + r + c + quality q_m q_k + instr i_m i_k + family
    + diag + noise. q is one quality per model, shared by its row and column (a free shared trait)."""
    q = {k: g.standard_normal() for k in C.KEYS}
    rr = g.standard_normal(len(rows)) * 0.05
    cc = g.standard_normal(len(cols)) * 0.05
    P = 0.2 + rr[:, None] + cc[None, :] + noise * g.standard_normal((len(rows), len(cols)))
    P += quality * np.outer([q[k] for k in rows], [q[k] for k in cols])
    P += instr * np.outer([C.BY_KEY[k].instruct for k in rows], [C.BY_KEY[k].instruct for k in cols])
    for i, m in enumerate(rows):
        for j, k in enumerate(cols):
            if C.FAMILY_OF[m] == C.FAMILY_OF[k]:
                P[i, j] += fam_eff
            if m == k:
                P[i, j] += diag_eff
    return P


def _layout(rows=None):
    rows = list(C.TEXT_KEYS) if rows is None else list(rows)
    cols = list(C.KEYS)
    rfam = [C.FAMILY_OF[m] for m in rows]
    cfam = [C.FAMILY_OF[k] for k in cols]
    diag = np.array([cols.index(m) if m in cols else -1 for m in rows])
    ir, sr = covariates(rows)
    ic, sc = covariates(cols)
    return rows, cols, rfam, cfam, diag, ir, ic, sr, sc


def selftest() -> int:
    print("tvi_stats selftest (CPU, made-up data only)")
    t_all = time.perf_counter()
    g = np.random.default_rng([C.SMOKE_SEED, 77])

    # basics
    _check(np.allclose(rank([3, 1, 1, 2]), [4, 1.5, 1.5, 3]), "rank ties")
    x, y = g.standard_normal(200), g.standard_normal(200)
    _check(abs(spearman(x, y) - sst.spearmanr(x, y)[0]) < 1e-12, "spearman vs scipy")
    _check(abs(spearman_brown(0.5) - 2 / 3) < 1e-15, "spearman_brown")
    _check(spearman_brown(0.0) == 0.0 and spearman_brown(-0.3) == 0.0 and spearman_brown(-1.0) == 0.0,
           "spearman_brown of r <= 0 is 0.0")
    _check([ceil23(n) for n in (0, 1, 2, 3, 9, 10, 11, 19)] == [0, 1, 2, 2, 6, 7, 8, 13], "ceil23")
    _check(perm_p(1.0, [0.0, 1.0, 2.0, 0.5]) == 3 / 5 and exact_p(1.0, [1.0, 0.0]) == 0.5, "perm_p")
    _check(trigram_dist("cat", "cat") == 0.0 and trigram_dist("ab", "xy") == 1.0, "trigram_dist")
    _check(matched_index(15, 24, 48) == 30 and matched_index(47, 48, 16) == 15 and matched_index(1, 48, 12) == 1,
           "matched_index")
    print("basics ok (rank, spearman, spearman_brown incl. r <= 0 -> 0.0, ceil23, perm_p, exact_p, trigram, "
          "matched_index)")

    # Q2 transforms
    wk, ap = C.within_kind_pairs(96), C.all_pairs(96)
    raw = g.standard_normal(wk.shape[0])
    mask = g.random(wk.shape[0]) > 0.1
    q = q2_transform(raw, "N", mask, wk)
    kd = wk[mask, 0] // 12
    for k in np.unique(kd):
        _check(abs(q[kd == k].mean()) < 1e-12 and abs(q[kd == k].std() - 1) < 1e-12, "q2 within-kind z")
    rawR = g.standard_normal(ap.shape[0])
    mR = g.random(ap.shape[0]) > 0.05
    qR = q2_transform(rawR, "R", mR, ap)
    _check(np.allclose(np.sort(qR), np.sort(sst.rankdata(qR))) and qR.size == mR.sum(), "q2 R ranks")
    Mfull = np.full((96, 96), np.nan)
    Mfull[ap[:, 0], ap[:, 1]] = rawR
    Mfull[ap[:, 1], ap[:, 0]] = rawR
    Dc = _double_centre(Mfull)
    rm = np.nanmean(Mfull, axis=1)
    want = Mfull[3, 7] - rm[3] - rm[7] + np.nanmean(Mfull)
    _check(abs(Dc[3, 7] - want) < 1e-12 and np.isnan(Dc[5, 5]), "double centring formula")
    _check(abs(spearman(q2_transform(rawR, "R", np.ones_like(mR), ap), Dc[ap[:, 0], ap[:, 1]]) - 1) < 1e-12,
           "R transform is not the rank of the double-centred cells")
    print(f"q2_transform ok (N: {q.size} cells z-scored per kind; R: {qR.size} cells double-centred, ranked)")

    # partial Spearman with consensus components
    k = 528
    Sx = g.standard_normal((k, 3))
    X0 = g.standard_normal((k, 5))
    Hc = np.stack([Sx @ g.standard_normal(3) + 0.3 * g.standard_normal(k) for _ in range(10)])
    pcs = consensus_pcs(Hc, 3)
    Xc = np.column_stack([X0, pcs])
    t0 = Sx @ np.array([1.0, 0.7, 0.5]) + 0.2 * X0[:, 0] + 0.5 * g.standard_normal(k)
    h0 = Sx @ np.array([0.9, 0.8, 0.4]) + 0.5 * g.standard_normal(k)
    own = g.standard_normal(k)
    r_null = partial_spearman(t0, h0, Xc)
    r_own = partial_spearman(t0 + 0.6 * own, h0 + 0.6 * own, Xc)
    _check(abs(r_null) < 0.12 and spearman(t0, h0) > 0.5, f"partial null {r_null:.3f}")
    _check(r_own > 0.25, f"partial own {r_own:.3f}")
    T = np.stack([t0, t0 + 0.6 * own, g.standard_normal(k)])
    Hh = np.stack([h0, h0 + 0.6 * own, g.standard_normal(k)])
    Xs = np.stack([Xc, Xc, np.column_stack([X0, np.ones(k), X0[:, :2]])])   # constant and repeated columns
    pb = partial_spearman_batch(T, Hh, Xs)
    ps = [partial_spearman(T[i], Hh[i], Xs[i]) for i in range(3)]
    _check(np.abs(pb - ps).max() < 1e-9, f"batched partial differs {np.abs(pb - ps).max():.2e}")
    print(f"partial_spearman ok: raw {spearman(t0, h0):.3f}, shared-only partial {r_null:.3f}, "
          f"planted own {r_own:.3f}; batch = single (max diff {np.abs(pb - ps).max():.1e})")

    # the cell statistic: fast path against the slow reference on random cells (ruling C4)
    gp_ = np.random.default_rng([C.SMOKE_SEED, 75])
    keys20, rows19 = list(C.KEYS), list(C.TEXT_KEYS)
    worst, n_cells, t_fast = 0.0, 0, 0.0
    for kk, n_rep in ((528, 3), (4560, 2)):
        Hh20 = gp_.standard_normal((20, kk))
        Hh20[1] = 0.9 * Hh20[0] + 0.3 * gp_.standard_normal(kk)          # a near-twin pair of hidden vectors
        Tt = gp_.standard_normal((19, kk)) + 0.3 * Hh20[:19]
        Xx = gp_.standard_normal((19, kk, 5))
        Xx[:, :, 3] = (Xx[:, :, 3] > 1.5).astype(float)
        posk = {k_: j for j, k_ in enumerate(keys20)}
        cells_ = [(i, j, i, k_, tuple(c_ for c_ in keys20 if C.FAMILY_OF[c_] != C.FAMILY_OF[k_]), 0)
                  for i in range(19) for j, k_ in enumerate(keys20)]
        sp = build_pool_spec((19, 20), cells_, lambda k_, H_=Hh20, p_=posk: H_[p_[k_]])
        _check(len(sp["pool_block"]) == len(set(C.FAMILY_OF.values())), "one pool per hidden family")
        for rep_ in range(n_rep):
            ixr = None if rep_ == 0 else gp_.integers(0, kk, kk)
            t1 = time.perf_counter()
            Pf_ = pool_partial(Tt, Xx, sp, ixr)
            t_fast += time.perf_counter() - t1
            sel = gp_.choice(380, 60, replace=False)
            Pr_ = pool_partial_ref(Tt, Xx, sp, ixr, cells=sel)
            worst = max(worst, float(np.abs(Pf_.ravel()[sel] - Pr_.ravel()[sel]).max()))
            n_cells += sel.size
        cells_pp = [(i, j, m_, h_, pl, pl) for (i, j, m_, h_, pl, b_) in cells_]   # one block per pool
        sp2 = build_pool_spec((19, 20), cells_pp, lambda k_, H_=Hh20, p_=posk: H_[p_[k_]])
        ixr = gp_.integers(0, kk, kk)
        d_blk = float(np.abs(pool_partial(Tt, Xx, sp2, ixr) - pool_partial(Tt, Xx, sp, ixr)).max())
        d_sub = float(np.abs(pool_partial(Tt[[2, 9]], Xx[[2, 9]], spec_rows(sp, [2, 9]), ixr)
                             - pool_partial(Tt, Xx, sp, ixr)[[2, 9]]).max())
        _check(d_blk < 1e-12 and d_sub < 1e-12, f"block layout or row subset changed the statistic ({d_blk:.1e}, "
               f"{d_sub:.1e})")
    _check(n_cells >= 200 and worst < 1e-10, f"pool_partial differs from pool_partial_ref by {worst:.2e} on "
           f"{n_cells} cells")
    print(f"pool_partial ok: fast path = slow reference (partial_spearman with all consensus components) on "
          f"{n_cells} random cells of 528 and 4560 cells, observed and resampled (max diff {worst:.1e}); one pool "
          f"per hidden family; block layout and row subsets agree ({t_fast:.2f} s for the fast calls)")

    # residual model R3 on the real layout
    rows, cols, rfam, cfam, diag, ir, ic, sr, sc = _layout()
    W = offfamily_mask(rfam, cfam)
    M, K = len(rows), len(cols)
    a_m = np.sqrt(g.uniform(0.3, 0.9, M))
    mu0, r0, c0 = 0.3, 0.1 * g.standard_normal(M), 0.1 * g.standard_normal(K)
    gam0 = 0.05 * g.standard_normal(K)
    Pex = (mu0 + r0[:, None] + c0[None, :] + 0.02 * np.outer(ir, ic) - 0.03 * np.outer(sr, sc)
           - 0.01 * np.abs(sr[:, None] - sc[None, :]) + np.outer(a_m - a_m.mean(), gam0))
    fx = resid_R(Pex, W, ir, ic, sr, sc, a_m)
    _check(np.abs(fx["E"]).max() < 1e-10 and abs(fx["delta_I"] - 0.02) < 1e-10 and abs(fx["delta_S"] + 0.03) < 1e-10
           and abs(fx["delta_N"] - 0.01) < 1e-10 and abs(fx["theta_T"]) < 1e-8 and "U" in fx["zero_variance"],
           f"R3 exact recovery (max |E| {np.abs(fx['E']).max():.2e}, delta_I {fx['delta_I']}, delta_N "
           f"{fx['delta_N']}, theta {fx['theta_T']})")
    gdev = gam0 - fx["gamma_A"]
    _check(float(gdev.max() - gdev.min()) < 1e-8, "gamma_A not recovered up to its one free shift")
    Pfam = Pex.copy()
    Pfam[~W] += g.standard_normal(int((~W).sum()))
    ff = resid_R(Pfam, W, ir, ic, sr, sc, a_m)
    _check(np.abs(ff["fit"] - fx["fit"]).max() < 1e-10, "family and own cells moved the R3 fit")
    # the attenuation fan: P = rho a_m b_k with a, b tied per model -> own cells rise; zT takes the fan
    qv = {kk: g.standard_normal() for kk in C.KEYS}
    a_r = 1 + 0.4 * np.array([qv[m] for m in rows])
    a_c = 1 + 0.4 * np.array([qv[kk] for kk in cols])
    Pfan = 0.2 * np.outer(a_r, a_c)
    ffan = resid_R(Pfan, W, ir, ic, sr, sc)
    rr_, cc_ = np.nonzero(W)
    a_add, *_ = np.linalg.lstsq(_r_dummies(rr_, cc_, M, K), Pfan[rr_, cc_], rcond=None)
    E_add = Pfan - (a_add[0] + a_add[1:1 + M][:, None] + a_add[1 + M:][None, :])
    own_add = float(E_add[np.arange(M), diag].mean())
    own_fan = float(ffan["E"][np.arange(M), diag].mean())
    _check(own_add > 0 and abs(own_fan) < 0.05 * own_add,
           f"fan not taken (own mean E {own_fan:.2e}, additive only {own_add:.2e}, theta {ffan['theta_T']:.3f})")
    # a fan on the measured reliability with free hidden loadings, on top of independent main effects: zA
    Pa = 0.2 + r0[:, None] + c0[None, :] + 0.2 * np.outer(a_m - a_m.mean(), 0.5 + 0.3 * g.standard_normal(K))
    fa_ = resid_R(Pa, W, ir, ic, sr, sc, a_m)
    _check(np.abs(fa_["E"]).max() < 1e-10, f"zA does not take a reliability fan ({np.abs(fa_['E']).max():.1e})")
    # zero variance of zI on W, and no reliability (a None): coefficient 0 and named
    fz = resid_R(Pex, W, np.ones(M), np.ones(K), sr, sc)
    _check(fz["delta_I"] == 0.0 and "I" in fz["zero_variance"] and "A0" in fz["zero_variance"],
           "zI or zA without variance is not set to 0")
    # batch equals single on many made-up matrices (fan, instruct, size, noise), with and without a
    gb = np.random.default_rng([C.SMOKE_SEED, 76])
    Pb = np.stack([_made_up_P(gb, rows, cols, 0.1 * (i % 3), 0.02 * (i % 2), 0.02, 0.01 * (i % 4), 0.02)
                   for i in range(40)])
    Pb[:5] = 0.2 * np.outer(a_r, a_c)[None] + 0.01 * gb.standard_normal((5, M, K))
    dev, dth = 0.0, 0.0
    for av in (a_m, None):
        fb = resid_R_batch(Pb, W, ir, ic, sr, sc, av)
        for i in range(Pb.shape[0]):
            fs_ = resid_R(Pb[i], W, ir, ic, sr, sc, av)
            dev = max(dev, float(np.abs(fb["E"][i] - fs_["E"]).max()))
            dth = max(dth, abs(fb["theta_U"][i] - fs_["theta_U"]))
    _check(dev < 1e-10, f"resid_R_batch differs from resid_R by {dev:.2e}")
    # brute force: a direct lstsq of the full design, steps (1)-(6), the SVD, then (1)-(7)
    fs_ = resid_R(Pb[7], W, ir, ic, sr, sc, a_m)
    acm = a_m - a_m.mean()
    XA = np.zeros((rr_.size, K))
    XA[np.arange(rr_.size), cc_] = acm[rr_]
    zt = np.outer(fs_["additive"]["r"], fs_["additive"]["c"])
    Xd = np.column_stack([np.ones(rr_.size), np.eye(M)[rr_], np.eye(K)[cc_], zt[rr_, cc_],
                          np.outer(ir, ic)[rr_, cc_], np.outer(sr, sc)[rr_, cc_],
                          -np.abs(sr[:, None] - sc[None, :])[rr_, cc_], XA])
    bd, *_ = np.linalg.lstsq(Xd, Pb[7][rr_, cc_], rcond=None)
    Zd = np.zeros((M, K))
    Zd[rr_, cc_] = Pb[7][rr_, cc_] - Xd @ bd
    Ud, _, Vd = np.linalg.svd(Zd)
    Xd7 = np.column_stack([Xd, np.outer(Ud[:, 0], Vd[0])[rr_, cc_]])
    bd7, *_ = np.linalg.lstsq(Xd7, Pb[7][rr_, cc_], rcond=None)
    _check(abs(bd7[1 + M + K] - fs_["theta_T"]) < 1e-10 and abs(bd7[-1] - fs_["theta_U"]) < 1e-10
           and abs(bd7[1 + M + K + 3] - fs_["delta_N"]) < 1e-10, "R3 coefficients differ from a direct least squares")
    print(f"resid_R (R3) ok: additive + instruct + size + nearness + reliability slopes recovered exactly on "
          f"{int(W.sum())} off-family cells (max |E| {np.abs(fx['E']).max():.1e}, rank {fx['rank']} of "
          f"{fx['full_rank']}); own and family cells never enter the fit; tied fan taken (own-cell mean E "
          f"{own_fan:.1e}, additive fit alone {own_add:.1e}); zI and zA without variance -> 0; batch = single on "
          f"{Pb.shape[0]} matrices with and without a (E {dev:.1e}, theta_U {dth:.1e}); brute force agrees")

    # sign-flip G2
    _check(np.array_equal(sign_patterns(3)[0], np.ones(3)) and sign_patterns(3).shape == (8, 3), "sign_patterns")
    A8 = np.full(8, 0.01)
    E8 = np.zeros((8, 8))
    E8[np.arange(8), np.arange(8)] = A8
    sg8 = signflip_G2(E8, np.arange(8), [f"f{i}" for i in range(8)])
    _check(sg8["F"] == 8 and abs(sg8["p"] - 1 / 256) < 1e-15 and sg8["testable"], f"sign flip p {sg8['p']}")
    sg7 = signflip_G2(E8[:7, :7], np.arange(7), [f"f{i}" for i in range(7)])
    _check(not sg7["testable"] and sg7["reason"], "F < 8 not untestable")
    Ebr = g.standard_normal((M, K)) * 0.02
    sg = signflip_G2(Ebr, diag, rfam)
    brute = 0
    for sgn in itertools.product((1.0, -1.0), repeat=sg["F"]):
        brute += float(np.mean(np.array(sgn) * sg["A_F"])) >= sg["T"] - 1e-12
    _check(sg["F"] == len(set(rfam)) and abs(sg["p"] - brute / 2 ** sg["F"]) < 1e-15,
           f"sign flip p {sg['p']} vs brute {brute / 2 ** sg['F']}")
    fm = dict(zip(*family_means(Ebr, diag, rfam)))
    _check(abs(fm["qwen2.5"] - np.mean([Ebr[i, diag[i]] for i in range(M) if rfam[i] == "qwen2.5"])) < 1e-15,
           "family mean A_F")
    print(f"signflip_G2 ok: F = {sg['F']} text families, {sg['n_patterns']} patterns, p equals brute force; "
          f"8 equal positive families give p = 1/256; F = 7 is untestable")

    # exact counts for the enumeration, and B without refits
    groups = family_groups(cfam)
    _check(sorted(len(gr) for gr in groups) == [2, 4, 6], f"family groups {groups}")
    arr = within_family_perm_array(groups, len(cols))
    _check(arr.shape == (34560, 20) == (within_family_count(groups), len(cols)), f"enumeration count {arr.shape}")
    _check(np.unique(arr, axis=0).shape[0] == 34560, "enumeration not distinct")
    _check(np.array_equal(arr[0], np.arange(20)), "identity not at index 0")
    cf = np.array(cfam, dtype=object)
    _check(all((cf[arr[:, j]] == cf[j]).all() for j in range(20)), "a permutation crosses families")
    _check(within_family_perm_array([[0, 1, 2], [4, 5]], 6).shape == (12, 6), "small enumeration count")
    it_list = list(within_family_perms([[0, 1, 2], [4, 5]], 6))
    _check(np.array_equal(np.stack(it_list), within_family_perm_array([[0, 1, 2], [4, 5]], 6)), "iterator vs array")
    Ee = resid_R(_made_up_P(np.random.default_rng([C.SMOKE_SEED, 80]), rows, cols, 0.1, 0.0, 0.02), W,
                 ir, ic, sr, sc)["E"]
    Smask = _sibling_mask(diag, rfam, cfam)
    fast = enum_B_null(Ee, diag, rfam, cfam, arr)
    slow = np.concatenate([_stat_B_batch(np.ascontiguousarray(Ee[:, arr[s:s + 3000].astype(np.int64)]
                                                              .transpose(1, 0, 2)), diag, Smask)
                           for s in range(0, arr.shape[0], 3000)])
    dB = float(np.abs(fast - slow).max())
    _check(dB < 1e-12, f"B without relabelled matrices differs from the relabelled B ({dB:.2e})")
    eb = enum_test_B(Ee, diag, rfam, cfam)
    _check(abs(eb["obs"] - stat_B(Ee, diag, rfam, cfam)) < 1e-15 and eb["n_perm"] == 34560, "enum_test_B")
    print(f"enumeration ok: 6!*4!*2! = {arr.shape[0]} distinct within-family relabels, identity at index 0; B from "
          f"the own column alone equals B of the relabelled E on all of them (max diff {dB:.1e})")

    # small made-up cards on the real layout: null, instruct axis, planted own
    n_draws = 40
    cnt = {"null": [0, 0], "instr": [0, 0], "own": [0, 0]}
    t0s = time.perf_counter()
    for dr in range(n_draws):
        for name, kw in (("null", {}), ("instr", {"instr": 0.02}), ("own", {"diag_eff": 0.05})):
            gd = np.random.default_rng([C.SMOKE_SEED, 78, dr, len(name)])
            P0 = _made_up_P(gd, rows, cols, 0.0, kw.get("diag_eff", 0.0), 0.02, 0.0, kw.get("instr", 0.0))
            E0 = resid_R(P0, W, ir, ic, sr, sc)["E"]
            cnt[name][0] += signflip_G2(E0, diag, rfam)["p"] <= 0.005
            cnt[name][1] += enum_test_B(E0, diag, rfam, cfam)["p_exact"] <= 0.025
    t_cards = time.perf_counter() - t0s
    print(f"made-up cards ({n_draws} draws each, test parts only): sign-flip G2 p <= 0.005 / exact G3 p <= 0.025: "
          f"null {cnt['null']}, instruct axis 0.02 {cnt['instr']}, planted own 0.05 {cnt['own']} ({t_cards:.1f} s)")
    _check(cnt["null"][0] <= 2 and cnt["instr"][0] <= 2, "sign-flip G2 passes too often on null cards")
    _check(cnt["own"][0] >= n_draws * 3 // 4 and cnt["own"][1] >= n_draws * 3 // 4, "planted own 0.05 missed")

    # nulls for part A
    gk = np.random.default_rng([C.SMOKE_SEED, 81])
    t1 = time.perf_counter()
    sig = within_kind_perms(gk, 10000, 96)
    t_wk = time.perf_counter() - t1
    _check(all((np.sort(sig[:, b:b + 12], 1) == np.arange(b, b + 12)).all() for b in range(0, 96, 12)),
           "within-kind permutation leaves its block")
    pi_found = np.arange(96)
    nk = null_metric(pi_found, sig, "acc_given_kind")
    sig_u = uniform_perms(gk, 10000, 96)
    nu = null_metric(pi_found, sig_u, "exact")
    _check(abs(nk.mean() - 1 / 12) < 0.003 and abs(nu.mean() - 1 / 96) < 0.001, "null means off chance")
    jm = join_metrics(np.r_[np.arange(90), [91, 90, 92, 93, 94, 95]])
    _check(jm["n_right_kind"] == 96 and abs(jm["exact"] - 94 / 96) < 1e-12, "join_metrics")
    print(f"part A nulls ok: within-kind mean {nk.mean():.4f} (1/12 = {1/12:.4f}), 96-way mean {nu.mean():.4f} "
          f"(1/96 = {1/96:.4f}); 10,000 within-kind permutations in {t_wk:.2f} s")

    # bootstrap helpers
    m_all = np.ones(wk.shape[0], dtype=bool)
    lut = kept_lookup(wk, m_all, 96)
    ident = boot_cells(np.arange(96), wk, m_all, True, lut)
    _check(np.array_equal(np.sort(ident), np.arange(528)), "identity resample is not every cell once")
    wb = word_bootstrap(np.random.default_rng([C.SMOKE_SEED, 82]), 2000, 96, True)
    _check(np.all(wb // 12 == np.arange(96) // 12), "within-kind bootstrap leaves its block")
    cells = boot_cells(wb[0], wk, m_all, True, lut)
    w0 = wb[0].astype(np.int64)
    brute = 0
    for p in range(96):
        for qq in range(p + 1, 96):
            a, b = w0[p], w0[qq]
            if a != b and a // 12 == b // 12:
                brute += 1
    _check(cells.size == brute, f"boot_cells count {cells.size} vs brute {brute}")
    print(f"bootstrap helpers ok: identity gives all 528 cells once; resample 0 gives {cells.size} cells "
          f"(brute force {brute})")

    # cross-fitted R2 shares
    kN = wk.shape[0]
    X0e = g.standard_normal((kN, 5))
    Se = g.standard_normal((kN, 4))
    Fe = g.standard_normal((kN, 1))
    Oe = g.standard_normal((kN, 1))
    ye = X0e @ np.full(5, 0.2) + Se @ np.full(4, 0.5) + 0.4 * Fe[:, 0] + 0.8 * g.standard_normal(kN)
    tr, te = fold_masks(wk, C.kind_blocks(96))
    r2 = crossfit_r2(ye, [X0e, Se, Fe, Oe], tr, te)
    sh = shares(r2, 0.7)
    _check(r2[0] > 0 and r2[1] > r2[0] + 0.2 and r2[2] > r2[1] and abs(sh["own"]) < 0.02,
           f"crossfit shares {r2}")
    r2b = crossfit_r2(ye, [X0e, np.zeros((kN, 0)), Se], tr, te)
    _check(abs(r2b[0] - r2b[1]) < 1e-12, "empty block changed R2")
    print("crossfit_r2 ok: cumulative R2 " + ", ".join(f"{v:.3f}" for v in r2)
          + f"; own share {sh['own']:+.4f} (none planted); empty block leaves R2 unchanged")

    # timings at the design's counts
    print("timings at the design's counts:")
    P0 = _made_up_P(np.random.default_rng([C.SMOKE_SEED, 83]), rows, cols, 0.1, 0.0, 0.02, 0.0, 0.01)
    t1 = time.perf_counter()
    f0 = resid_R(P0, W, ir, ic, sr, sc, a_m)
    tR1 = time.perf_counter() - t1
    t1 = time.perf_counter()
    sg0 = signflip_G2(f0["E"], diag, rfam)
    tG2 = time.perf_counter() - t1
    t1 = time.perf_counter()
    rB = enum_test_B(f0["E"], diag, rfam, cfam)
    tB = time.perf_counter() - t1
    Pbb = P0[None] + 0.02 * np.random.default_rng([C.SMOKE_SEED, 84]).standard_normal((2000, M, K))
    t1 = time.perf_counter()
    resid_R_batch(Pbb, W, ir, ic, sr, sc, a_m)
    tRb = time.perf_counter() - t1
    print(f"  one R3 fit {tR1 * 1000:.1f} ms (rank {f0['rank']} of {f0['full_rank']}); G2 sign flip over {sg0['F']} "
          f"families ({sg0['n_patterns']} patterns) {tG2 * 1000:.1f} ms (p {sg0['p']:.4f}); G3 exact enumeration "
          f"of {rB['n_perm']} relabels {tB:.2f} s (p_exact {rB['p_exact']:.4f}); 2,000 bootstrap R3 refits {tRb:.2f} s")
    # 2,000 word bootstraps of one R-sized fit cell (4,560 cells, 8 covariates) through the batched partial
    gR = np.random.default_rng([C.SMOKE_SEED, 86])
    kR = ap.shape[0]
    tR, hR, XR = gR.standard_normal(kR), gR.standard_normal(kR), gR.standard_normal((kR, 8))
    lutR = kept_lookup(ap, np.ones(kR, dtype=bool), 96)
    t1 = time.perf_counter()
    wbR = word_bootstrap(gR, 2000, 96, False)
    vals = [partial_spearman(tR[ix], hR[ix], XR[ix])
            for ix in (boot_cells(wbR[i], ap, None, False, lutR) for i in range(2000))]
    tbR = time.perf_counter() - t1
    lo, hi = boot_bounds(vals)
    print(f"  2,000 word bootstraps of one R fit cell (resample + partial Spearman): {tbR:.1f} s "
          f"(95% interval {lo:+.3f}..{hi:+.3f})")
    t1 = time.perf_counter()
    gb2 = np.random.default_rng([C.SMOKE_SEED, 87])
    wbN = word_bootstrap(gb2, 2000, 96, True)
    for i in range(2000):
        ix = boot_cells(wbN[i], wk, m_all, True, lut)
        crossfit_r2(ye[ix], [X0e[ix], Se[ix], Fe[ix], Oe[ix]], [t_[ix] for t_ in tr], [t_[ix] for t_ in te])
    tE = time.perf_counter() - t1
    print(f"  2,000 word bootstraps of part E cross-fitted R2 on N (4 blocks, 8 folds): {tE:.1f} s")
    print(f"selftest PASS ({time.perf_counter() - t_all:.1f} s)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="tvi_stats: statistics of parts A, B, C, E")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if not a.selftest:
        ap.error("give --selftest (this module is imported by tvi_score and made_up_tvi)")
    try:
        return selftest()
    except TviError as e:
        print(f"FAIL: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
