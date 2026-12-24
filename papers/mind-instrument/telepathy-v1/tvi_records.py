"""Text against insides: text-arm outputs to records (numpy only, no model). Calibrated triplet margins,
directed and symmetric within-kind distances, expected ratings, the hybrid Q1 matrix with the sealed
imputation rule, Q2 cell vectors and halves, Spearman-Brown reliabilities of both channels, the G0T table
and the global Q2 cell set; writes OUT/records/. Usage: python tvi_records.py --out OUT (--smoke | --pilot
| --prereg PATH), or python tvi_records.py --selftest (CPU, made-up data). In sealed mode the text models are
those of tvi_sealed_table.json (18 or 19, ruling B4) and every record's label rules must equal the table's."""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

import tvi_common as C

# Sealed thresholds (design: record_construction, G0T; contract section 5 and rulings R9-R13).
MASS_MIN = 0.5            # valid prompt: label mass at least 0.5
G0T_MEDIAN_MASS = 0.5
G0T_VALID_RATE = 0.90
REL_MIN = {"J": 0.4, "N": 0.4, "S": 0.4, "R": 0.5}
WORD_VALID_MIN = 0.8      # a word under this valid rate has its cells set missing
Q1_IMPUTE_MAX = 0.10      # over this imputed fraction the record leaves Q1
COMMON_MIN_FRAC = 0.80    # global Q2 cell set must keep at least this share of cells
POS_MIN_VALID = 20        # a (form, block) group under this many valid prompts keeps position mean 0
T_FORMS = (C.FORM_CODE["T1"], C.FORM_CODE["T2"])
R_FORMS = (C.FORM_CODE["R1"], C.FORM_CODE["R2"])
C_FORMS = (C.FORM_CODE["C1"], C.FORM_CODE["C2"])
LOGIT_MEMBERS = ("lab", "logZ", "mass", "argmax_id", "argmax_is_label", "argmax_label", "suffix_len",
                 "ran_cached")


class Refused(C.TviError):
    """An output exists already; the script exits 2."""


# ------------------------------------------------------------------------------------------ statistics

def rank(x) -> np.ndarray:
    """Ranks 1..n, average ties (exact float equality)."""
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    starts = np.r_[0, np.flatnonzero(xs[1:] != xs[:-1]) + 1]
    ends = np.r_[starts[1:], n]
    avg = (starts + ends + 1) / 2.0
    out[order] = np.repeat(avg, ends - starts)
    return out


def _pearson(a, b) -> float:
    a = a - a.mean()
    b = b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else float("nan")


def spearman(x, y) -> float:
    return _pearson(rank(x), rank(y))


def spearman_brown(r: float) -> float:
    """2r / (1 + r) for r > 0; 0.0 for a half correlation r <= 0 (no reliability); NaN if r is not finite.
    Callers keep the raw r next to it."""
    if r is None or not np.isfinite(r):
        return float("nan")
    return float(2 * r / (1 + r)) if r > 0 else 0.0


def noise_ceiling(rho_t, rho_h) -> float:
    """sqrt(rho_t * rho_h); NaN unless both are finite and positive."""
    if rho_t is None or rho_h is None or not (np.isfinite(rho_t) and np.isfinite(rho_h)):
        return float("nan")
    return float(np.sqrt(rho_t * rho_h)) if rho_t > 0 and rho_h > 0 else float("nan")


def _zscore(v) -> np.ndarray:
    sd = v.std()
    return (v - v.mean()) / sd if sd > 0 else np.zeros_like(v)


def q2_transform(raw, set_name: str, mask, pairs) -> np.ndarray:
    """Contract tvi_stats.q2_transform, numpy only. J, N, S: ranks (average ties) within each kind, then
    z-scored within kind (ddof 0). R: symmetric matrix of kept cells, double-centred with nan-means over
    kept cells, cells read back in order, ranked. Returns the (mask.sum(),) vector."""
    raw = np.asarray(raw, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    pairs = np.asarray(pairs)
    if raw.shape != mask.shape or pairs.shape != (raw.size, 2):
        raise C.TviError("q2_transform: raw, mask and pairs disagree in shape")
    if not np.all(np.isfinite(raw[mask])):
        raise C.TviError("q2_transform: a kept cell is not finite")
    if C.has_kinds(set_name):
        kinds = pairs[mask, 0].astype(np.int64) // C.GROUP
        v = raw[mask]
        out = np.empty_like(v)
        for k in np.unique(kinds):
            sel = kinds == k
            out[sel] = _zscore(rank(v[sel]))
        return out
    n = int(pairs.max()) + 1
    M = np.full((n, n), np.nan)
    i, j = pairs[mask, 0], pairs[mask, 1]
    M[i, j] = raw[mask]
    M[j, i] = raw[mask]
    cnt = np.isfinite(M).sum(1)
    rows = np.where(cnt > 0, np.nansum(M, 1) / np.maximum(cnt, 1), np.nan)
    grand = np.nansum(M) / np.isfinite(M).sum()
    Mc = M - rows[:, None] - rows[None, :] + grand
    return rank(Mc[i, j])


def channel_rel(h1, h2, set_name: str, pairs) -> tuple:
    """(Spearman-Brown reliability, cells used, raw half correlation r) over cells finite in both halves."""
    m = np.isfinite(h1) & np.isfinite(h2)
    if m.sum() < 3:
        return float("nan"), int(m.sum()), float("nan")
    r = spearman(q2_transform(h1, set_name, m, pairs), q2_transform(h2, set_name, m, pairs))
    return spearman_brown(r), int(m.sum()), float(r)


def trigram_dist(a: str, b: str) -> float:
    """1 - Jaccard of character trigrams of '^' + w + '$' (contract tvi_stats.trigram_dist)."""
    def tri(w):
        s = "^" + w + "$"
        return {s[i:i + 3] for i in range(len(s) - 2)}
    ta, tb = tri(a), tri(b)
    u = ta | tb
    return 1.0 - (len(ta & tb) / len(u) if u else 1.0)


def x0(word_tokens, words, pairs) -> np.ndarray:
    """(K, 5) float64: [trigram_dist, abs_len_diff, abs_tokcount_diff, same_last_subtoken,
    n_shared_subtoken_ids]. word_tokens = (flat int32, off int64), one entry per word row."""
    flat, off = word_tokens
    flat, off = np.asarray(flat), np.asarray(off)
    pairs = np.asarray(pairs)
    need = int(pairs.max()) + 1
    if off.ndim != 1 or off.size < need + 1 or len(words) < need:
        raise C.TviError(f"x0: word tokens for {off.size - 1} words, words {len(words)}, cells need {need}")
    toks = [flat[off[r]:off[r + 1]].tolist() for r in range(need)]
    if any(len(t) == 0 for t in toks):
        raise C.TviError("x0: a word has no token ids")
    out = np.empty((pairs.shape[0], 5), dtype=np.float64)
    for c, (i, j) in enumerate(pairs.tolist()):
        wi, wj, ti, tj = words[i], words[j], toks[i], toks[j]
        out[c] = (trigram_dist(wi, wj), abs(len(wi) - len(wj)), abs(len(ti) - len(tj)),
                  float(ti[-1] == tj[-1]), len(set(ti) & set(tj)))
    return out


# ------------------------------------------------------------------------------------------ record pieces

def _lookup(keys_table: np.ndarray, keys: np.ndarray, what: str) -> np.ndarray:
    order = np.argsort(keys_table, kind="mergesort")
    st = keys_table[order]
    pos = np.searchsorted(st, keys)
    pos_c = np.minimum(pos, st.size - 1)
    if st.size == 0 or not np.array_equal(st[pos_c], keys):
        raise C.TviError(f"a prompt names a {what} that is not in the item table")
    return order[pos_c]


def _sigmoid(m):
    return 1.0 / (1.0 + np.exp(-np.clip(m, -60.0, 60.0)))


def _group_mean(idx, vals, use, size) -> np.ndarray:
    s = np.zeros(size)
    c = np.zeros(size)
    np.add.at(s, idx[use], vals[use])
    np.add.at(c, idx[use], 1.0)
    return np.where(c > 0, s / np.maximum(c, 1), np.nan)


def delta_from_triplets(n: int, triplets, p) -> np.ndarray:
    """Directed delta(x, y) = 1 - mean over available z of p(x; y, z), with p(x; z, y) = 1 - p(x; y, z).
    NaN where no z is available (or y is not a kindmate)."""
    px = np.full((n, n, n), np.nan)
    x, y, z = (triplets[:, k].astype(np.int64) for k in range(3))
    px[x, y, z] = p
    px[x, z, y] = 1.0 - p
    cnt = np.isfinite(px).sum(2)
    s = np.nansum(px, 2)
    return np.where(cnt > 0, 1.0 - s / np.maximum(cnt, 1), np.nan)


def sym_cells(delta, pairs) -> np.ndarray:
    i, j = pairs[:, 0].astype(np.int64), pairs[:, 1].astype(np.int64)
    return (delta[i, j] + delta[j, i]) / 2.0


def cells_to_matrix(n: int, pairs, cells, diag: float = 0.0) -> np.ndarray:
    M = np.full((n, n), np.nan)
    i, j = pairs[:, 0].astype(np.int64), pairs[:, 1].astype(np.int64)
    M[i, j] = cells
    M[j, i] = cells
    np.fill_diagonal(M, diag)
    return M


def hybrid(rating: np.ndarray, D: np.ndarray, n: int) -> np.ndarray:
    """Q1 before imputation (J, N, S): inside each kind block the rating values of cells with both D and
    rating valid are reassigned in ascending D order (ties by rating, then lower cell index, R11); other
    cells keep their rating."""
    Q = rating.copy()
    wk = C.within_kind_pairs(n)
    for b in range(n // C.GROUP):
        cells = np.arange(b * 66, (b + 1) * 66)
        i, j = wk[cells, 0].astype(np.int64), wk[cells, 1].astype(np.int64)
        d, r = D[i, j], rating[i, j]
        v = np.isfinite(d) & np.isfinite(r)
        if not v.any():
            continue
        cv, dv, rv = cells[v], d[v], r[v]
        order = np.lexsort((cv, rv, dv))
        vals = np.sort(rv)
        ii, jj = wk[cv[order], 0].astype(np.int64), wk[cv[order], 1].astype(np.int64)
        Q[ii, jj] = vals
        Q[jj, ii] = vals
    return Q


def impute_q1(M: np.ndarray, set_name: str) -> tuple:
    """(Q1, imputed bool, imputed fraction over off-diagonal cells, ok). Missing cell -> median of valid
    cells of the same kind-block pair (J, N, S) or of all valid off-diagonal cells (R); diagonal 0. ok is
    False if a needed median has no valid cell (filled from the global median, or 0, so Q1 stays finite)."""
    n = M.shape[0]
    iu, ju = np.triu_indices(n, 1)
    vals = M[iu, ju]
    miss = ~np.isfinite(vals)
    fill = vals.copy()
    ok = True
    glob = np.median(vals[~miss]) if (~miss).any() else None
    if glob is None:
        ok = False
    if C.has_kinds(set_name):
        bi, bj = iu // C.GROUP, ju // C.GROUP
        for a in range(n // C.GROUP):
            for b in range(a, n // C.GROUP):
                sel = (bi == a) & (bj == b)
                m = sel & miss
                if not m.any():
                    continue
                good = sel & ~miss
                if good.any():
                    fill[m] = np.median(vals[good])
                else:
                    ok = False
                    fill[m] = glob if glob is not None else 0.0
    else:
        fill[miss] = glob if glob is not None else 0.0
    Q = np.zeros((n, n))
    Q[iu, ju] = fill
    Q[ju, iu] = fill
    imp = np.zeros((n, n), dtype=bool)
    imp[iu[miss], ju[miss]] = True
    imp[ju[miss], iu[miss]] = True
    return Q, imp, float(miss.mean()) if miss.size else 0.0, ok


def _f(x):
    return float(x) if x is not None and np.isfinite(x) else None


def record_set(set_name: str, items: dict, lg: dict, ran: np.ndarray, words: list, word_tokens, *,
               _position_step: bool = True) -> tuple:
    """One record on one set from in-memory text-arm outputs (full item order; ran marks rows that ran).
    Returns (arrays {member: array}, summary dict). _position_step=False switches the per-group
    position-mean step off; only the selftest uses it, to show the fault the step repairs."""
    form = items["form"].astype(np.int64)
    blk = items["block"].astype(np.int64)
    xq = items["x"].astype(np.int64)
    a = items["a"].astype(np.int64)
    b = items["b"].astype(np.int64)
    pairs_all = np.asarray(items["pairs"]).astype(np.int64)
    trip = np.asarray(items["triplets"]).astype(np.int64)
    calp = np.asarray(items["cal_pairs"]).astype(np.int64)
    n = int(pairs_all.max()) + 1
    if pairs_all.shape[0] != n * (n - 1) // 2:
        raise C.TviError(f"{set_name}: rating pairs are not all {n}-word pairs")
    kinds = C.has_kinds(set_name)
    cells = C.within_kind_pairs(n).astype(np.int64) if kinds else C.all_pairs(n).astype(np.int64)
    K = cells.shape[0]
    lab = np.asarray(lg["lab"], dtype=np.float64)
    mass = np.asarray(lg["mass"], dtype=np.float64)
    amax = np.asarray(lg["argmax_label"]).astype(np.int64)
    nP = form.size
    if lab.shape != (nP, 7) or mass.shape != (nP,) or amax.shape != (nP,) or ran.shape != (nP,):
        raise C.TviError(f"{set_name}: logits arrays do not match the {nP}-prompt item table")
    isT, isR, isC = np.isin(form, T_FORMS), np.isin(form, R_FORMS), np.isin(form, C_FORMS)
    if not kinds and (isT.any() or isC.any()):
        raise C.TviError(f"{set_name}: a no-kind set holds triplet or calibration prompts")
    need2 = ran & (isT | isC)
    if not np.all(np.isfinite(lab[need2][:, :2])) or not np.all(np.isfinite(lab[ran & isR])):
        raise C.TviError(f"{set_name}: non-finite label logits in a prompt that ran")
    if not np.all(np.isfinite(mass[ran])):
        raise C.TviError(f"{set_name}: non-finite label mass in a prompt that ran")
    valid = ran & (mass >= MASS_MIN)
    TR = (isT | isR) & ran

    # word valid rate (R10): T and R prompts naming the word as x, a or b; calibration excluded
    wc = np.zeros(n)
    wv = np.zeros(n)
    for col in (xq, a, b):
        use = TR & (col >= 0) & (col < n)
        np.add.at(wc, col[use], 1.0)
        np.add.at(wv, col[use], valid[use].astype(np.float64))
    word_rate = np.where(wc > 0, wv / np.maximum(wc, 1), np.nan)
    word_valid = np.isfinite(word_rate) & (word_rate >= WORD_VALID_MIN)
    cell_words_ok = word_valid[cells[:, 0]] & word_valid[cells[:, 1]]

    arrays, diag = {}, {}
    # ratings: E = sum k p_k / sum p_k over the 7 digit columns; cell = 7 - mean E of valid prompts
    ridx = np.flatnonzero(isR)
    pr = _lookup(pairs_all[:, 0] * n + pairs_all[:, 1],
                 np.minimum(a[ridx], b[ridx]) * n + np.maximum(a[ridx], b[ridx]), "rating pair")
    labr = np.where(np.isfinite(lab[ridx]), lab[ridx], 0.0)
    w = np.exp(labr - labr.max(1, keepdims=True))
    E = (w * np.arange(1, 8)).sum(1) / w.sum(1)
    vr = valid[ridx]
    P = pairs_all.shape[0]
    rcell = 7.0 - _group_mean(pr, E, vr, P)
    rh1 = 7.0 - _group_mean(pr, E, vr & (form[ridx] == R_FORMS[0]), P)
    rh2 = 7.0 - _group_mean(pr, E, vr & (form[ridx] == R_FORMS[1]), P)
    pw_ok = word_valid[pairs_all[:, 0]] & word_valid[pairs_all[:, 1]]
    rcell, rh1, rh2 = (np.where(pw_ok, v, np.nan) for v in (rcell, rh1, rh2))
    rating = cells_to_matrix(n, pairs_all, rcell, 0.0)
    diag["rating_cells_valid"] = int(np.isfinite(rcell).sum())

    pos_a = rel_bin = None
    if kinds:
        # position prior: for each form (T1, T2, C1, C2) and block, m_pos = mean over the group's valid
        # prompts of the raw margin toward position A (lab A - lab B); m_pos is subtracted from every
        # prompt of the group before sign alignment and calibration. A group with fewer than POS_MIN_VALID
        # valid prompts keeps m_pos = 0 and is flagged. The binary channel and ratings do not use it.
        rawA = lab[:, 0] - lab[:, 1]
        shift = np.zeros(nP)
        pos_mean, pos_n, pos_flag = {}, {}, []
        for fname in ("T1", "T2", "C1", "C2"):
            for bi, bname in enumerate(C.BLOCKS):
                grp = (form == C.FORM_CODE[fname]) & (blk == bi)
                ug = grp & valid & np.isfinite(rawA)
                ng = int(ug.sum())
                gkey = f"{fname}|{bname}"
                mp = 0.0
                if ng < POS_MIN_VALID:
                    pos_flag.append(gkey)
                elif _position_step:
                    mp = float(rawA[ug].mean())
                shift[grp] = mp
                pos_mean[gkey], pos_n[gkey] = mp, ng
        diag.update({"position_step": bool(_position_step), "position_mean": pos_mean,
                     "position_n_valid": pos_n, "position_flagged": pos_flag})

        # calibration (R9): every calibration prompt that ran, regardless of mass; toward the lower row
        cidx = np.flatnonzero(isC & ran)
        cp = _lookup(calp[:, 0] * n + calp[:, 1],
                     np.minimum(a[cidx], b[cidx]) * n + np.maximum(a[cidx], b[cidx]), "calibration pair")
        sg = np.where(a[cidx] < b[cidx], 1.0, -1.0)
        mlow = (rawA[cidx] - shift[cidx]) * sg
        wb = (form[cidx] - C_FORMS[0]) * 2 + blk[cidx]
        if np.any((blk[cidx] < 0) | (blk[cidx] > 1)):
            raise C.TviError(f"{set_name}: calibration prompt without block alpha or beta")
        Cn = calp.shape[0]
        flat = wb * Cn + cp
        cal = _group_mean(flat, mlow, np.ones(flat.size, dtype=bool), 4 * Cn).reshape(4, Cn)
        diag["calibration_cells_finite"] = int(np.isfinite(cal).sum())
        diag["calibration_mean_abs"] = _f(np.nanmean(np.abs(cal))) if np.isfinite(cal).any() else None

        # triplet margins, calibrated, sign-aligned to y (y < z)
        tidx = np.flatnonzero(isT)
        ty, tz = np.minimum(a[tidx], b[tidx]), np.maximum(a[tidx], b[tidx])
        tt = _lookup(trip[:, 0] * n * n + trip[:, 1] * n + trip[:, 2], xq[tidx] * n * n + ty * n + tz, "triplet")
        if np.any((blk[tidx] < 0) | (blk[tidx] > 1)):
            raise C.TviError(f"{set_name}: triplet prompt without block alpha or beta")
        sgy = np.where(a[tidx] == ty, 1.0, -1.0)
        raw = (rawA[tidx] - shift[tidx]) * sgy
        cpt = _lookup(calp[:, 0] * n + calp[:, 1], ty * n + tz, "calibration pair of a triplet")
        cval = cal[(form[tidx] - T_FORMS[0]) * 2 + blk[tidx], cpt]
        m = raw - cval
        use = valid[tidx] & np.isfinite(m)
        T = trip.shape[0]
        f1 = form[tidx] == T_FORMS[0]
        mt = _group_mean(tt, m, use, T)
        mt1 = _group_mean(tt, m, use & f1, T)
        mt2 = _group_mean(tt, m, use & ~f1, T)
        # binary channel: full-vocabulary argmax equal to y's label; non-label argmax invalid
        al = amax[tidx]
        vb = ran[tidx] & ((al == 0) | (al == 1))
        choice = ((al == 0) == (a[tidx] == ty)).astype(np.float64)
        bt = _group_mean(tt, choice, vb, T)
        bt1 = _group_mean(tt, choice, vb & f1, T)
        bt2 = _group_mean(tt, choice, vb & ~f1, T)
        pos_a = _f(np.mean(al[vb] == 0)) if vb.any() else None
        diag["triplets_valid"] = int(np.isfinite(mt).sum())

        def dcells(pt):
            c = sym_cells(delta_from_triplets(n, trip, pt), cells)
            return np.where(cell_words_ok, c, np.nan)

        Dc, h1, h2 = dcells(_sigmoid(mt)), dcells(_sigmoid(mt1)), dcells(_sigmoid(mt2))
        Db, hb1, hb2 = dcells(bt), dcells(bt1), dcells(bt2)
        D = cells_to_matrix(n, cells, Dc, 0.0)
        arrays.update({"D": D, "D_bin": cells_to_matrix(n, cells, Db, 0.0), "half1_bin": hb1,
                       "half2_bin": hb2})
        q2_raw, half1, half2 = Dc, h1, h2
        rel_bin, diag["rel_binary_cells"], rb_r = channel_rel(hb1, hb2, set_name, cells)
        diag["rel_binary_half_r"] = _f(rb_r)
        Q1pre = hybrid(rating, D, n)
    else:
        q2_raw, half1, half2 = rcell, rh1, rh2
        Q1pre = rating
    rel_m, diag["rel_margin_cells"], rm_r = channel_rel(half1, half2, set_name, cells)
    diag["rel_margin_half_r"] = _f(rm_r)
    Q1, imp, imp_frac, imp_ok = impute_q1(Q1pre, set_name)

    nonC = ran & ~isC
    median_mass = float(np.median(mass[nonC])) if nonC.any() else float("nan")
    valid_rate = float(np.mean(mass[nonC] >= MASS_MIN)) if nonC.any() else float("nan")
    reasons = []
    if not (np.isfinite(median_mass) and median_mass >= G0T_MEDIAN_MASS):
        reasons.append("median_mass")
    if not (np.isfinite(valid_rate) and valid_rate >= G0T_VALID_RATE):
        reasons.append("valid_rate")
    if not (np.isfinite(rel_m) and rel_m >= REL_MIN[set_name]):
        reasons.append("rel_margin")
    g0t = not reasons
    q1_reasons = []
    if not imp_ok:
        q1_reasons.append("q1_no_valid_cell_for_a_median")
    if imp_frac > Q1_IMPUTE_MAX:
        q1_reasons.append("q1_imputed_over_0.10")
    enters_q1 = g0t and not q1_reasons
    diag.update({"n_prompts": int(nP), "n_ran": int(ran.sum()), "words_valid": int(word_valid.sum()),
                 "q2_cells_valid": int(np.isfinite(q2_raw).sum()), "K": int(K)})

    arrays.update({"rating": rating, "Q1": Q1, "q1_imputed": imp, "q2_raw": q2_raw, "half1": half1,
                   "half2": half2, "word_valid": word_valid, "word_rate": word_rate,
                   "x0": x0(word_tokens, words, cells)})
    summary = {"median_mass": _f(median_mass), "valid_rate": _f(valid_rate), "rel_margin": _f(rel_m),
               "rel_binary": _f(rel_bin) if kinds else None, "pos_A_rate": pos_a,
               "q1_imputed_frac": imp_frac, "enters_q1": bool(enters_q1), "g0t_pass": bool(g0t),
               "reasons": reasons + q1_reasons, "diag": diag}
    return arrays, summary


# ------------------------------------------------------------------------------------------ global cells

def _key_order(k: str):
    return (C.BY_KEY[k].index, k) if k in C.BY_KEY else (10 ** 6, k)


def common_cells(summaries: dict, raws: dict, set_name: str) -> tuple:
    """(mask (K,) bool, entering list, dropped list). Entering = records passing G0T on the set, in sealed
    order; mask = cells finite in every entering record; while it keeps under 80% of cells, the record
    with most missing cells leaves (ties: earliest in sealed order)."""
    entering = [k for k in sorted(summaries, key=_key_order) if summaries[k][set_name]["g0t_pass"]]
    if not raws:
        raise C.TviError("common_cells: no raw vectors")
    K = {np.asarray(v).shape for v in raws.values()}
    if len(K) != 1:
        raise C.TviError("common_cells: raw vectors differ in length")
    K = K.pop()[0]
    for k in entering:
        if k not in raws:
            raise C.TviError(f"common_cells: no raw vector for entering record {k}")
    dropped = []
    while entering:
        fin = np.stack([np.isfinite(np.asarray(raws[k], dtype=np.float64)) for k in entering])
        mask = fin.all(0)
        if mask.sum() >= COMMON_MIN_FRAC * K:
            return mask, entering, dropped
        worst = int(np.argmax((~fin).sum(1)))
        dropped.append(entering.pop(worst))
    return np.zeros(K, dtype=bool), entering, dropped


def g0t_table(summaries: dict, sets, rho_h: dict | None = None) -> dict:
    """{set: {entering, n_entering, q1_entering, noise_ceiling {key: value}}, 'G0T': 0/1} with G0T = at
    least 9 entering records on every set. rho_h: optional {set: {key: hidden template-half rel}}."""
    out = {}
    ok = True
    for s in sets:
        ent = [k for k in sorted(summaries, key=_key_order) if summaries[k][s]["g0t_pass"]]
        q1 = [k for k in ent if summaries[k][s]["enters_q1"]]
        nc = {}
        if rho_h:
            for k in ent:
                nc[k] = _f(noise_ceiling(summaries[k][s]["rel_margin"], rho_h.get(s, {}).get(k)))
        out[s] = {"entering": ent, "n_entering": len(ent), "q1_entering": q1, "noise_ceiling": nc}
        ok = ok and len(ent) >= 9
    out["G0T"] = int(ok)
    return out


# ------------------------------------------------------------------------------------------ loading

def items_sha256(items: dict) -> str:
    return C.array_sha256(np.stack([items[k] for k in ("form", "block", "x", "a", "b", "unit")]).astype("<i4"))


def _default_items_fn(set_name: str, seed: int) -> dict:
    try:
        import tvi_prompts as P
    except ImportError as e:
        raise C.TviError(f"tvi_prompts cannot be imported ({e}); items cannot be rebuilt")
    return P.build_items(set_name, seed)


def load_text(out, key: str, *, items_fn=None) -> dict:
    """Read OUT/text/<key>/ after checking DONE.json, rebuild every set's items from the seed in
    prompt_hashes.json and compare their sha256 with the sidecar. Returns {key, meta, hashes, seed, sets:
    {set: {items, lg (full item order), ran, word_tokens}}}."""
    items_fn = items_fn or _default_items_fn
    d = C.stage_dir(out, "text", key)
    C.check_done(d)
    hashes = json.loads((d / "prompt_hashes.json").read_text(encoding="utf-8"))
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    seed = hashes.get("seed")
    if not isinstance(seed, int):
        raise C.TviError(f"{key}: prompt_hashes.json has no integer seed")
    sets_out = {}
    with np.load(d / "word_tokens.npz", allow_pickle=False) as z:
        wt = {k: z[k] for k in z.files}
    for s in sorted(hashes.get("items_sha256", {})):
        items = items_fn(s, seed)
        got = items_sha256(items)
        if got != hashes["items_sha256"][s]:
            raise C.TviError(f"{key}/{s}: rebuilt items sha256 {got[:12]} differs from prompt_hashes.json")
        n = int(items["form"].size)
        with np.load(d / f"logits_{s}.npz", allow_pickle=False) as z:
            missing = [m for m in LOGIT_MEMBERS if m not in z.files]
            if missing:
                raise C.TviError(f"{key}/logits_{s}.npz lacks {missing}")
            raw = {m: z[m] for m in z.files}
        rows = int(raw["mass"].shape[0])
        if "index" in raw:
            sel = raw["index"].astype(np.int64)
        elif rows == n:
            sel = np.arange(n)
        elif meta.get("mode") == "smoke" and rows < n:
            sel = np.linspace(0, n - 1, rows).round().astype(np.int64)     # ruling R17
        else:
            raise C.TviError(f"{key}/{s}: {rows} logit rows for {n} items and no index member")
        if sel.size != rows or np.unique(sel).size != rows or sel.min() < 0 or sel.max() >= n:
            raise C.TviError(f"{key}/{s}: logit row index is not a set of distinct item rows")
        lg = {"lab": np.full((n, 7), np.nan), "mass": np.zeros(n), "argmax_label": np.full(n, -1, np.int64)}
        lg["lab"][sel] = raw["lab"]
        lg["mass"][sel] = raw["mass"]
        lg["argmax_label"][sel] = raw["argmax_label"]
        ran = np.zeros(n, dtype=bool)
        ran[sel] = True
        if f"{s}|flat" not in wt or f"{s}|off" not in wt:
            raise C.TviError(f"{key}: word_tokens.npz lacks set {s}")
        sets_out[s] = {"items": items, "lg": lg, "ran": ran, "word_tokens": (wt[f"{s}|flat"], wt[f"{s}|off"])}
    if not sets_out:
        raise C.TviError(f"{key}: prompt_hashes.json lists no set")
    return {"key": key, "meta": meta, "hashes": hashes, "seed": seed, "sets": sets_out}


def build_record(out, key: str, seed: int, words: dict, *, items_fn=None) -> dict:
    """{'arrays': {'<set>|<member>': array}, 'summary': {set: summary}} for one text model."""
    t = load_text(out, key, items_fn=items_fn)
    if t["seed"] != seed:
        raise C.TviError(f"{key}: text outputs were built with seed {t['seed']}, records run with {seed}")
    arrays, summary = {}, {}
    for s, v in t["sets"].items():
        if s not in words:
            raise C.TviError(f"{key}: no word list for set {s}")
        arr, sm = record_set(s, v["items"], v["lg"], v["ran"], words[s], v["word_tokens"])
        summary[s] = sm
        for m, a in arr.items():
            arrays[f"{s}|{m}"] = a
    return {"arrays": arrays, "summary": summary, "meta": t["meta"], "hashes": t["hashes"]}


def _disk(a: np.ndarray) -> np.ndarray:
    return a.astype(np.float32) if a.dtype.kind == "f" else a


def text_keys_for(mode: str, table: dict | None, text_root: Path) -> tuple:
    """(expected text keys, keys with a folder). Sealed: the sealed table's text models, and a folder of a
    model the table gives no text arm is refused; pilot: the model table's text models."""
    expected = C.sealed_text_keys(table) if mode == "sealed" else C.TEXT_KEYS
    if mode == "sealed":
        extra = [k for k in C.KEYS if k not in expected and (text_root / k).is_dir()]
        if extra:
            raise C.TviError(f"text folders of models without a text arm in the sealed table: {extra}")
    return tuple(expected), [k for k in expected if (text_root / k).is_dir()]


def run_records(out, mode: str, seed: int, prereg: dict | None, *, items_fn=None, args=None,
                table: dict | None = None) -> dict:
    """Build every available record, the global cell sets and write OUT/records/ (refuses overwrite).
    table: the sealed table (sealed mode; read from tvi_sealed_table.json when not given)."""
    t0 = time.time()
    text_root = C.stage_dir(out, "text")
    rec_dir = C.stage_dir(out, "records")
    if (rec_dir / C.DONE_NAME).exists() or (rec_dir.is_dir() and any(rec_dir.iterdir())):
        raise Refused(f"refusing to overwrite: {rec_dir.name} already holds files")
    if mode == "smoke":
        keys = sorted(p.name for p in text_root.glob("smoke-*") if p.is_dir()) if text_root.is_dir() else []
        words = {"S": list(C.SMOKE_WORDS)}
    else:
        if mode == "sealed" and table is None:
            table = C.load_sealed_table(expect_sha256=prereg["sealed_table_sha256"])   # ruling S6
        expected, keys = text_keys_for(mode, table, text_root)
        words = {"S": list(C.SMOKE_WORDS)} if mode == "pilot" else {s: v[:C.NB] for s, v in C.word_sets().items()}
    missing = [k for k in expected if k not in keys] if mode != "smoke" else []
    if mode == "sealed" and missing:
        raise C.TviError(f"sealed text models without a text folder (neither DONE.json nor a sealed "
                         f"DROPPED.json): {missing}")
    # sort each text folder before anything is written: DONE.json -> a record; DROPPED.json and no
    # DONE.json -> dropped (with its reason) when it names this mode, this model and (sealed) this plan;
    # neither -> an unfinished run, refused
    dropped = {}
    for k in list(keys):
        d = text_root / k
        if (d / C.DONE_NAME).is_file():
            continue
        if (d / "DROPPED.json").is_file():
            try:
                dj = json.loads((d / "DROPPED.json").read_text(encoding="utf-8"))
                why = dj.get("reason")
            except (ValueError, AttributeError) as e:
                raise C.TviError(f"{k}: DROPPED.json is not a readable JSON object ({type(e).__name__})")
            if dj.get("mode") != mode or dj.get("key") != k:
                raise C.TviError(f"{k}: DROPPED.json names mode {dj.get('mode')!r} and key {dj.get('key')!r}; "
                                 f"records run as {mode} on {k}")
            if mode == "sealed" and (prereg is None or dj.get("prereg_sha256") != prereg.get("sha256")):
                raise C.TviError(f"{k}: DROPPED.json names plan sha256 {str(dj.get('prereg_sha256'))[:16]}, not "
                                 f"the sealed plan's")
            dropped[k] = str(why)
            keys.remove(k)
            print(f"[records] {k} dropped at the text stage: {why}", flush=True)
            continue
        raise C.TviError(f"{k}: text folder holds neither DONE.json nor DROPPED.json: unfinished run")
    if not keys:
        raise C.TviError(f"no text outputs for mode {mode} under {text_root.name}")
    sets = ("S",) if mode in ("smoke", "pilot") else C.SETS
    summaries, raws, files, built = {}, {s: {} for s in sets}, [], {}
    for k in keys:
        r = build_record(out, k, seed, words, items_fn=items_fn)
        if r["meta"].get("mode") != mode:
            raise C.TviError(f"{k}: text outputs are mode {r['meta'].get('mode')}, records run as {mode}")
        if prereg is not None and r["hashes"].get("prereg_sha256") != prereg["sha256"]:
            raise C.TviError(f"{k}: text outputs name another plan sha256")
        if mode == "sealed":
            C.check_sealed_label_rules(C.sealed_row(table, k), r["hashes"].get("label_rules") or {})
        if sorted(r["summary"]) != sorted(sets):
            raise C.TviError(f"{k}: text outputs hold sets {sorted(r['summary'])}, expected {list(sets)}")
        built[k] = r          # written only after every key has been built without error
        summaries[k] = r["summary"]
        for s in sets:
            raws[s][k] = r["arrays"][f"{s}|q2_raw"]
        line = " ".join(f"{s}:g0t={int(r['summary'][s]['g0t_pass'])},rel={r['summary'][s]['rel_margin']}"
                        for s in sets)
        print(f"[records] {k} {line}", flush=True)
    for k in keys:
        r = built[k]
        C.write_npz_atomic(rec_dir / f"{k}.npz", **{m: _disk(a) for m, a in r["arrays"].items()})
        C.write_json_atomic(rec_dir / f"{k}.json", {"key": k, "mode": mode, "sets": r["summary"]})
        files += [f"{k}.npz", f"{k}.json"]
    common, masks = {}, {}
    g0t = g0t_table(summaries, sets)
    for s in sets:
        mask, ent, drop = common_cells(summaries, raws[s], s)
        masks[f"{s}|mask"] = mask
        common[s] = {"entering": ent, "dropped_for_cells": drop, "cells_kept": int(mask.sum()),
                     "mask_sha256": C.array_sha256(mask), "n_cells": int(mask.size),
                     "g0t_entering": g0t[s]["entering"], "q1_entering": g0t[s]["q1_entering"],
                     "dropped_text": sorted(dropped)}
    C.write_json_atomic(rec_dir / "common.json", common)
    C.write_npz_atomic(rec_dir / "common.npz", **masks)
    meta = {"mode": mode, "keys": keys, "missing_text": missing, "dropped_text": dropped,
            "sealed_table_sha256": table.get("_sha256") if table else None,
            "env": C.env_facts(None),
            "locked_sha256": C.locked_sha256(), "prereg": prereg, "args": args or {},
            "seconds": round(time.time() - t0, 3), "G0T_count_rule": g0t["G0T"]}
    meta["seed" if mode == "sealed" else "smoke_seed_label"] = seed if mode == "sealed" else C.SMOKE_SEED_LABEL
    C.write_json_atomic(rec_dir / "meta.json", meta)
    files += ["common.json", "common.npz", "meta.json"]
    C.write_done(rec_dir, files, extra={"mode": mode,
                                        "prereg_sha256": prereg["sha256"] if prereg else None})
    return {"keys": keys, "common": common, "G0T": g0t["G0T"]}


# ------------------------------------------------------------------------------------------ selftest

def reference_items(set_name: str, seed: int) -> dict:
    """Section 4 of the contract, for made-up data only (the sealed path rebuilds items with tvi_prompts).
    unit = index of the triplet, rating pair or calibration pair a prompt belongs to."""
    n = 24 if set_name == "S" else C.NB
    si = C.SMOKE_SET_INDEX if set_name == "S" else C.SET_INDEX[set_name]
    kinds = C.has_kinds(set_name)
    trip = [(x, y, z) for blk in C.kind_blocks(n) for x in blk
            for y, z in itertools.combinations(sorted(set(blk) - {x}), 2)] if kinds else []
    trip = np.asarray(trip, dtype=np.int16).reshape(-1, 3)
    pairs = C.all_pairs(n)
    calp = C.within_kind_pairs(n) if kinds else np.zeros((0, 2), np.int16)
    rows = []
    if kinds:
        T = trip.shape[0]
        o = C.rng(seed, si, 0).integers(0, 2, size=T)
        g1 = C.rng(seed, si, 1)
        bl = np.zeros((T, 2), dtype=np.int64)
        for x in range(n):
            idx = np.flatnonzero(trip[:, 0] == x)
            for wi in range(2):
                perm = g1.permutation(55)
                bl[idx, wi] = np.where(perm < 28, 0, 1)
        for t, (x, y, z) in enumerate(trip.tolist()):
            a, b = (y, z) if o[t] == 0 else (z, y)
            rows.append((0, bl[t, 0], x, a, b, t))
            rows.append((1, bl[t, 1], x, b, a, t))
    o2 = C.rng(seed, si, 2).integers(0, 2, size=pairs.shape[0])
    for p, (i, j) in enumerate(pairs.tolist()):
        a, b = (i, j) if o2[p] == 0 else (j, i)
        rows.append((2, -1, -1, a, b, p))
        rows.append((3, -1, -1, b, a, p))
    for c, (y, z) in enumerate(calp.tolist()):
        for f in (4, 5):
            for blk in (0, 1):
                rows.append((f, blk, -1, y, z, c))
                rows.append((f, blk, -1, z, y, c))
    r = np.asarray(rows, dtype=np.int64)
    want = {"J": 23904, "N": 23904, "R": 9120}
    if set_name in want and r.shape[0] != want[set_name]:
        raise C.TviError(f"reference items: {set_name} has {r.shape[0]} prompts")
    return {"form": r[:, 0].astype(np.int8), "block": r[:, 1].astype(np.int8), "x": r[:, 2].astype(np.int16),
            "a": r[:, 3].astype(np.int16), "b": r[:, 4].astype(np.int16), "unit": r[:, 5].astype(np.int32),
            "triplets": trip, "pairs": pairs, "cal_pairs": calp}


def _planted(n: int, g) -> np.ndarray:
    """Made-up distances: kinds of 12 around separated centres, scaled into [0, 1]."""
    cen = np.repeat(g.normal(0, 3.0, (n // C.GROUP, 3)), C.GROUP, 0)
    pts = cen + g.normal(0, 1.0, (n, 3))
    D = np.sqrt(((pts[:, None] - pts[None]) ** 2).sum(-1))
    return D / D.max()


def _simulate(items: dict, Dt: np.ndarray, noise: float, g, bias=(0.0, 0.0, 0.0, 0.0), att=None,
              bad_words=(), bad_frac: float = 0.0, low_mass: float = 0.0) -> dict:
    """Made-up text-arm outputs in the contract's logits format. Margin toward A = 4 (Dt[x,b] - Dt[x,a])
    (triplets only) + bias[wording, block] (position prior) + att[a] - att[b] (option attractiveness) +
    noise; ratings centred on 7 - 6 Dt[a,b]. Prompts naming a bad word get mass 0.2 at rate bad_frac."""
    form, blk = items["form"].astype(np.int64), items["block"].astype(np.int64)
    x, a, b = (items[k].astype(np.int64) for k in ("x", "a", "b"))
    nP = form.size
    lab = np.full((nP, 7), np.nan, dtype=np.float32)
    tc = np.isin(form, T_FORMS + C_FORMS)
    wb = np.where(np.isin(form, T_FORMS), form * 2 + np.maximum(blk, 0), 0)
    wb = np.where(np.isin(form, C_FORMS), (form - C_FORMS[0]) * 2 + np.maximum(blk, 0), wb)
    bias_v = np.asarray(bias)[wb]
    if att is not None:
        bias_v = bias_v + np.asarray(att)[a] - np.asarray(att)[b]
    sig = np.where(np.isin(form, T_FORMS), 4.0 * (Dt[np.maximum(x, 0), b] - Dt[np.maximum(x, 0), a]), 0.0)
    mA = sig + bias_v + noise * g.standard_normal(nP)
    lab[tc, 0] = (mA / 2)[tc]
    lab[tc, 1] = (-mA / 2)[tc]
    isR = np.isin(form, R_FORMS)
    e = 7.0 - 6.0 * Dt[a, b] + 0.5 * noise * g.standard_normal(nP)
    k = np.arange(1, 8)
    lr = -((k[None, :] - e[:, None]) ** 2) / (2 * 0.8 ** 2)
    lab[isR] = lr[isR]
    mass = np.full(nP, 0.92 if low_mass == 0 else low_mass)
    if bad_words:
        hit = np.isin(a, bad_words) | np.isin(b, bad_words) | np.isin(x, bad_words)
        hit &= g.random(nP) < bad_frac
        mass[hit] = 0.2
        lab[hit & tc, 0] = 40.0          # garbage that a correct reader must ignore
        lab[hit & tc, 1] = -40.0
    labl = np.where(np.isfinite(lab), lab, -np.inf)
    lse = np.log(np.exp(labl - labl.max(1, keepdims=True)).sum(1)) + labl.max(1)
    logZ = lse - np.log(mass)
    al = np.where(tc, np.where(lab[:, 0] > lab[:, 1], 0, 1), np.nanargmax(np.where(isR[:, None], lab, -np.inf), 1))
    al = np.where(mass >= 0.5, al, -1).astype(np.int8)
    return {"lab": lab, "logZ": logZ.astype(np.float32), "mass": mass.astype(np.float32),
            "argmax_id": np.where(al >= 0, 1000 + al.astype(np.int32), 7).astype(np.int32), "argmax_is_label": al >= 0,
            "argmax_label": al, "suffix_len": np.full(nP, 12, np.int16), "ran_cached": np.ones(nP, bool)}


def _made_up_words(n: int, g) -> list:
    letters = np.array(list("bcdfghklmnprstvz"))
    vow = np.array(list("aeiou"))
    out = set()
    while len(out) < n:
        L = int(g.integers(2, 5))
        out.add("".join(str(letters[g.integers(16)]) + str(vow[g.integers(5)]) for _ in range(L)))
    return sorted(out)


def _made_up_tokens(words: list) -> tuple:
    seqs = [[sum(ord(c) for c in w[i:i + 2]) for i in range(0, len(w), 2)] for w in words]
    off = np.r_[0, np.cumsum([len(s) for s in seqs])].astype(np.int64)
    return np.asarray([t for s in seqs for t in s], dtype=np.int32), off


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise C.TviError(f"selftest: {msg}")
    print(f"  ok  {msg}")


def _full_lg(sim: dict) -> tuple:
    return ({"lab": sim["lab"].astype(np.float64), "mass": sim["mass"].astype(np.float64),
             "argmax_label": sim["argmax_label"]}, np.ones(sim["mass"].size, dtype=bool))


def _write_made_up_text(out: Path, key: str, items: dict, sim: dict, words: list, seed: int,
                        rows=None) -> None:
    d = C.stage_dir(out, "text", key)
    d.mkdir(parents=True)
    C.write_json_atomic(d / "prompt_hashes.json", {"items_sha256": {"S": items_sha256(items)}, "token_sha256": {},
                                                   "n_prompts": {"S": int(items["form"].size)}, "seed": seed,
                                                   "prereg_sha256": None})
    sel = slice(None) if rows is None else np.linspace(0, items["form"].size - 1, rows).round().astype(int)
    C.write_npz_atomic(d / "logits_S.npz", **{m: sim[m][sel] for m in LOGIT_MEMBERS})
    fl, off = _made_up_tokens(words)
    C.write_npz_atomic(d / "word_tokens.npz", **{"S|flat": fl, "S|off": off})
    C.write_json_atomic(d / "meta.json", {"mode": "smoke", "key": key})
    C.write_done(d, ["prompt_hashes.json", "logits_S.npz", "word_tokens.npz", "meta.json"],
                 extra={"mode": "smoke"})


def selftest() -> int:
    print("tvi_records selftest (CPU, made-up data only)")
    g = np.random.default_rng(20261222)
    seed = C.SMOKE_SEED
    # statistics against definitions
    _check(np.allclose(rank([3, 1, 3, 2]), [3.5, 1, 3.5, 2]), "rank averages ties")
    _check(abs(spearman_brown(0.5) - 2 / 3) < 1e-12 and spearman_brown(-1.0) == 0.0 and spearman_brown(-0.3) == 0.0
           and spearman_brown(0.0) == 0.0 and np.isnan(spearman_brown(float("nan"))),
           "Spearman-Brown formula; r <= 0 gives reliability 0.0")
    _check(abs(noise_ceiling(0.81, 0.64) - 0.72) < 1e-12 and np.isnan(noise_ceiling(-0.1, 0.5)), "noise ceiling")
    _check(abs(trigram_dist("cat", "cat")) < 1e-12 and abs(trigram_dist("cat", "dog") - 1) < 1e-12,
           "trigram distance on equal and disjoint words")
    xx = x0((np.array([5, 6, 5, 9, 6], np.int32), np.array([0, 2, 3, 5])), ["ab", "abc", "zz"],
            np.array([[0, 1], [0, 2], [1, 2]]))
    _check(np.allclose(xx[:, 1:], [[1, 1, 0, 1], [0, 0, 1, 1], [1, 1, 0, 0]]), "x0 length, token count, last "
           "sub-token and shared-id columns")
    # items cross-check
    ref_S = reference_items("S", seed)
    try:
        import tvi_prompts as P
        have_p = True
    except ImportError:
        have_p = False
    if have_p:
        _check(items_sha256(P.build_items("S", seed)) == items_sha256(ref_S),
               "tvi_prompts.build_items('S') equals this file's section-4 reference")
    else:
        print("  --  tvi_prompts not importable here: section-4 cross-check skipped (rerun when it exists)")

    # planted recovery and reliability falling with noise, 96-word kind set and 96-word rating set
    itJ, itR = reference_items("J", seed), reference_items("R", seed)
    wJ, wR = _made_up_words(96, g), _made_up_words(96, g)
    tJ, tR = _made_up_tokens(wJ), _made_up_tokens(wR)
    Dt = _planted(96, g)
    wk, ap = C.within_kind_pairs(96).astype(int), C.all_pairs(96).astype(int)
    truth_ap = Dt[ap[:, 0], ap[:, 1]]
    # the noiseless triplet record of the plant, by loops: delta(x,y) = 1 - mean_z sigmoid(4(Dt[x,z]-Dt[x,y]))
    dl = np.full((96, 96), np.nan)
    for blk in C.kind_blocks(96):
        for xq in blk:
            for yq in blk:
                if yq != xq:
                    zs = [z for z in blk if z not in (xq, yq)]
                    dl[xq, yq] = 1 - np.mean([1 / (1 + np.exp(-4 * (Dt[xq, z] - Dt[xq, yq]))) for z in zs])
    truth_wk = (dl[wk[:, 0], wk[:, 1]] + dl[wk[:, 1], wk[:, 0]]) / 2
    lg0 = _full_lg(_simulate(itJ, Dt, 0.0, g))
    arr0, _ = record_set("J", itJ, *lg0, wJ, tJ, _position_step=False)
    _check(np.allclose(arr0["q2_raw"], truth_wk, atol=1e-5),
           "noise 0, position step off: D cells equal the plant's triplet distances computed by loops")
    arr0s, sm0s = record_set("J", itJ, *lg0, wJ, tJ)
    d0 = float(np.max(np.abs(arr0s["q2_raw"] - truth_wk)))
    pm0 = max(abs(v) for v in sm0s["diag"]["position_mean"].values())
    _check(d0 < 0.01 and spearman(arr0s["q2_raw"], truth_wk) > 0.999,
           f"noise 0, step on: D cells within {d0:.2e} of the plant (group means of the signal, at most "
           f"{pm0:.3f}, are subtracted with the position prior)")
    relsJ, relsR = [], []
    for noise in (0.3, 1.5, 4.0, 10.0):
        arr, sm = record_set("J", itJ, *_full_lg(_simulate(itJ, Dt, noise, g)), wJ, tJ)
        arrR, smR = record_set("R", itR, *_full_lg(_simulate(itR, Dt, noise, g)), wR, tR)
        rec = spearman(arr["q2_raw"], truth_wk)
        recR = spearman(arrR["q2_raw"], truth_ap)
        relsJ.append(sm["rel_margin"])
        relsR.append(smR["rel_margin"])
        print(f"  noise {noise:>5}: J rel {sm['rel_margin']:.3f} bin {sm['rel_binary']:.3f} recovery {rec:.3f}"
              f" | R rel {smR['rel_margin']:.3f} recovery {recR:.3f} | g0t J {sm['g0t_pass']} R {smR['g0t_pass']}")
        if noise == 0.3:
            _check(rec > 0.9 and recR > 0.95, "plant recovered at noise 0.3 (Spearman > 0.9 on J, > 0.95 on R)")
            D = arr["D"]
            _check(np.allclose(D, D.T, equal_nan=True) and np.isnan(D[0, 12]) and D[0, 0] == 0,
                   "D symmetric, NaN outside within-kind cells, diagonal 0")
            q = arr["Q1"]
            ok_sym = np.allclose(q, q.T) and np.all(np.isfinite(q)) and np.all(np.diag(q) == 0)
            _check(ok_sym and not arr["q1_imputed"].any(), "Q1 finite, symmetric, nothing imputed on clean data")
            for blk in range(8):
                c = np.arange(blk * 66, (blk + 1) * 66)
                i, j = wk[c, 0], wk[c, 1]
                if not (np.allclose(np.sort(q[i, j]), np.sort(arr["rating"][i, j]))
                        and abs(spearman(q[i, j], D[i, j]) - 1) < 1e-9):
                    raise C.TviError("selftest: hybrid reassignment broke in a kind block")
            _check(True, "hybrid: each kind block keeps its rating values, reordered exactly by D")
            _check(spearman(arr["D_bin"][wk[:, 0], wk[:, 1]], truth_wk) > 0.8, "binary channel recovers the plant")
            _check(sm["g0t_pass"] and smR["g0t_pass"] and sm["enters_q1"], "clean records pass G0T and enter Q1")
    _check(all(relsJ[i] > relsJ[i + 1] for i in range(3)) and all(relsR[i] > relsR[i + 1] for i in range(3)),
           "reliability falls as noise rises on both channels' sets")
    _check(not sm["g0t_pass"] and "rel_margin" in sm["reasons"], "high-noise record fails G0T on rel_margin")

    # calibration (mean over both orders, sign-aligned) removes option attractiveness; a common position
    # prior cancels inside c(y,z) itself, so the per-(form, block) position-mean step removes it
    att = np.random.default_rng(6).normal(0, 2.0, 96)

    def card(step=True, **kw):
        return record_set("J", itJ, *_full_lg(_simulate(itJ, Dt, 1.0, np.random.default_rng(5), **kw)), wJ, tJ,
                          _position_step=step)
    b0, b0off = card(), card(step=False)
    b1off = card(step=False, att=att)
    _check(np.allclose(b0off[0]["half1"], b1off[0]["half1"], equal_nan=True, atol=1e-6)
           and abs(b0off[1]["rel_margin"] - b1off[1]["rel_margin"]) < 1e-6,
           "calibration alone removes planted option attractiveness exactly (step off: halves and rel unchanged)")
    b1 = card(att=att)
    da = float(np.nanmax(np.abs(b0[0]["half1"] - b1[0]["half1"])))
    _check(da < 0.01 and abs(b0[1]["rel_margin"] - b1[1]["rel_margin"]) < 0.01,
           f"with the step on, attractiveness moves halves by at most {da:.2e} (the group means of raw margins "
           f"carry the sample mean of att[A] - att[B]); rel {b1[1]['rel_margin']:.3f} vs {b0[1]['rel_margin']:.3f}")
    bias = (2.5, 2.5, 2.5, 2.5)
    b2, b2off = card(bias=bias), card(step=False, bias=bias)
    pm = b2[1]["diag"]["position_mean"]
    _check(all(abs(pm[k] - b0[1]["diag"]["position_mean"][k] - 2.5) < 1e-4 for k in pm)
           and not b2[1]["diag"]["position_flagged"],
           "position means recorded per form and block; each is 2.5 above the unbiased card's "
           f"(T1|alpha {pm['T1|alpha']:.3f}, C2|beta {pm['C2|beta']:.3f})")
    _check(b2[1]["pos_A_rate"] > 0.7 and abs(b2[1]["rel_margin"] - b0[1]["rel_margin"]) < 0.05
           and np.allclose(b0[0]["q2_raw"], b2[0]["q2_raw"], atol=1e-5),
           f"bias 2.5 (pos_A_rate {b2[1]['pos_A_rate']:.2f}): half reliability {b2[1]['rel_margin']:.3f} within 0.05 "
           f"of the unbiased {b0[1]['rel_margin']:.3f}; pooled record equal to the unbiased card's")
    dpool = float(np.nanmax(np.abs(b0[0]["q2_raw"] - b0off[0]["q2_raw"])))
    _check(np.allclose(b0off[0]["q2_raw"], b2off[0]["q2_raw"], atol=1e-6)
           and spearman(b0[0]["q2_raw"], b0off[0]["q2_raw"]) > 0.999 and dpool < 0.01,
           f"pooled record: bias cancels with the step off; step on vs off differs by at most {dpool:.2e} (T1 and "
           f"T2 of one triplet sit in different groups, so their two m_pos differ by sampling noise)")
    _check(b2off[1]["rel_margin"] < b0off[1]["rel_margin"] - 0.3 and b2off[1]["diag"]["rel_margin_half_r"] < 0,
           f"old fault, step off: bias 2.5 makes the halves anti-correlated (r "
           f"{b2off[1]['diag']['rel_margin_half_r']:.3f}, rel {b2off[1]['rel_margin']:.3f} vs "
           f"{b0off[1]['rel_margin']:.3f} unbiased)")

    # exclusion and imputation rules
    gS = np.random.default_rng(11)
    DtS = _planted(24, gS)
    wS = list(C.SMOKE_WORDS)
    tS = _made_up_tokens(wS)
    simA = _simulate(ref_S, DtS, 0.3, np.random.default_rng(3), bad_words=(5,), bad_frac=0.4)
    arrA, smA = record_set("S", ref_S, *_full_lg(simA), wS, tS)
    simB = dict(simA)
    simB["lab"] = simA["lab"].copy()
    inval = simA["mass"] < 0.5
    simB["lab"][inval & np.isin(ref_S["form"], T_FORMS), 0] = -33.0
    arrB, _ = record_set("S", ref_S, *_full_lg(simB), wS, tS)
    _check(np.array_equal(arrA["half1"], arrB["half1"], equal_nan=True)
           and np.array_equal(arrA["rating"], arrB["rating"], equal_nan=True),
           "invalid prompts (mass < 0.5) never reach margins or ratings")
    _check(not arrA["word_valid"][5] and arrA["word_valid"].sum() == 23,
           f"word under 0.8 valid is marked missing (rate {arrA['word_rate'][5]:.2f})")
    _check(np.all(np.isnan(arrA["D"][5, [i for i in range(12) if i != 5]])) and np.all(np.isnan(arrA["rating"][5, 6:])),
           "a missing word's D and rating cells are NaN")
    Q, imp, rat = arrA["Q1"], arrA["q1_imputed"], arrA["rating"]
    good = ~np.isnan(rat) & ~np.eye(24, dtype=bool)
    hyb_vals = hybrid(rat, arrA["D"], 24)
    for (bi, bj) in ((0, 0), (0, 1)):
        rows = np.arange(bi * 12, bi * 12 + 12)
        cols = np.arange(bj * 12, bj * 12 + 12)
        sub_ok = good[np.ix_(rows, cols)] & (np.add.outer(rows, np.zeros(12)) < np.add.outer(np.zeros(12), cols))
        med = np.median(hyb_vals[np.ix_(rows, cols)][sub_ok])
        hit = imp[np.ix_(rows, cols)] & (np.add.outer(rows, np.zeros(12)) < np.add.outer(np.zeros(12), cols))
        if not hit.any() or not np.allclose(Q[np.ix_(rows, cols)][hit], med):
            raise C.TviError(f"selftest: imputation in block pair {(bi, bj)} is not the block-pair median")
    _check(abs(smA["q1_imputed_frac"] - 23 / 276) < 1e-12 and smA["enters_q1"],
           f"one missing word imputes 23/276 = {smA['q1_imputed_frac']:.3f} by block-pair medians; record stays in Q1")
    simC = _simulate(ref_S, DtS, 0.3, np.random.default_rng(4), bad_words=(1, 13, 20), bad_frac=0.5)
    smC = record_set("S", ref_S, *_full_lg(simC), wS, tS)[1]
    _check(smC["q1_imputed_frac"] > 0.10 and not smC["enters_q1"] and "q1_imputed_over_0.10" in smC["reasons"],
           f"three missing words impute {smC['q1_imputed_frac']:.3f} > 0.10: record leaves Q1")
    smL = record_set("S", ref_S, *_full_lg(_simulate(ref_S, DtS, 0.3, gS, low_mass=0.3)), wS, tS)[1]
    _check(not smL["g0t_pass"] and {"median_mass", "valid_rate"} <= set(smL["reasons"]),
           "low label mass fails G0T on median mass and valid rate")
    # R imputation: global median of valid off-diagonal cells
    M = cells_to_matrix(96, ap, truth_ap.copy(), 0.0)
    M[3, 7] = M[7, 3] = np.nan
    Qr, impr, fr, okr = impute_q1(M, "R")
    c37 = int(np.flatnonzero((ap[:, 0] == 3) & (ap[:, 1] == 7))[0])
    _check(okr and impr[3, 7] and impr[7, 3] and np.isclose(Qr[3, 7], np.median(np.delete(truth_ap, c37)))
           and abs(fr - 1 / 4560) < 1e-15, "R imputation uses the median of all valid off-diagonal cells")

    # global cell set and the drop rule
    K = 100
    summ = {k: {"S": {"g0t_pass": True}} for k in ("gpt2", "pythia-410m", "OLMo-2-1B", "Qwen2.5-0.5B")}
    summ["Qwen2.5-0.5B"]["S"]["g0t_pass"] = False
    rw = {k: np.ones(K) for k in summ}
    rw["gpt2"][:5] = np.nan
    rw["pythia-410m"][3:10] = np.nan
    rw["OLMo-2-1B"][50:90] = np.nan
    rw["Qwen2.5-0.5B"][:] = np.nan
    mask, ent, drop = common_cells(summ, rw, "S")
    _check(ent == ["gpt2", "pythia-410m"] and drop == ["OLMo-2-1B"] and mask.sum() == 90,
           "common cells: G0T failures never enter; the most-missing record leaves while under 80% kept")
    rw["OLMo-2-1B"][50:90] = 1.0
    rw["OLMo-2-1B"][60] = np.nan
    mask, ent, drop = common_cells(summ, rw, "S")
    _check(drop == [] and mask.sum() == 89 and not mask[60] and not mask[4], "common cells = intersection otherwise")
    tab = g0t_table({k: {"J": {"g0t_pass": True, "enters_q1": True, "rel_margin": 0.81}} for k in C.TEXT_KEYS[:9]},
                    ["J"], rho_h={"J": {C.TEXT_KEYS[0]: 0.64}})
    _check(tab["G0T"] == 1 and abs(tab["J"]["noise_ceiling"][C.TEXT_KEYS[0]] - 0.72) < 1e-12,
           "G0T table: 9 entering records pass the count rule; noise ceiling reported")
    with tempfile.TemporaryDirectory() as td:
        tr = Path(td)
        t18 = C.made_up_sealed_table([k for k in C.TEXT_KEYS if k != "Phi-3.5-mini"])
        for k in ("gpt2", "OLMo-2-1B"):
            (tr / k).mkdir()
        exp, have = text_keys_for("sealed", t18, tr)
        _check(len(exp) == 18 and "Phi-3.5-mini" not in exp and have == ["gpt2", "OLMo-2-1B"]
               and len(text_keys_for("pilot", None, tr)[0]) == 19,
               "sealed text keys come from the sealed table (18 without Phi); pilot keeps the 19 of the model table")
        (tr / "Phi-3.5-mini").mkdir()
        try:
            text_keys_for("sealed", t18, tr)
            raise C.TviError("selftest: a text folder of a hidden-only model was accepted")
        except C.TviError as e:
            _check("without a text arm" in str(e), "a text folder of a model the sealed table leaves hidden-only stops")

    # sealed drops (adv2G-1): a drop counts only with mode 'sealed', its own key and the plan's sha256; a
    # sealed text model with no folder at all stops records. Made-up words stand in for the word sets.
    real_ws, plan = C.word_sets, {"sha256": "a" * 64}
    C.word_sets = lambda: {s: ["mw%d%s" % (i, s) for i in range(C.NB)] for s in C.SETS}
    try:
        t19 = C.made_up_sealed_table()

        def sealed_try(fill):
            with tempfile.TemporaryDirectory() as td:
                out = Path(td)
                fill(out)
                try:
                    run_records(out, "sealed", seed, plan, table=t19)
                    return "finished"
                except C.TviError as e:
                    return str(e)

        def drops(out, edit=None, skip=()):
            for k in C.sealed_text_keys(t19):
                if k in skip:
                    continue
                d = C.stage_dir(out, "text", k)
                d.mkdir(parents=True)
                obj = {"mode": "sealed", "key": k, "repo": C.BY_KEY[k].repo, "reason": "made-up drop",
                       "prereg_sha256": plan["sha256"]}
                if edit is not None and k == "gpt2":
                    obj.update(edit)
                C.write_json_atomic(d / "DROPPED.json", obj)
        r = sealed_try(lambda out: drops(out))
        _check(r.startswith("no text outputs"), "sealed drops naming this plan, mode and key are accepted as drops")
        r = sealed_try(lambda out: drops(out, skip=("gpt2",)))
        _check("without a text folder" in r and "gpt2" in r, "a sealed text model with no folder stops records")
        r = sealed_try(lambda out: drops(out, {"mode": "pilot"}))
        _check("names mode 'pilot'" in r, "a leftover pilot DROPPED.json stops a sealed records run")
        r = sealed_try(lambda out: drops(out, {"prereg_sha256": "b" * 64}))
        _check("not the sealed plan's" in r, "a DROPPED.json of another plan stops a sealed records run")
        r = sealed_try(lambda out: drops(out, {"prereg_sha256": None}))
        _check("not the sealed plan's" in r, "a DROPPED.json without a plan sha256 stops a sealed records run")
        r = sealed_try(lambda out: drops(out, {"key": "gpt2-large"}))
        _check("key 'gpt2-large'" in r, "a DROPPED.json naming another model stops records")
    finally:
        C.word_sets = real_ws

    # end to end through files in the contract's format (smoke mode, made-up smoke-* keys)
    with tempfile.TemporaryDirectory() as td:
        out = Path(td)
        for i, (k, nz) in enumerate((("smoke-made--up-a", 0.3), ("smoke-made--up-b", 0.6),
                                     ("smoke-made--up-c", 8.0))):
            sim = _simulate(ref_S, DtS, nz, np.random.default_rng(100 + i))
            _write_made_up_text(out, k, ref_S, sim, wS, seed)
        _write_made_up_text(out, "smoke-made--up-d", ref_S, _simulate(ref_S, DtS, 0.3, np.random.default_rng(9)),
                            wS, seed, rows=64)
        de = C.stage_dir(out, "text", "smoke-made--up-e")
        de.mkdir(parents=True)
        C.write_json_atomic(de / "DROPPED.json", {"mode": "smoke", "key": "smoke-made--up-e", "repo": "made-up",
                                                  "reason": "out of memory at batch 1"})
        res = run_records(out, "smoke", seed, None, items_fn=reference_items)
        rd = C.stage_dir(out, "records")
        C.check_done(rd)
        mj = json.loads((rd / "meta.json").read_text(encoding="ascii"))
        _check(mj["dropped_text"] == {"smoke-made--up-e": "out of memory at batch 1"}
               and "smoke-made--up-e" not in mj["keys"] and len(mj["keys"]) == 4
               and json.loads((rd / "common.json").read_text(encoding="ascii"))["S"]["dropped_text"]
               == ["smoke-made--up-e"] and not (rd / "smoke-made--up-e.json").exists(),
               "a folder holding only DROPPED.json is listed as dropped; the other records succeed")
        cj = json.loads((rd / "common.json").read_text(encoding="ascii"))
        with np.load(rd / "smoke-made--up-a.npz", allow_pickle=False) as z:
            members = set(z.files)
            q2a = z["S|q2_raw"]
        need = {"S|" + m for m in ("D", "rating", "Q1", "q1_imputed", "q2_raw", "half1", "half2", "D_bin",
                                   "half1_bin", "half2_bin", "word_valid", "x0")}
        _check(need <= members and q2a.dtype == np.float32 and q2a.shape == (132,),
               "record npz holds every contract member, float32 on disk, K = 132 for S")
        _check(cj["S"]["entering"] == ["smoke-made--up-a", "smoke-made--up-b"] and cj["S"]["cells_kept"] == 132,
               f"common.json: noisy and budget-cut records do not enter; {cj['S']['cells_kept']} cells kept")
        sd = json.loads((rd / "smoke-made--up-d.json").read_text(encoding="ascii"))["sets"]["S"]
        _check(sd["diag"]["n_ran"] == 64 and not sd["g0t_pass"], "budget-cut smoke logits align at linspace rows")
        try:
            run_records(out, "smoke", seed, None, items_fn=reference_items)
            raise C.TviError("selftest: second run did not refuse")
        except Refused:
            _check(True, "a second run refuses to overwrite OUT/records")
        unf = Path(td) / "unfinished"
        _write_made_up_text(unf, "smoke-made--up-a", ref_S, _simulate(ref_S, DtS, 0.3, np.random.default_rng(2)),
                            wS, seed)
        du = C.stage_dir(unf, "text", "smoke-made--up-b")
        du.mkdir(parents=True)
        C.write_json_atomic(du / "prompt_hashes.json", {"seed": seed})
        try:
            run_records(unf, "smoke", seed, None, items_fn=reference_items)
            raise C.TviError("selftest: unfinished text folder accepted")
        except C.TviError as e:
            if "accepted" in str(e):
                raise
            ru = C.stage_dir(unf, "records")
            _check("neither DONE.json nor DROPPED.json" in str(e) and (not ru.is_dir() or not any(ru.iterdir())),
                   "a text folder with neither DONE.json nor DROPPED.json stops records; OUT/records stays empty")
        late = Path(td) / "late"
        _write_made_up_text(late, "smoke-made--up-a", ref_S, _simulate(ref_S, DtS, 0.3, np.random.default_rng(2)),
                            wS, seed)
        _write_made_up_text(late, "smoke-made--up-b", ref_S, _simulate(ref_S, DtS, 0.3, np.random.default_rng(3)),
                            wS, seed + 1)
        try:
            run_records(late, "smoke", seed, None, items_fn=reference_items)
            raise C.TviError("selftest: wrong seed accepted in run_records")
        except C.TviError as e:
            if "accepted" in str(e):
                raise
            rl = C.stage_dir(late, "records")
            _check(not rl.is_dir() or not any(rl.iterdir()),
                   "a record failing after an earlier key was built leaves OUT/records empty")
        bad = Path(td) / "other"
        sim = _simulate(ref_S, DtS, 0.3, np.random.default_rng(1))
        _write_made_up_text(bad, "smoke-x", ref_S, sim, wS, seed + 1)
        try:
            build_record(bad, "smoke-x", seed, {"S": wS}, items_fn=reference_items)
            raise C.TviError("selftest: wrong seed accepted")
        except C.TviError as e:
            if "accepted" in str(e):
                raise
            _check(True, "items rebuilt from another seed are refused (sidecar sha256)")
        print(f"  end-to-end: {res['keys']}")
    print("selftest PASS")
    return 0


# ------------------------------------------------------------------------------------------ main

def main() -> int:
    ap = argparse.ArgumentParser(description="tvi_records: text-arm outputs to records")
    ap.add_argument("--out")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--smoke", action="store_true")
    g.add_argument("--pilot", action="store_true")
    g.add_argument("--prereg", default=None)
    g.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    # meta keeps no local path: --out and --prereg are dropped (the plan appears as the seal dict)
    margs = {k: v for k, v in vars(a).items() if k not in ("out", "prereg")}
    try:
        if a.selftest:
            return selftest()
        if not a.out or not (a.smoke or a.pilot or a.prereg):
            ap.error("give --out OUT and one of --smoke, --pilot, --prereg PATH (or --selftest)")
        if a.prereg:
            info = C.assert_sealed(a.prereg)
            C.check_seed_accepted(info["seed"])
            res = run_records(a.out, "sealed", info["seed"], info, args=margs)
        else:
            res = run_records(a.out, "smoke" if a.smoke else "pilot", C.SMOKE_SEED, None, args=margs)
        print(f"[records] done: {len(res['keys'])} records, G0T count rule {res['G0T']}", flush=True)
        return 0
    except Refused as e:
        print(f"FAIL: {e}", file=sys.stderr)
        return 2
    except C.TviError as e:
        print(f"FAIL: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
