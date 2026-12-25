"""Text against insides, the second plan: exploratory readings and the negative control (set N only).

Nothing here enters a gate, a derived gate or a verdict string. Pure functions; no file is written.

Exploratory readings (rulings K1-12): per look (look 1 = stage 4, look 2 = stage 5) on set N, read from numbers
the locked scorer records anyway (stage 4: st[4]["result"]["per_set"]["N"]; stage 5: st[5]["look2"]["per_set"]
["N"]):
  X1 family signs: read iff F >= 6 text families have an own cell; holds iff the sign-flip p equals its least
     value 2^-F (every family mean of E on the own cells is positive) and the bootstrap lower bound G2_lb of
     own-minus-other is above 0.
  X2 siblings: the gate G3 of the look as recorded (exact within-family p_B <= 0.025 and G3_lb > 0).
  X3 twins: read iff at least 4 twin pairs are testable; holds iff every testable crossover X is above 0 and
     the pooled lower bound G3b_lb is above 0.
  A reading "holds_at_one_look" if it holds at look 1 or at look 2.

E is the locked residual of R3 (tvi_stats.resid_R, called by tvi_score.part_b_tests): the fit is made on the
off-family cells only (text row m, hidden column k with fam(m) != fam(k)) with a constant, row and column
effects, the one-degree interaction r_m c_k of the additive fit, the instruct, size and size-distance
products, one reliability term per hidden column and the leading singular term of the remainder; E = P minus
that fit on every cell. The own cells (m, m) and the sibling cells are not fitted, so E there is the part of P
the off-family structure does not predict.

Negative control (rulings K1-13, K2-5): look 1, set N, test parts only, no bootstrap. Decoy d = 1..K draws one
permutation of the 96 anchors of N within their kinds from C.rng(seed, 1, 9, d), where seed is the scoring seed:
the EARLIER plan's seal seed (ruling K2-1); stratum 9 is used nowhere in the locked code. The permutation
relabels the TEXT side of every entering record: the cell vector t moves (cell (a, b) takes the values of cell
(pi(a), pi(b))); the covariates x0 stay with their cells (they are built from the words and the tokenizer,
tvi_records.x0); the hidden side and the pools stay. Per decoy: P
(tvi_score.observed_P), E and the tests (tvi_score.part_b_tests), own-minus-other (tvi_stats.own_minus_other)
and the twin crossovers (tvi_stats.twin_crossover) of the pairs stage 4 lists as testable. Decoy 0 is the
identity and must reproduce stage 4's record of N to 1e-9 in every one of these checks: the family means, F, T,
p, B, p_B, own-minus-other, the twin crossovers X, and the whole matrices P and E (when the record holds them);
one failed check makes the control not computed ("replication check failed"). Decoys 0 and 1 also compute P by
the slow reference (tvi_stats); a failed reference check makes the control not computed (extras-stats F3). The
record holds K (decoys asked for) and n (decoys completed). A decoy that raises the scorer's own TviError is
skipped, counted in n_decoy_errors (the leading 10 in decoy_errors) and left out of n; any other exception in a
decoy makes the whole control not computed (ruling K3-14). Every rate is a count over n.

What the ranks of the real values among the decoys (p_word) can show: a decoy breaks EVERY link between the text
records and the hidden states on N within kinds (the shared map and the family factors too), so a real value
above most decoys says only that SOME link between text and hidden states exists on N within kinds. It is not a
sign of the own axis. Only the rates of the test parts on decoys, beside their nominal levels, bear on the
readings. p_word = (1 + ge + nonfinite) / (n + 1) (ruling K3-14): n = decoys completed, ge = completed decoys
whose value is finite and at least the real value, nonfinite = completed decoys whose value is not finite (each
counts as at least as large: conservative).

Failures (ruling K2-4): MemoryError and OSError raised anywhere in compute() (the readings, the control, a decoy)
propagate: the scoring aborts (exit 4, no receipt) and is resumable. A broken worker pool is in the same class,
but nothing here uses a pool. Every other Exception is recorded (computable false, with its class and message)
and the receipt goes on; the scorer passes every recorded text through its scrub (no local path, ruling K3-14).

    python -B tvi_kinds_extras.py --selftest

Ids such as K3-1 name the lead's working notes of this plan's build, which are not in the repository; the plan's
text is the authority.
"""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys                                # noqa: E402
from pathlib import Path                  # noqa: E402


def _locked_dir() -> Path:
    """The folder that holds tvi_score.py: next to this file, else the environment variable TVI_LOCKED_DIR."""
    here = Path(__file__).resolve().parent
    if (here / "tvi_score.py").is_file():
        return here
    env = os.environ.get("TVI_LOCKED_DIR")
    if env and (Path(env) / "tvi_score.py").is_file():
        return Path(env).resolve()
    raise ImportError("tvi_kinds_extras: no tvi_score.py next to this file or in TVI_LOCKED_DIR")


LOCKED_DIR = _locked_dir()
if str(LOCKED_DIR) not in sys.path:
    sys.path.insert(0, str(LOCKED_DIR))

import concurrent.futures                 # noqa: E402
import hashlib                            # noqa: E402
import json                               # noqa: E402
import math                               # noqa: E402
import multiprocessing                    # noqa: E402
import time                               # noqa: E402

import numpy as np                        # noqa: E402

import tvi_common as C                    # noqa: E402
import tvi_stats as S                     # noqa: E402
import tvi_score as T                     # noqa: E402

TviError = C.TviError

# ------------------------------------------------------------------------------------------ constants

SET = "N"
K_CTRL = 1000                   # decoys of the negative control
CTRL_STRATUM = 9                # C.rng(seed, SET_INDEX["N"], 9, d): a stratum the locked code never uses
X1_MIN_FAMILIES = 6
X3_MIN_PAIRS = 4
X2_LEVEL = T.G3_ALPHA           # 0.025, the G3 level
P_TOL = 1e-9                    # p <= 2^-F * (1 + P_TOL)
REPL_TOL = 1e-9                 # decoy 0 against stage 4
CHECK_DECOYS = (0, 1)           # decoys whose P is also computed by the slow reference (tvi_stats)
PROGRESS_EVERY = 50             # ruling K4-5: one progress line per 50 decoys, to stdout only, in no record
QUANTILES = (0.5, 0.9, 0.95, 0.99)
CONF = 0.95
LOOKS = ((1, 4, "result"), (2, 5, "look2"))

if CTRL_STRATUM in C.STRATA.values():
    raise ImportError(f"stratum {CTRL_STRATUM} is a locked stratum: {C.STRATA}")

NOTE_EXPLORATORY = ("exploratory reading: no gate, no verdict; a pointer for a later test, not a finding")
NOTE_CONTROL = ("negative control on decoys (anchors of N relabelled within kinds on the text side); "
                "reported only, no gate, no verdict")
NOTE_RANKS = ("the ranks of the real values among the decoys (p_word) say only that some link between text and "
              "hidden states exists on N within kinds (a decoy breaks every link, the shared map too); they are not "
              "a sign of the own axis")
# Not recorded as an extras failure: the scoring aborts and is resumable (ruling K2-4; the core's abort classes).
ABORT_CLASSES = (MemoryError, OSError, concurrent.futures.BrokenExecutor, multiprocessing.ProcessError)


# ------------------------------------------------------------------------------------------ small helpers

def _num(x):
    """float, or None for None and non-finite values."""
    if x is None:
        return None
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _stage(st: dict, n: int):
    if st is None:
        return None
    if n in st:
        return st[n]
    return st.get(str(n))


def _exc(e: BaseException) -> str:
    return f"{type(e).__name__}: {e}"


def json_ready(obj):
    """JSON-safe copy (tvi_score._clean: numpy to Python, non-finite floats to None) that json.dumps accepts with
    allow_nan=False."""
    out = T._clean(obj)
    json.dumps(out, allow_nan=False)
    return out


def clopper_pearson(k: int, n: int, conf: float = CONF) -> list:
    """Two-sided Clopper-Pearson interval [lo, hi] of a binomial share k/n."""
    from scipy.stats import beta
    k, n = int(k), int(n)
    if n < 1 or not 0 <= k <= n:
        raise TviError(f"clopper_pearson: k {k}, n {n}")
    a = (1.0 - float(conf)) / 2.0
    lo = 0.0 if k == 0 else float(beta.ppf(a, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1.0 - a, k + 1, n - k))
    return [lo, hi]


# ------------------------------------------------------------------------------------------ readings

def look_record(stage, n: int, key: str) -> tuple:
    """(record of set N at this look, None) or (None, reason)."""
    if stage is None:
        return None, f"stage {n} output is missing"
    if not stage.get("computable"):
        return None, f"stage {n} was not computable: {stage.get('reason')}"
    rec = ((stage.get(key) or {}).get("per_set") or {}).get(SET)
    if rec is None:
        return None, f"stage {n} holds no record of set {SET}"
    return rec, None


def reading_x1(look: dict) -> dict:
    """X1 family signs at one look."""
    out = {"name": "family signs", "read": False, "holds": False}
    sg = look.get("signflip")
    if not sg:
        out["reason"] = look.get("reason") or "the look records no sign flip"
        return out
    F = int(sg.get("F") or 0)
    A_F = [_num(a) for a in (sg.get("A_F") if sg.get("A_F") is not None else [])]
    p, t_, lb = _num(sg.get("p")), _num(sg.get("T")), _num(look.get("G2_lb"))
    nominal = 2.0 ** -F if F > 0 else None
    out.update(F=F, families=list(sg.get("families") or []), family_means=A_F,
               n_positive=sum(1 for a in A_F if a is not None and a > 0), T=t_, p=p, nominal=nominal, G2_lb=lb)
    if F < X1_MIN_FAMILIES:
        out["reason"] = f"{F} text families with an own cell, under {X1_MIN_FAMILIES}"
        return out
    out["read"] = True
    test = bool(p is not None and p <= nominal * (1.0 + P_TOL))
    out["test_part_holds"] = test
    out["holds"] = bool(test and lb is not None and lb > 0)
    out["reason"] = None if out["holds"] else ("p above 2^-F" if not test else "G2_lb is not above 0")
    return out


def reading_x2(look: dict) -> dict:
    """X2 siblings at one look: the gate G3 of the look as recorded."""
    out = {"name": "siblings", "read": False, "holds": False, "level": X2_LEVEL}
    p_b, lb = _num(look.get("p_B")), _num(look.get("G3_lb"))
    out.update(p_B=p_b, G3_lb=lb, B=_num(look.get("B")), nominal=X2_LEVEL,
               n_perm=(look.get("enum_B") or {}).get("n_perm"))
    if p_b is None:
        out["reason"] = (look.get("enum_B") or {}).get("reason") or look.get("reason") or "no exact p_B recorded"
        return out
    out["read"] = True
    mine = bool(p_b <= X2_LEVEL and lb is not None and lb > 0)
    out["test_part_holds"] = bool(p_b <= X2_LEVEL)
    out["holds"] = bool(look.get("G3"))
    out["recorded_G3_agrees"] = bool(mine == out["holds"])
    out["reason"] = None if out["holds"] else ("p_B above the level" if p_b > X2_LEVEL else "G3_lb is not above 0")
    return out


def reading_x3(look: dict) -> dict:
    """X3 twins at one look."""
    out = {"name": "twins", "read": False, "holds": False}
    tp = [str(p) for p in (look.get("testable_pairs") or [])]
    tw = look.get("twin") or {}
    xs = {p: _num((tw.get(p) or {}).get("X")) for p in tp}
    xlb = {p: _num((tw.get(p) or {}).get("X_lb")) for p in tp}
    lb = _num(look.get("G3b_lb"))
    out.update(pairs=tp, X=xs, X_lb=xlb, n_positive=sum(1 for v in xs.values() if v is not None and v > 0),
               nominal=(2.0 ** -len(tp)) if tp else None, G3b_lb=lb, G3b_set=bool(look.get("G3b_set")))
    if len(tp) < X3_MIN_PAIRS:
        out["reason"] = f"{len(tp)} testable twin pairs, under {X3_MIN_PAIRS}"
        return out
    out["read"] = True
    test = all(v is not None and v > 0 for v in xs.values())
    out["test_part_holds"] = bool(test)
    out["holds"] = bool(test and lb is not None and lb > 0)
    out["reason"] = None if out["holds"] else ("a testable crossover is not above 0" if not test
                                                else "G3b_lb is not above 0")
    return out


READINGS = (("X1", reading_x1), ("X2", reading_x2), ("X3", reading_x3))


def readings(st4, st5) -> dict:
    """The three exploratory readings at both looks. st4, st5: the stage outputs (in memory or read back)."""
    looks = {}
    for look, n, key in LOOKS:
        looks[look] = look_record(st4 if n == 4 else st5, n, key)
    out = {"computable": True, "set": SET, "note": NOTE_EXPLORATORY}
    for name, fn in READINGS:
        rec = {}
        for look, (r, why) in looks.items():
            if r is None:
                rec[f"look{look}"] = {"read": False, "holds": False, "reason": why}
            else:
                rec[f"look{look}"] = fn(r)
        rec["name"] = rec["look1"].get("name") or rec["look2"].get("name") or name
        rec["read_at_one_look"] = bool(rec["look1"].get("read") or rec["look2"].get("read"))
        rec["holds_at_one_look"] = bool(rec["look1"].get("holds") or rec["look2"].get("holds"))
        out[name] = rec
    return json_ready(out)


# ------------------------------------------------------------------------------------------ relabelling

def decoy_perm(seed: int, d: int) -> np.ndarray:
    """Anchor permutation of decoy d: identity for d = 0, else one uniform within-kind permutation of the 96
    anchors (tvi_stats.within_kind_perms) from C.rng(seed, SET_INDEX["N"], CTRL_STRATUM, d)."""
    if int(d) == 0:
        return np.arange(C.NB, dtype=np.int64)
    g = C.rng(int(seed), C.SET_INDEX[SET], CTRL_STRATUM, int(d))
    return S.within_kind_perms(g, 1, C.NB)[0].astype(np.int64)


def relabel(anchor_perm, pairs) -> np.ndarray:
    """Cell permutation idx of an anchor permutation pi: the decoy value of cell c = (a, b) is the value of cell
    (pi(a), pi(b)), so a decoy vector is v[idx]. pi must keep every anchor in its kind; every relabelled cell
    must be one of pairs (the kept cells)."""
    pi = np.asarray(anchor_perm, dtype=np.int64)
    pairs = np.asarray(pairs, dtype=np.int64)
    n = pi.size
    if pi.ndim != 1 or not np.array_equal(np.sort(pi), np.arange(n)):
        raise TviError("relabel: the anchor map is not a permutation")
    if np.any(pi // C.GROUP != np.arange(n) // C.GROUP):
        raise TviError("relabel: the anchor map moves an anchor out of its kind")
    if pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.size == 0 or pairs.max() >= n or pairs.min() < 0:
        raise TviError(f"relabel: pairs of shape {pairs.shape} for {n} anchors")
    lut = np.full((n, n), -1, dtype=np.int64)
    lut[pairs[:, 0], pairs[:, 1]] = np.arange(pairs.shape[0])
    lut[pairs[:, 1], pairs[:, 0]] = np.arange(pairs.shape[0])
    idx = lut[pi[pairs[:, 0]], pi[pairs[:, 1]]]
    if np.any(idx < 0):
        raise TviError(f"relabel: {int((idx < 0).sum())} relabelled cells are not kept cells")
    if np.unique(idx).size != idx.size:
        raise TviError("relabel: the cell map is not one to one")
    return idx


# ------------------------------------------------------------------------------------------ control core

def _prepare(inp: dict, look: dict) -> dict:
    """Everything of set N that does not depend on the relabelling, built as tvi_score._score_q2_set does."""
    d, tk, hk = T._set_rows(inp, SET)
    strict = bool(inp.get("strict", True))
    if strict and d.get("rho_t") is None:
        raise TviError("control: strict mode needs rho_t")
    fam, idx = T._fam_idx(inp, list(set(tk) | set(hk)))
    Tm = np.asarray(d["t"], dtype=np.float64)
    X0 = np.asarray(d["x0"], dtype=np.float64)
    pairs = np.asarray(d["pairs"], dtype=np.int64)
    spec = d["spec"] if "spec" in d else T.family_spec(d["h"], tk, hk, fam, idx, strict)
    M = len(tk)
    if Tm.shape[0] != M or X0.shape[:2] != Tm.shape or pairs.shape != (Tm.shape[1], 2):
        raise TviError(f"control: shapes t {Tm.shape} x0 {X0.shape} pairs {pairs.shape}")
    rfam = [fam[m] for m in tk]
    cfam = [fam[k] for k in hk]
    diag = np.array([hk.index(m) if m in hk else -1 for m in tk], dtype=np.int64)
    ir, sr = T.row_covariates(inp, tk)
    ic, sc = T.row_covariates(inp, hk)
    a_row = T.rel_covariate(d["rho_t"]) if d.get("rho_t") is not None else None
    twins = inp.get("twins") or [(p, i, b) for p, (i, b) in C.TWIN_PAIRS.items()]
    tp = [str(p) for p in (look.get("testable_pairs") or [])]
    tix = []
    for p in tp:
        hit = [(i, b) for q, i, b in twins if str(q) == p]
        if not hit:
            raise TviError(f"control: testable pair {p} is not a twin pair of the input")
        i, b = hit[0]
        if not (i in tk and b in tk and i in hk and b in hk):
            raise TviError(f"control: testable pair {p} lacks a row or a column")
        tix.append((tk.index(i), tk.index(b), hk.index(i), hk.index(b)))
    return {"tk": tk, "hk": hk, "T": Tm, "X0": X0, "pairs": pairs, "spec": spec, "rfam": rfam, "cfam": cfam,
            "diag": diag, "cov": (ir, ic, sr, sc, a_row), "pairs_tp": tp, "twin_ix": tix}


def decoy_stats(prep: dict, idx, check: bool = False) -> dict:
    """The test parts of one relabelling idx (a cell permutation; None = identity)."""
    if idx is None:
        Td, Xd = prep["T"], prep["X0"]
    else:
        Td, Xd = prep["T"][:, idx], prep["X0"]          # x0 stays with its cell (contract change of 10:00Z)
    P = T.observed_P(Td, Xd, prep["spec"], check=check)
    diag, rfam, cfam = prep["diag"], prep["rfam"], prep["cfam"]
    pbt = T.part_b_tests(P, diag, rfam, cfam, prep["cov"])
    E, sg, eb = pbt["E"], pbt["signflip"], pbt["enum_B"]
    rows_own = bool(np.any(diag >= 0))
    omo = S.own_minus_other(P, diag, rfam, cfam)[0] if rows_own else None
    xs = [S.twin_crossover(E, *ix) for ix in prep["twin_ix"]]
    return {"P": P, "E": E, "F": int(sg["F"]) if sg else 0, "A_F": np.asarray(sg["A_F"]) if sg else None,
            "T": sg["T"] if sg else None, "p": sg["p"] if sg else None, "B": eb["obs"] if eb else None,
            "p_B": eb["p_exact"] if eb else None, "X": xs, "omo": omo}


def _close(a, b, tol: float = REPL_TOL) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))


def _close_mat(a, b, tol: float = REPL_TOL) -> tuple:
    """(agrees, largest difference) of two matrices; None entries (non-finite in a stage file) must match."""
    A = np.asarray(a, dtype=np.float64)
    Bm = np.array([[np.nan if v is None else v for v in row] for row in b], dtype=np.float64) \
        if isinstance(b, list) else np.asarray(b, dtype=np.float64)
    if A.shape != Bm.shape:
        return False, None
    fa, fb = np.isfinite(A), np.isfinite(Bm)
    if not np.array_equal(fa, fb):
        return False, None
    diff = float(np.abs(A[fa] - Bm[fa]).max()) if fa.any() else 0.0
    scale = max(1.0, float(np.abs(Bm[fb]).max()) if fb.any() else 1.0)
    return bool(diff <= tol * scale), diff


def replication(d0: dict, look: dict, prep: dict) -> dict:
    """Decoy 0 against the stage-4 record of N: family means, F, T, p, B, p_B, own-minus-other, twin X, and P and
    E when the record holds them."""
    sg = look.get("signflip") or {}
    checks = {}
    fm_rec = [_num(a) for a in (sg.get("A_F") if sg.get("A_F") is not None else [])]
    fm_new = [] if d0["A_F"] is None else [float(a) for a in d0["A_F"]]
    checks["family_means"] = bool(len(fm_rec) == len(fm_new) and all(_close(a, b) for a, b in zip(fm_new, fm_rec)))
    checks["F"] = bool(int(sg.get("F") or 0) == d0["F"])
    checks["T"] = _close(d0["T"], _num(sg.get("T")))
    checks["p"] = _close(d0["p"], _num(sg.get("p")))
    checks["B"] = _close(d0["B"], _num(look.get("B")))
    checks["p_B"] = _close(d0["p_B"], _num(look.get("p_B")))
    checks["own_minus_other"] = _close(d0["omo"], _num(look.get("own_minus_other")))
    tw = look.get("twin") or {}
    checks["twin_X"] = bool(all(_close(x, _num((tw.get(p) or {}).get("X"))) for p, x in zip(prep["pairs_tp"],
                                                                                          d0["X"])))
    diffs = {}
    for key in ("P", "E"):
        if look.get(key) is not None:
            ok, df = _close_mat(d0[key], look[key])
            checks[key] = ok
            diffs[key] = df
    return {"ok": bool(all(checks.values())), "checks": checks, "largest_matrix_difference": diffs,
            "tolerance": REPL_TOL}


def _quant(vals: list) -> dict:
    v = np.asarray([x for x in vals if x is not None and math.isfinite(x)], dtype=np.float64)
    if v.size == 0:
        return {"n": 0, "reason": "no finite decoy value"}
    out = {"n": int(v.size)}
    for q in QUANTILES:
        out[f"q{q}"] = float(np.quantile(v, q))
    out["max"] = float(v.max())
    return out


def _rank(real, vals: list) -> dict:
    """Ruling K3-14: vals holds one value per completed decoy (None for a value that is not finite); p_word =
    (1 + ge + nonfinite) / (n + 1) with n = len(vals), the decoys completed: a value that is not finite counts as
    at least as large as the real one."""
    n = len(vals)
    if real is None or n == 0:
        return {"real": _num(real), "p_word": None, "reason": "no real value or no decoy completed"}
    fin = [x for x in vals if x is not None and math.isfinite(x)]
    ge = sum(1 for x in fin if x >= real)
    nonfinite = n - len(fin)
    return {"real": float(real), "n_decoys_ge": int(ge), "n_nonfinite": int(nonfinite), "n": int(n),
            "p_word": (1.0 + ge + nonfinite) / (n + 1.0)}


def _rate(name: str, read: bool, why, holds: list, nominal) -> dict:
    out = {"name": name, "read": bool(read), "nominal": nominal}
    if not read:
        out.update(count=None, n=None, rate=None, interval=None, void=None, reason=why)
        return out
    n, k = len(holds), int(sum(1 for h in holds if h))
    ci = clopper_pearson(k, n) if n else None
    out.update(count=k, n=n, rate=(k / n) if n else None, interval=ci, conf=CONF,
               void=bool(ci is not None and nominal is not None and ci[0] > 2.0 * nominal),
               void_rule="the interval's lower end lies above twice the nominal rate", reason=None)
    return out


def _progress(line: str, log=None) -> None:
    """Ruling K4-5: a progress line of the control (one per PROGRESS_EVERY decoys, a sign of life for the lead
    looking for a hang). It goes to stdout only (or to the caller's log, a test harness) and enters no record."""
    if log is not None:
        log(line)
    else:
        print(line, file=sys.stdout, flush=True)


def control_from_inp(inp: dict, stage4_look: dict, seed: int, k: int = K_CTRL, check_decoys=CHECK_DECOYS,
                     log=None) -> dict:
    """The negative control on a q2 input record (as tvi_score._q2_inp builds it; only set N is used) and the
    stage-4 record of N. Deterministic for a given seed. Not computable (returned with the reason) when decoy 0
    does not replicate the record or the reference check of decoy 0 or 1 fails; a TviError of any other decoy
    skips that decoy; any other exception propagates (compute() records it: the control is not computed). Every
    PROGRESS_EVERY decoys one progress line goes to stdout (or log), never into the record (ruling K4-5)."""
    t0 = time.time()
    k = int(k)
    if k < 1:
        raise TviError(f"control: k = {k}")
    look = stage4_look
    if not look or look.get("signflip") is None:
        raise TviError("control: the stage-4 record of N has no sign flip (no own cell or not gated)")
    prep = _prepare(inp, look)
    if prep["pairs"].shape[0] != T._cells_of(SET).shape[0]:
        raise TviError(f"control: {prep['pairs'].shape[0]} kept cells; the relabelling needs every within-kind cell")
    d0 = decoy_stats(prep, relabel(decoy_perm(seed, 0), prep["pairs"]), check=0 in check_decoys)
    rep = replication(d0, look, prep)
    base = {"set": SET, "look": 1, "note": NOTE_CONTROL, "K": k, "stratum": CTRL_STRATUM,
            "stream": f"C.rng(seed, {C.SET_INDEX[SET]}, {CTRL_STRATUM}, d), d = 1..K",
            "n_rows": len(prep["tk"]), "n_columns": len(prep["hk"]), "n_cells": int(prep["pairs"].shape[0]),
            "replication": rep}
    if not rep["ok"]:
        return json_ready(dict(base, computable=False, n=0, reason="replication check failed"))
    F, npairs = d0["F"], len(prep["twin_ix"])
    x1_read, x2_read, x3_read = F >= X1_MIN_FAMILIES, d0["p_B"] is not None, npairs >= X3_MIN_PAIRS
    nom1 = 2.0 ** -F if F > 0 else None
    h1, h2, h3, tv, ov, bv, errs = [], [], [], [], [], [], []
    hsh = hashlib.sha256()
    t1 = time.time()
    for d in range(1, k + 1):
        pi = decoy_perm(seed, d)
        hsh.update(pi.astype("<i2").tobytes())
        try:
            r = decoy_stats(prep, relabel(pi, prep["pairs"]), check=d in check_decoys)
        except TviError as e:
            if d in check_decoys:               # a failed reference check is not a skipped decoy (extras-stats F3)
                try:
                    decoy_stats(prep, relabel(pi, prep["pairs"]), check=False)
                except TviError:
                    pass                        # the decoy fails without the check too: an ordinary decoy error
                else:
                    return json_ready(dict(base, computable=False, n=0,
                                           reason=f"the reference check of decoy {d} failed: {_exc(e)}"))
            errs.append({"decoy": d, "error": _exc(e)})
            if d % PROGRESS_EVERY == 0:         # the progress line also when this decoy raised (ruling K5-11 d)
                _progress(f"[control] decoy {d} of {k} done, {time.time() - t1:.1f} s", log)
            continue
        if x1_read:
            h1.append(bool(r["F"] == F and r["p"] is not None and r["p"] <= nom1 * (1.0 + P_TOL)))
        if x2_read:
            h2.append(bool(r["p_B"] is not None and r["p_B"] <= X2_LEVEL))
        if x3_read:
            h3.append(bool(all(x > 0 for x in r["X"])))
        tv.append(_num(r["T"]))
        ov.append(_num(r["omo"]))
        bv.append(_num(r["B"]))
        if d % PROGRESS_EVERY == 0:
            _progress(f"[control] decoy {d} of {k} done, {time.time() - t1:.1f} s", log)
    secs_loop = time.time() - t1
    if len(errs) == k:
        return json_ready(dict(base, computable=False, n=0, reason="no decoy completed", decoy_errors=errs[:10],
                               n_decoy_errors=len(errs)))
    n_done = k - len(errs)
    out = dict(base, computable=True, reason=None, n=n_done,
               decoys_completed=n_done, decoy_errors=errs[:10], n_decoy_errors=len(errs),
               perm_sha256=hsh.hexdigest(),
               real={"F": F, "families_with_own_cell": F, "T": _num(d0["T"]), "p": _num(d0["p"]),
                     "B": _num(d0["B"]), "p_B": _num(d0["p_B"]), "own_minus_other": _num(d0["omo"]),
                     "twin_pairs": prep["pairs_tp"], "twin_X": [float(x) for x in d0["X"]]},
               X1=_rate("family signs", x1_read, f"{F} families, under {X1_MIN_FAMILIES}", h1, nom1),
               X2=_rate("siblings", x2_read, "no row has a sibling column", h2, X2_LEVEL),
               X3=_rate("twins", x3_read, f"{npairs} testable pairs, under {X3_MIN_PAIRS}", h3,
                        (2.0 ** -npairs) if npairs else None),
               quantiles={"T": _quant(tv), "own_minus_other": _quant(ov), "B": _quant(bv)},
               ranks={"T": _rank(_num(d0["T"]), tv), "own_minus_other": _rank(_num(d0["omo"]), ov),
                      "B": _rank(_num(d0["B"]), bv)},
               ranks_note=NOTE_RANKS,
               test_parts_real={"X1": bool(x1_read and d0["p"] is not None and d0["p"] <= nom1 * (1.0 + P_TOL)),
                                "X2": bool(x2_read and d0["p_B"] <= X2_LEVEL),
                                "X3": bool(x3_read and all(x > 0 for x in d0["X"]))},
               seconds=round(time.time() - t0, 3),
               seconds_per_decoy=round(secs_loop / k, 5))
    if any(out[x]["read"] and out[x]["n"] != n_done for x in ("X1", "X2", "X3")):
        raise TviError("control: a read part counts over a number other than the decoys completed")
    return json_ready(out)


def control(W, st: dict, k: int = K_CTRL, log=None) -> dict:
    """The negative control of a scoring run: the q2 input of N built as tvi_score._q2_inp builds it (records,
    hidden vectors at 0.66), the stage-4 record of N, the seed of the world (in the sealed scoring the earlier
    plan's seal seed, ruling K2-1), stratum 9."""
    st1, st2, st4 = _stage(st, 1), _stage(st, 2), _stage(st, 4)
    look, why = look_record(st4, 4, "result")
    if look is None:
        raise TviError(f"control: {why}")
    if st1 is None or st2 is None:
        raise TviError("control: stage 1 or stage 2 output is missing")
    inp = T._q2_inp(W, [SET], st1, st2)
    return control_from_inp(inp, look, W.seed, k, log=log)


def compute(W, st: dict, k_ctrl: int = K_CTRL, log=None) -> dict:
    """{"exploratory": ..., "control": ...}. Ruling K2-4: an abort class (MemoryError, OSError; a broken worker
    pool too, though nothing here uses one) is re-raised, so the scoring aborts (exit 4, no receipt) and can be
    resumed; every other Exception of either part is recorded (computable false, its class and message) and the
    receipt goes on (ruling K1-13). The scorer scrubs every recorded text before the receipt (ruling K3-14)."""
    out = {}
    try:
        out["exploratory"] = readings(_stage(st, 4), _stage(st, 5))
    except Exception as e:                       # noqa: BLE001 - recorded unless an abort class
        if isinstance(e, ABORT_CLASSES):
            raise
        out["exploratory"] = {"computable": False, "reason": _exc(e), "class": type(e).__name__}
    try:
        out["control"] = control(W, st, k_ctrl, log=log)
    except Exception as e:                       # noqa: BLE001 - recorded unless an abort class
        if isinstance(e, ABORT_CLASSES):
            raise
        out["control"] = {"computable": False, "reason": _exc(e), "class": type(e).__name__}
    return json_ready(out)


# ------------------------------------------------------------------------------------------ selftest

ENTERING_N = ("Qwen2.5-0.5B", "Qwen2.5-0.5B-base", "Qwen2.5-1.5B", "Qwen2.5-1.5B-base", "Qwen2.5-3B",
              "Qwen2.5-3B-base", "Llama-3.2-1B", "Llama-3.2-3B", "Llama-3.2-3B-base", "gemma-2-2b",
              "SmolLM2-1.7B", "OLMo-2-1B", "granite-3.1-2b")
TESTABLE = {"1": {"testable": True}, "2": {"testable": True}, "3": {"testable": True},
            "4": {"testable": False}, "5": {"testable": True}}


def made_up_inp(g, own: float = 0.0, text_keys=ENTERING_N, hidden_keys=None, n_boot: int = 40,
                seed: int = C.SMOKE_SEED) -> dict:
    """A q2 input of set N in the layout of the run (13 rows, 6 text families, 20 hidden columns, 528 cells):
    shared map, family factors, a residual per model that the text record of the same model carries with
    weight own, made-up surface covariates. No word is involved."""
    hk = list(hidden_keys or C.KEYS)
    tk = list(text_keys)
    cells = T._cells_of(SET)
    K = cells.shape[0]
    mask = np.ones(K, dtype=bool)
    s0 = g.standard_normal(K)
    phi = {f: g.standard_normal(K) for f in C.FAMILIES}
    res = {k: g.standard_normal(K) for k in C.KEYS}
    for i, b in C.TWIN_PAIRS.values():
        res[b] = 0.5 * res[i] + math.sqrt(0.75) * res[b]
    H = [S.q2_transform(0.7 * s0 + 0.35 * phi[C.FAMILY_OF[k]] + 0.6 * res[k], SET, mask, cells) for k in hk]
    Tr = [S.q2_transform(0.5 * s0 + 0.2 * phi[C.FAMILY_OF[m]] + own * res[m] + g.standard_normal(K), SET, mask,
                         cells) for m in tk]
    x0 = g.standard_normal((K, 5))
    return {"text_keys": tk, "hidden_keys": hk, "seed": int(seed), "n_boot": int(n_boot), "gated": [SET],
            "testable": {p: dict(v) for p, v in TESTABLE.items()}, "strict": True,
            "sets": {SET: {"text_keys": tk, "hidden_keys": hk, "t": np.stack(Tr), "h": np.stack(H),
                           "x0": np.broadcast_to(x0[None], (len(tk), K, 5)).copy(), "pairs": cells,
                           "rho_t": g.uniform(0.5, 0.9, len(tk))}}}


def stages_from(inp: dict) -> tuple:
    """(stage 4, stage 5) in memory from score_q2 at looks 1 and 2 on one input (a test stand-in for look 2)."""
    r1, r2 = T.score_q2(inp, 1), T.score_q2(inp, 2)
    st4 = {"stage": 4, "look": 1, "computable": True, "result": T._strip_q2(r1)}
    st5 = {"stage": 5, "computable": True, "look2": T._strip_q2(r2)}
    return st4, st5


def _readback(obj):
    return json.loads(json.dumps(T._clean(obj), allow_nan=False))


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise TviError(f"selftest: {msg}")
    print(f"  ok  {msg}", flush=True)


def _no_numpy(o) -> bool:
    if isinstance(o, dict):
        return all(isinstance(k, str) and _no_numpy(v) for k, v in o.items())
    if isinstance(o, list):
        return all(_no_numpy(v) for v in o)
    if isinstance(o, float):
        return math.isfinite(o) and type(o) is float
    return o is None or type(o) in (bool, int, str)


class _StubW:
    seed = 7

    def records(self):
        raise TviError("stub world has no records")


class _FakeW:
    """The few World members tvi_score._q2_inp reads, filled from a made-up q2 input (Q2 vectors stand in for the
    raw records: the Q2 transform of a Q2 vector is the vector itself)."""

    def __init__(self, inp: dict, seed: int):
        d = inp["sets"][SET]
        self.seed, self.strict, self.n_boot = int(seed), True, int(inp["n_boot"])
        self.fam = {k: C.FAMILY_OF[k] for k in C.KEYS}
        self.idx = {m.key: m.index for m in C.MODELS}
        self.twins = [(p, i, b) for p, (i, b) in C.TWIN_PAIRS.items()]
        self.gated = (SET,)
        self.read = {k: 1 for k in C.KEYS}
        self._h = {k: np.asarray(d["h"][j]) for j, k in enumerate(d["hidden_keys"])}
        self._rec = {"masks": {SET: np.ones(d["pairs"].shape[0], dtype=bool)},
                     "arrs": {k: {f"{SET}|q2_raw": np.asarray(d["t"][i]), f"{SET}|x0": np.asarray(d["x0"][i])}
                              for i, k in enumerate(d["text_keys"])}}

    def inp_base(self) -> dict:
        return {"seed": self.seed, "fam": self.fam, "idx": self.idx, "twins": self.twins, "strict": self.strict,
                "n_boot": self.n_boot, "gated": list(self.gated),
                "instruct": {m.key: m.instruct for m in C.MODELS}, "n_params": {m.key: m.n_params for m in C.MODELS}}

    def records(self) -> dict:
        return self._rec

    def hvec(self, k: str, s: str, l: int) -> np.ndarray:
        return self._h[k]


def _fake_stages(inp: dict) -> tuple:
    d = inp["sets"][SET]
    st1 = {"stage": 1, "per_set": {SET: {"q2_entering": list(d["text_keys"]),
                                         "rho_t": {k: float(r) for k, r in zip(d["text_keys"], d["rho_t"])}}}}
    st2 = {"stage": 2, "twins": inp["testable"], "hidden_ok": {SET: list(d["hidden_keys"])},
           "half_rel": {k: {SET: 0.9} for k in d["hidden_keys"]}}
    return st1, st2


def selftest() -> int:
    t_all = time.time()
    print("tvi_kinds_extras selftest", flush=True)
    # Clopper-Pearson
    lo, hi = clopper_pearson(0, 10)
    _check(lo == 0.0 and abs(hi - (1 - 0.025 ** 0.1)) < 1e-12, "Clopper-Pearson k = 0 upper end 1 - 0.025^(1/n)")
    lo, hi = clopper_pearson(10, 10)
    _check(hi == 1.0 and abs(lo - 0.025 ** 0.1) < 1e-12, "Clopper-Pearson k = n lower end 0.025^(1/n)")
    lo, hi = clopper_pearson(5, 10)
    _check(abs(lo - 0.187086) < 1e-5 and abs(hi - 0.812914) < 1e-5 and abs(lo + hi - 1) < 1e-12,
           "Clopper-Pearson 5 of 10 = [0.1871, 0.8129], symmetric")
    lo, hi = clopper_pearson(25, 1000)
    _check(lo < 0.025 < hi and 0.016 < lo < 0.017 and 0.036 < hi < 0.037, "Clopper-Pearson 25 of 1000")
    try:
        clopper_pearson(3, 2)
        _check(False, "Clopper-Pearson refuses k > n")
    except TviError:
        _check(True, "Clopper-Pearson refuses k > n")
    # streams and relabelling
    _check(CTRL_STRATUM not in C.STRATA.values(), "stratum 9 is not a locked stratum")
    cells = T._cells_of(SET)
    _check(cells.shape == (528, 2), "set N has 528 within-kind cells")
    _check(np.array_equal(relabel(decoy_perm(5, 0), cells), np.arange(528)), "the identity relabels no cell")
    p1, p1b, p2 = decoy_perm(5, 1), decoy_perm(5, 1), decoy_perm(5, 2)
    _check(np.array_equal(p1, p1b) and not np.array_equal(p1, p2), "decoy permutations are reproducible and differ")
    _check(not np.array_equal(decoy_perm(6, 1), p1), "decoy permutations depend on the seed")
    kinds_ok, perm_ok, inv_ok, comm_ok = True, True, True, True
    g = np.random.default_rng([C.SMOKE_SEED, 9100])
    for d in range(1, 41):
        pi = decoy_perm(11, d)
        idx = relabel(pi, cells)
        perm_ok &= bool(np.array_equal(np.sort(idx), np.arange(528)))
        kinds_ok &= bool(np.array_equal(cells[idx] // C.GROUP, cells // C.GROUP))
        kinds_ok &= bool(np.array_equal(cells[idx][:, 0] // C.GROUP, cells[idx][:, 1] // C.GROUP))
        inv = np.argsort(pi)
        inv_ok &= bool(np.array_equal(relabel(pi, cells)[relabel(inv, cells)], np.arange(528)))
        raw = g.standard_normal(528)
        mask = np.ones(528, dtype=bool)
        comm_ok &= bool(np.allclose(S.q2_transform(raw[idx], SET, mask, cells),
                                    S.q2_transform(raw, SET, mask, cells)[idx], atol=1e-12))
    _check(perm_ok, "every relabelling is a permutation of the 528 cells")
    _check(kinds_ok, "every relabelled cell stays inside its kind")
    _check(inv_ok, "relabelling by the inverse anchor map undoes a relabelling")
    _check(comm_ok, "relabelling commutes with the locked Q2 transform (ranks z-scored within kind)")
    bad = np.arange(96)
    bad[[0, 12]] = bad[[12, 0]]
    try:
        relabel(bad, cells)
        _check(False, "a cross-kind anchor map is refused")
    except TviError:
        _check(True, "a cross-kind anchor map is refused")
    try:
        relabel(decoy_perm(5, 1), cells[:-1])
        _check(False, "a relabelling onto a dropped cell is refused")
    except TviError:
        _check(True, "a relabelling onto a dropped cell is refused")
    # made-up world in the run's layout
    inp = made_up_inp(np.random.default_rng([C.SMOKE_SEED, 9101]), own=0.6)
    st4, st5 = stages_from(inp)
    look = st4["result"]["per_set"][SET]
    _check(look["signflip"]["F"] == 6 and len(look["text_keys"]) == 13 and len(look["hidden_keys"]) == 20,
           "made-up look: 13 rows, 6 families with an own cell, 20 columns")
    _check(sorted(look["testable_pairs"]) == ["1", "2", "3", "5"], "made-up look: twin pairs 1, 2, 3, 5 testable")
    ex_mem = readings(st4, st5)
    st4r, st5r = _readback(st4), _readback(st5)
    ex_back = readings(st4r, st5r)
    _check(ex_mem == ex_back, "readings agree on stage outputs in memory and read back from JSON")
    _check(_no_numpy(ex_mem), "readings are JSON-ready (no numpy type, no NaN)")
    x1 = ex_mem["X1"]["look1"]
    _check(x1["read"] and x1["nominal"] == 2.0 ** -6 and x1["holds"] == (x1["p"] <= 2.0 ** -6 * (1 + 1e-9)
                                                                        and x1["G2_lb"] > 0),
           "X1 is read at F = 6 and holds by its rule")
    _check(x1["holds"] == (x1["n_positive"] == 6 and x1["G2_lb"] > 0), "X1 p = 2^-F iff every family mean > 0")
    x2 = ex_mem["X2"]["look1"]
    _check(x2["read"] and x2["recorded_G3_agrees"] and x2["holds"] == bool(look["G3"]), "X2 equals the gate G3")
    x3 = ex_mem["X3"]["look1"]
    _check(x3["read"] and x3["nominal"] == 1 / 16 and len(x3["pairs"]) == 4, "X3 is read on 4 pairs, nominal 1/16")
    ex_nc = readings({"stage": 4, "computable": False, "reason": "made up"}, None)
    _check(not ex_nc["X1"]["look1"]["read"] and "made up" in ex_nc["X1"]["look1"]["reason"]
           and "missing" in ex_nc["X3"]["look2"]["reason"] and not ex_nc["X2"]["holds_at_one_look"],
           "a look that was not computable reads false with the reason")
    lk5 = json.loads(json.dumps(T._clean(look)))
    lk5["signflip"]["F"], lk5["testable_pairs"] = 5, ["1", "2", "3"]
    _check(not reading_x1(lk5)["read"] and not reading_x3(lk5)["read"], "X1 under 6 families, X3 under 4 pairs: unread")
    # control: identity replication, in memory and read back
    t0 = time.time()
    c_mem = control_from_inp(inp, look, seed=123, k=12)
    sec = time.time() - t0
    _check(c_mem["computable"] and c_mem["replication"]["ok"], "decoy 0 reproduces the look in memory (1e-9)")
    rc = c_mem["replication"]["checks"]
    _check(all(rc[k] for k in ("family_means", "T", "p", "B", "p_B", "twin_X", "own_minus_other", "P", "E")),
           "replication covers family means, T, p, B, p_B, twin X, own-minus-other, P and E")
    c_back = control_from_inp(inp, st4r["result"]["per_set"][SET], seed=123, k=12)
    strip = ("seconds", "seconds_per_decoy")
    _check({k: v for k, v in c_back.items() if k not in strip} == {k: v for k, v in c_mem.items() if k not in strip},
           "the control agrees on a stage-4 record read back from JSON and is deterministic")
    _check(_no_numpy(c_mem), "control output is JSON-ready (no numpy type, no NaN)")
    _check(c_mem["X1"]["n"] == 12 and c_mem["X3"]["read"] and c_mem["decoys_completed"] == 12,
           "control counts 12 decoys for every read part")
    c_other = control_from_inp(inp, look, seed=124, k=12)
    _check(c_other["perm_sha256"] != c_mem["perm_sha256"], "another seed draws other decoys")
    _check(c_mem["ranks"]["own_minus_other"]["p_word"] <= 1 / 13 + 1e-12,
           "a planted own effect ranks above every decoy (own-minus-other)")
    bad_look = json.loads(json.dumps(T._clean(look)))
    bad_look["signflip"]["A_F"][0] += 1e-6
    c_bad = control_from_inp(inp, bad_look, seed=123, k=3)
    _check(not c_bad["computable"] and c_bad["reason"] == "replication check failed"
           and not c_bad["replication"]["checks"]["family_means"], "a changed family mean fails the replication")
    short = {**inp, "sets": {SET: dict(inp["sets"][SET], t=inp["sets"][SET]["t"][:, :-1],
                                       x0=inp["sets"][SET]["x0"][:, :-1], pairs=inp["sets"][SET]["pairs"][:-1])}}
    try:
        control_from_inp(short, look, seed=123, k=2)
        _check(False, "the control refuses an input with a dropped cell")
    except TviError:
        _check(True, "the control refuses an input with a dropped cell")
    # control() and compute() on a world: the input built by the locked tvi_score._q2_inp
    fw = _FakeW(inp, 123)
    st1, st2 = _fake_stages(inp)
    st_all = {1: st1, 2: st2, 4: st4, 5: st5}
    c_w = control(fw, st_all, 12)
    _check({k: v for k, v in c_w.items() if k not in strip} == {k: v for k, v in c_mem.items() if k not in strip},
           "control(W, st) through the locked _q2_inp equals control_from_inp on the same input")
    ex_w = compute(fw, _readback(st_all), 12)
    _check(ex_w["exploratory"] == ex_mem and ex_w["control"]["computable"]
           and ex_w["control"]["perm_sha256"] == c_mem["perm_sha256"], "compute on read-back stages: both parts")
    json.dumps(ex_w, allow_nan=False)
    _check(_no_numpy(ex_w), "compute output is JSON-ready")
    # compute(): failures are recorded, never raised
    ex = compute(_StubW(), {4: st4, 5: st5, 1: {}, 2: {}}, 5)
    _check(ex["exploratory"]["computable"] and not ex["control"]["computable"]
           and "stub world" in ex["control"]["reason"], "compute records a failing control and keeps the readings")
    ex2 = compute(_StubW(), {}, 5)
    _check(not ex2["control"]["computable"] and not ex2["exploratory"]["X1"]["look1"]["read"],
           "compute on no stage output records reasons")
    # ruling K2-5: x0 stays with its cell; only the text cell vectors move
    prep = _prepare(inp, look)
    x0_before = prep["X0"].copy()
    x0_ok, tell = True, True
    for d in range(1, 4):
        idx = relabel(decoy_perm(123, d), prep["pairs"])
        got = decoy_stats(prep, idx)["P"]
        want = T.observed_P(prep["T"][:, idx], x0_before, prep["spec"], check=False)
        moved = T.observed_P(prep["T"][:, idx], x0_before[:, idx, :], prep["spec"], check=False)
        x0_ok &= bool(np.allclose(got, want, atol=1e-12, rtol=0))
        tell &= not bool(np.allclose(want, moved, atol=1e-12, rtol=0))
    _check(x0_ok and tell and np.array_equal(prep["X0"], x0_before),
           "a decoy moves t only: its P equals observed_P(t[:, idx], x0 unmoved) and differs from the x0-moved P")
    # ruling K2-5 / K2-17 a: K and a top-level n, rates over n; ranks carry their meaning
    _check(c_mem["K"] == 12 and c_mem["n"] == 12 == c_mem["decoys_completed"]
           and all(c_mem[x]["n"] == c_mem["n"] and abs(c_mem[x]["rate"] - c_mem[x]["count"] / c_mem["n"]) < 1e-15
                   for x in ("X1", "X2", "X3")) and "not a sign of the own axis" in c_mem["ranks_note"],
           "control record: K, n (decoys completed), rates over n, the ranks' note")
    _check(not c_bad["computable"] and c_bad["n"] == 0, "a control that is not computable records n 0")
    # a decoy that raises TviError is counted in decoy_errors and left out of n
    real_relabel = relabel
    calls = {"k": 0}

    def flaky(pi, pairs):
        calls["k"] += 1
        if calls["k"] == 3:                      # decoy 2 (decoy 0 is the earliest call)
            raise TviError("made-up decoy fault")
        return real_relabel(pi, pairs)
    globals()["relabel"] = flaky
    try:
        c_err = control_from_inp(inp, look, seed=123, k=5)
    finally:
        globals()["relabel"] = real_relabel
    _check(c_err["computable"] and c_err["n"] == 4 and c_err["K"] == 5 and c_err["n_decoy_errors"] == 1
           and c_err["decoy_errors"][0]["decoy"] == 2 and c_err["X2"]["n"] == 4,
           "a decoy that raises TviError is counted in decoy_errors; n = 4 of K = 5; rates over n")
    # ruling K2-4: abort classes inside the extras propagate; every other Exception is recorded
    from concurrent.futures.process import BrokenProcessPool
    real_control = control
    n_raised = 0
    for exc in (MemoryError("made-up"), OSError("made-up"), BrokenProcessPool("made-up")):
        def boom(*_a, _e=exc, **_k):
            raise _e
        globals()["control"] = boom
        try:
            compute(fw, st_all, 3)
        except type(exc):
            n_raised += 1
        finally:
            globals()["control"] = real_control
    globals()["control"] = lambda *_a, **_k: (_ for _ in ()).throw(ValueError("made-up value fault"))
    try:
        ex_v = compute(fw, st_all, 3)
    finally:
        globals()["control"] = real_control
    _check(n_raised == 3 and not ex_v["control"]["computable"] and ex_v["control"]["class"] == "ValueError"
           and "made-up value fault" in ex_v["control"]["reason"] and ex_v["exploratory"]["computable"],
           "compute re-raises MemoryError, OSError and a broken pool; a ValueError is recorded with class and message")
    # ruling K3-14: p_word counts a completed decoy whose value is not finite as at least as large
    rk = _rank(1.0, [0.5, 2.0, None, float("nan"), 1.0])
    rk0, rk1 = _rank(1.0, []), _rank(None, [0.5])
    rk_inf = _rank(1.0, [None, None])
    _check(rk["n"] == 5 and rk["n_decoys_ge"] == 2 and rk["n_nonfinite"] == 2 and abs(rk["p_word"] - 5 / 6) < 1e-15
           and rk0["p_word"] is None and rk1["p_word"] is None and rk_inf["p_word"] == 1.0,
           "p_word = (1 + ge + nonfinite) / (n + 1), n = decoys completed; no decoy or no real value: None")
    _check(all(c_mem["ranks"][k].get("n") in (None, c_mem["n"]) for k in ("T", "own_minus_other", "B"))
           and c_mem["ranks"]["own_minus_other"]["n"] == 12, "every rank counts over n, the decoys completed")
    # extras-stats F3: a failed reference check on decoy 1 makes the control not computed
    real_ds = decoy_stats
    n_checked = {"k": 0}

    def ref_fault(prep_, idx, check=False):
        if check:
            n_checked["k"] += 1
            if n_checked["k"] == 2:              # decoy 1 (decoy 0 is the earliest checked call)
                raise TviError("made-up reference check fault")
        return real_ds(prep_, idx, check=check)
    globals()["decoy_stats"] = ref_fault
    try:
        c_ref = control_from_inp(inp, look, seed=123, k=4)
    finally:
        globals()["decoy_stats"] = real_ds
    _check(not c_ref["computable"] and c_ref["n"] == 0 and "reference check of decoy 1" in c_ref["reason"],
           "a failed reference check on decoy 1 makes the control not computed (not a skipped decoy)")
    globals()["relabel"] = lambda pi, pairs: (_ for _ in ()).throw(np.linalg.LinAlgError("made-up linalg fault")) \
        if not np.array_equal(pi, np.arange(len(pi))) else real_relabel(pi, pairs)
    try:
        ex_la = compute(fw, st_all, 3)
    finally:
        globals()["relabel"] = real_relabel
    _check(not ex_la["control"]["computable"] and ex_la["control"]["class"] == "LinAlgError",
           "an exception other than TviError in one decoy makes the whole control not computed")
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        c_prog = control_from_inp(inp, look, seed=123, k=PROGRESS_EVERY + 7)
    prog = [ln for ln in buf.getvalue().splitlines() if ln.startswith("[control]")]
    _check(PROGRESS_EVERY == 50 and len(prog) == 1
           and prog[0].startswith(f"[control] decoy 50 of {PROGRESS_EVERY + 7} done")
           and "[control]" not in json.dumps(c_prog) and c_prog["computable"] and c_prog["n"] == PROGRESS_EVERY + 7,
           f"one progress line per {PROGRESS_EVERY} decoys goes to stdout and into no record (ruling K4-5): {prog}")
    p50 = decoy_perm(123, PROGRESS_EVERY)
    globals()["relabel"] = lambda pi, pairs: (_ for _ in ()).throw(TviError("made-up fault of decoy 50")) \
        if np.array_equal(pi, p50) else real_relabel(pi, pairs)
    buf2 = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf2):
            c_p50 = control_from_inp(inp, look, seed=123, k=PROGRESS_EVERY + 7)
    finally:
        globals()["relabel"] = real_relabel
    prog2 = [ln for ln in buf2.getvalue().splitlines() if ln.startswith("[control]")]
    _check(len(prog2) == 1 and prog2[0].startswith(f"[control] decoy 50 of {PROGRESS_EVERY + 7} done")
           and c_p50["computable"] and c_p50["n_decoy_errors"] == 1 and c_p50["decoy_errors"][0]["decoy"] == 50
           and c_p50["n"] == PROGRESS_EVERY + 6 and "not in the repository" in __doc__,
           f"the progress line is printed also when the decoy at a multiple of 50 raises (ruling K5-11 d): {prog2}; "
           f"the module docstring says what ids such as K3-1 name")
    print(f"  12 decoys in {sec:.1f} s; selftest {time.time() - t_all:.1f} s", flush=True)
    print("SELFTEST PASS", flush=True)
    return 0


def main() -> int:
    if sys.argv[1:] == ["--selftest"]:
        return selftest()
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
