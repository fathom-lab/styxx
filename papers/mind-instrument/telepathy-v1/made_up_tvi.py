"""Text against insides: G-PRE, the pre-seal check of the locked scorer on made-up data, and the end-to-end dry
run (numpy and scipy; the stored 0.66 arrays through run_forward.load(); no model, no tokenizer).

Cards (part B and part E): hidden vectors built from the stored 0.66 matrices on N and R (shared map S0 = mean
of the stored vectors, each model's real loading on it, its real residual as its own part, a made-up family
factor for families of two or more, made-up base twins), text records with planted shares of reliable
variance (shared 0.55, family 0.05, own s in {0, 0.02, 0.05}) at rho_t in {0.5, 0.7}, with a constant shared
loading or one tied to each hidden matrix's fit to the shared map (rank-1 quality interaction), plus null
cards with no family and no own part, and null cards for the residual model R3: a universal instruct axis
shared by text and hidden vectors, an attenuation fan (text and hidden reliability tied per model) and Kronecker
noise (text and hidden noise correlated 0.9 between siblings and 0.97 between twins). Each draw goes through
tvi_score.score_q2 (the pool cell statistic of ruling C and the residual model R3 of ruling R) and
tvi_score.score_geq. The scorer is fed a measured text reliability, as the real run is: rho_t passed to the
scorer is a_meas^2 with a_meas = sqrt(true rho) + N(0, 0.03^2) clipped to [0.05, 1] (ruling V1's rule, its
own random stream per draw). G-PRE bars (ruling A11, levels of round 3): a card with own 0 fails a gate when
the lower end of the 95% Clopper-Pearson interval of its pass share is above the gate's level (G2 0.005 on
cards with own 0 and family 0; G3 0.025 and G3b 0.03125 on every card with own 0). The bars are taken on each
set alone at one look (N and R separately, as A11 asks); the N-and-R conjunction is reported beside them, not
barred. Default draws: 200 per card with own 0 and 100 per power card (the lead's G-PRE setting of ruling V3;
A11's minimums are 1000 and 300: give --draws and --power-draws for them). Full mode writes the G-PRE summary
tvi_gpre.json next to this file (ruling G-d: cards, per-set bars, the chosen G-EQ bound, draws, n_boot and the
locked files' sha256 read before any job; round 4: the bound-free sha256 of tvi_score.py (D7), the text keys and
their source (D8), and per false-pass bar the 95% interval, fail and blocking, with any_blocking (D9)); it
refuses when that file exists, and full mode refuses to start without tvi_sealed_table.json. The text keys of
the cards come from the sealed table when it exists (in every mode), else from the model table. The
plan locks the summary, and the sealed scorer refuses to run when its GEQ_BOUND differs from the bound in it
or when the summary does not match the present code and table.
Part A: block-only Q1 records searched against stored J matrices through tvi_score.join_set. Part D: made-up
steering outputs (planted geometric effect, reliable effect unrelated to g, surface-driven effect) through
tvi_score.score_d2. Dry run: made-up stage outputs in the contract's file formats (smoke words) through
tvi_records.run_records and every tvi_score stage to the receipt.

    python made_up_tvi.py --out OUT --quick            under 10 minutes on four cores
    python made_up_tvi.py --out OUT [--draws 200] [--power-draws 100] [--procs 4] [--n-boot 200]
Writes OUT/gpre/gpre.json, OUT/gpre/made_up_tvi.txt (the final table), OUT/gpre/cards_table_<jobs>.json, one
file per finished job in OUT/gpre/jobs/ and the dry run in OUT/gpre/e2e_try<k>/ (summary e2e_summary.json).
Full mode runs long in the background: rerun the same command after an interruption; finished card, block
and part D jobs are read back, never recomputed (settings and card specs must match jobs/settings.json).
"""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys                                # noqa: E402
from pathlib import Path                  # noqa: E402

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import tvi_common as C                    # noqa: E402

import argparse                           # noqa: E402
import json                               # noqa: E402
import math                               # noqa: E402
import time                               # noqa: E402
from multiprocessing import Pool          # noqa: E402

import numpy as np                        # noqa: E402

import tvi_stats as S                     # noqa: E402
import tvi_score as SC                    # noqa: E402

TviError = C.TviError
SHARED = 0.55
FAMILY = 0.05
OWN_LEVELS = (0.0, 0.02, 0.05)
RHO_LEVELS = (0.5, 0.7)
LOADINGS = ("const", "quality")
HIDDEN_FAMILY = 0.15         # made-up family factor's share of a hidden vector (families of two or more)
TWIN_KEEP = 0.5              # made-up base twin residual = 0.5 instruct residual + fresh noise (testable twins)
HALF_NOISE = 0.2             # template halves = hidden vector + this much noise (z units)
FAMILY_ONLY = 0.10           # family share of the family_only card
HETERO_NOISE = 3.0           # record noise sd range of the hetero card
FALSE_PASS_MAX = 0.05        # point bars kept from the design: block-only G1, part D, G-EQ at s=0.02
GATE_LEVEL = {"G2": 0.005, "G3": 0.025, "G3b": 0.03125}   # ruling A11 with G-b of round 3: own-gate levels
REL_MEAS_SD = 0.03           # ruling V1: a_meas = a_true + N(0, REL_MEAS_SD^2), clipped to [0.05, 1]
INSTRUCT_AXIS = 0.02         # share of the universal instruct axis (instruct_axis card)
FAN = 0.5                    # spread of the per-model reliability factor (fan card)
KRON_SIB, KRON_TWIN = 0.9, 0.97   # noise correlation between siblings and between twins (kron card)
KRON_HIDDEN = 0.2            # share of family-correlated noise in each hidden vector (kron card)
GEQ_MIN_PASS = 0.8
CARD_SETS = ("N", "R")
E2E_D2_PER_KIND = 16      # dry-run D2 items per kind of the smoke set (32 items)


# ------------------------------------------------------------------------------------------ made-up words

def made_up_words(n: int, seed: int) -> list:
    """n distinct pronounceable made-up words (never a word of J, N or R is needed here)."""
    g = np.random.default_rng([C.SMOKE_SEED, 990, seed])
    cons, vow = "bcdfghklmnprstvz", "aeiou"
    out, seen = [], set()
    while len(out) < n:
        w = "".join(cons[g.integers(16)] + vow[g.integers(5)] for _ in range(int(g.integers(2, 5))))
        if w not in seen:
            seen.add(w)
            out.append(w)
    return out


def made_up_tokens(words: list) -> tuple:
    seqs = [[sum(ord(c) for c in w[i:i + 2]) for i in range(0, len(w), 2)] for w in words]
    off = np.r_[0, np.cumsum([len(s) for s in seqs])].astype(np.int64)
    return np.asarray([t for s in seqs for t in s], dtype=np.int32), off


def _z(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    sd = v.std()
    if not sd > 0:
        raise TviError("made-up vector has zero variance")
    return (v - v.mean()) / sd


# ------------------------------------------------------------------------------------------ card base

_BASE: dict = {}


def text_keys_info(table_path=None) -> tuple:
    """Ruling D8: (text keys, source). The sealed table (default: tvi_sealed_table.json next to this file) when
    it exists: C.sealed_text_keys of the checked table, source "sealed_table"; else C.TEXT_KEYS, "static"."""
    p = HERE / C.SEALED_TABLE_NAME if table_path is None else Path(table_path)
    if p.is_file():
        return tuple(C.sealed_text_keys(C.load_sealed_table(p))), "sealed_table"
    return tuple(C.TEXT_KEYS), "static"


def card_base() -> dict:
    """Fixed structure of every card: per set, the shared map S0, each model's loading c_k and residual R_k
    (stored models from run_forward.load(); base twins made up from their instruct twin), x0 on made-up words."""
    if _BASE:
        return _BASE
    import run_forward as rf
    import telepathy_lib as lib
    import tvi_records as TR
    reps, names, ctl = rf.load()
    if ctl.get("inputs_ok") != 1:
        raise TviError("run_forward.load() control failed; the stored arrays cannot seed the cards")
    stored = {m.key: m.stored_key for m in C.MODELS if m.stored_key}
    base = {"sets": {}}
    for s in CARD_SETS:
        cells = SC._cells_of(s)
        mask = np.ones(cells.shape[0], dtype=bool)
        v = {}
        for k, sk in stored.items():
            M = lib.profiles(np.asarray(reps[s][sk], dtype=np.float64))[0]
            v[k] = _z(S.q2_transform(M[cells[:, 0], cells[:, 1]], s, mask, cells))
        S0 = _z(np.mean([v[k] for k in stored], axis=0))
        c, R = {}, {}
        for k in stored:
            c[k] = float(np.corrcoef(v[k], S0)[0, 1])
            R[k] = _z(v[k] - c[k] * S0)
        g = np.random.default_rng([C.SMOKE_SEED, 991, C.SET_INDEX[s]])
        for p, (ki, kb) in C.TWIN_PAIRS.items():
            c[kb] = c[ki]
            R[kb] = _z(TWIN_KEEP * R[ki] + math.sqrt(1 - TWIN_KEEP ** 2) * g.standard_normal(cells.shape[0]))
        words = made_up_words(C.NB, C.SET_INDEX[s])
        x0 = TR.x0(made_up_tokens(words), words, cells)
        base["sets"][s] = {"pairs": cells, "S0": S0, "c": c, "R": R, "x0": x0}
    base["text_keys"], base["text_keys_source"] = text_keys_info()
    _BASE.update(base)
    return _BASE


def _kron_noise(keys, g, K: int) -> np.ndarray:
    """(len(keys), K) noise rows, unit variance, correlated KRON_SIB between siblings and KRON_TWIN between twins."""
    twin = {}
    for i, b in C.TWIN_PAIRS.values():
        twin[i], twin[b] = b, i
    fam_n = {f: g.standard_normal(K) for f in C.FAMILIES}
    pair_n = {tuple(sorted((i, b))): g.standard_normal(K) for i, b in C.TWIN_PAIRS.values()}
    out = []
    for k in keys:
        f = C.FAMILY_OF[k]
        if len(C.FAMILIES[f]) < 2:
            out.append(g.standard_normal(K))
            continue
        v = math.sqrt(KRON_SIB) * fam_n[f]
        if k in twin:
            v = v + math.sqrt(KRON_TWIN - KRON_SIB) * pair_n[tuple(sorted((k, twin[k])))] \
                + math.sqrt(1.0 - KRON_TWIN) * g.standard_normal(K)
        else:
            v = v + math.sqrt(1.0 - KRON_SIB) * g.standard_normal(K)
        out.append(v)
    return np.stack(out)


def _fan_factor() -> dict:
    """A fixed reliability factor per model (z units), shared by its text record and its hidden vector."""
    g = np.random.default_rng([C.SMOKE_SEED, 993])
    return {k: float(g.standard_normal()) for k in C.KEYS}


def card(shares: dict, rho_t: float, loadings: str, g, seed: int = C.SMOKE_SEED, n_boot: int = 200,
         own_mode: str = "const", noise_het: float = 1.0, instr: float = 0.0, fan: float = 0.0,
         kron: bool = False) -> dict:
    """A score_q2 / score_geq input with planted shares of reliable variance. shares: {shared, family, own};
    loadings 'const' (every record loads shared at `shared`) or 'quality' (loading tied to each model's hidden
    fit to the shared map, mean `shared`, range +/- 0.25). Families of one carry their family share as
    text-specific variance (no sibling hidden vector exists to hold it). own_mode 'quality': record i's own
    share is own * a_i / mean(a), a the quality loadings (own effect proportional to the quality score that
    drives the rank-1 interaction). noise_het > 1: record noise sd spread geometrically over a noise_het-fold
    range across records (root mean square 1, fixed order per set); rho_t per record follows. instr > 0: a
    universal instruct axis, a vector U shared by every record and hidden vector with loading sqrt(instr) times
    Model.instruct (taken from the record's text-specific share). fan > 0: record m's reliability is
    rho_t (1 + fan z_m) and hidden vector k carries noise with reliability 0.8 (1 + fan z_k), both clipped, z one
    fixed factor per model (the attenuation fan). kron: record noise and a KRON_HIDDEN share of each hidden
    vector are correlated between siblings and twins (_kron_noise). rho_t handed to the scorer is the measured
    reliability (measured_rho, its own stream rng(SMOKE_SEED, 993, seed, set)); the planted one is kept as
    rho_t_true."""
    base = card_base()
    sh, fa, own = float(shares["shared"]), float(shares["family"]), float(shares["own"])
    keys, tkeys = list(C.KEYS), list(base["text_keys"])
    multi = {f for f, ks in C.FAMILIES.items() if len(ks) >= 2}
    inp = {"text_keys": tkeys, "hidden_keys": keys, "seed": int(seed), "n_boot": n_boot,
           "gated": list(CARD_SETS), "sets": {}, "planted": {"shares": shares, "rho_t": rho_t, "loadings": loadings,
                                                             "own_mode": own_mode, "noise_het": noise_het,
                                                             "instr": instr, "fan": fan, "kron": kron}}
    zf = _fan_factor()
    for s in CARD_SETS:
        b = base["sets"][s]
        K = b["pairs"].shape[0]
        mask = np.ones(K, dtype=bool)
        phi = {f: g.standard_normal(K) for f in C.FAMILIES}
        U = g.standard_normal(K)
        hk_noise = _kron_noise(keys, g, K) if kron else None
        H, H1, H2 = [], [], []
        for j, k in enumerate(keys):
            ck = b["c"][k]
            fh = HIDDEN_FAMILY if C.FAMILY_OF[k] in multi else 0.0
            rest = max(0.05, 1.0 - ck ** 2 - fh - instr)
            raw = ck * b["S0"] + math.sqrt(fh) * phi[C.FAMILY_OF[k]] + math.sqrt(rest) * b["R"][k]
            if instr > 0:
                raw = raw + math.sqrt(instr) * C.BY_KEY[k].instruct * U
            zr = _z(raw)
            if fan > 0:
                rh = min(0.98, max(0.15, 0.8 * (1.0 + fan * zf[k])))
                zr = _z(math.sqrt(rh) * zr + math.sqrt(1.0 - rh) * g.standard_normal(K))
            if kron:
                zr = _z(math.sqrt(1.0 - KRON_HIDDEN) * zr + math.sqrt(KRON_HIDDEN) * hk_noise[j])
            H.append(S.q2_transform(zr, s, mask, b["pairs"]))
            H1.append(S.q2_transform(zr + HALF_NOISE * g.standard_normal(K), s, mask, b["pairs"]))
            H2.append(S.q2_transform(zr + HALF_NOISE * g.standard_normal(K), s, mask, b["pairs"]))
        cvals = np.array([b["c"][m] for m in tkeys])
        dev = cvals - cvals.mean()
        aq = sh + 0.25 * dev / np.abs(dev).max()
        if loadings == "quality":
            a = aq
        elif loadings == "const":
            a = np.full(len(tkeys), sh)
        else:
            raise TviError(f"loadings {loadings!r}")
        if own_mode == "quality":
            owns = own * aq / aq.mean()
        elif own_mode == "const":
            owns = np.full(len(tkeys), own)
        else:
            raise TviError(f"own_mode {own_mode!r}")
        nm = np.geomspace(1.0, float(noise_het), len(tkeys))
        nm = nm / np.sqrt((nm ** 2).mean())
        nm = nm[np.random.default_rng([C.SMOKE_SEED, 992, C.SET_INDEX[s]]).permutation(len(tkeys))]
        rho_m = np.array([min(0.95, max(0.15, rho_t * (1.0 + fan * zf[m]))) if fan > 0 else rho_t for m in tkeys])
        rho_i = rho_m / (rho_m + (1.0 - rho_m) * nm ** 2)
        tn = _kron_noise(tkeys, g, K) if kron else g.standard_normal((len(tkeys), K))
        T = []
        for i, m in enumerate(tkeys):
            oi = float(owns[i])
            ai = float(min(a[i], 1.0 - fa - oi))
            spec = max(0.0, 1.0 - ai - fa - oi - instr)
            rel = (math.sqrt(ai) * b["S0"] + math.sqrt(fa) * phi[C.FAMILY_OF[m]] + math.sqrt(oi) * b["R"][m]
                   + math.sqrt(spec) * g.standard_normal(K))
            if instr > 0:
                rel = rel + math.sqrt(instr) * C.BY_KEY[m].instruct * U
            rr = float(rho_m[i])
            raw = math.sqrt(rr) * rel + math.sqrt(1.0 - rr) * nm[i] * tn[i]
            T.append(S.q2_transform(raw, s, mask, b["pairs"]))
        inp["sets"][s] = {"t": np.stack(T), "h": np.stack(H), "h123": np.stack(H1), "h4567": np.stack(H2),
                          "x0": np.broadcast_to(b["x0"][None], (len(tkeys),) + b["x0"].shape).copy(),
                          "pairs": b["pairs"], "rho_t_true": rho_i,
                          "rho_t": measured_rho(rho_i, np.random.default_rng([C.SMOKE_SEED, 993, int(seed),
                                                                             C.SET_INDEX[s]]))}
    return inp


def measured_rho(rho_true, g) -> np.ndarray:
    """Ruling V1: the scorer sees a measured reliability, a_meas = sqrt(rho_true) + N(0, REL_MEAS_SD^2) clipped
    to [0.05, 1]; returned as a_meas^2 (rho_t, of which the scorer takes the square root again)."""
    a = np.sqrt(np.maximum(np.asarray(rho_true, dtype=np.float64), 0.0))
    return np.clip(a + REL_MEAS_SD * g.standard_normal(a.shape), 0.05, 1.0) ** 2


# ------------------------------------------------------------------------------------------ card runs

def card_specs() -> list:
    out = []
    for ld in LOADINGS:
        for rho in RHO_LEVELS:
            for own in OWN_LEVELS:
                out.append({"loadings": ld, "rho_t": rho, "shared": SHARED, "family": FAMILY, "own": own,
                            "kind": "planted"})
    for ld in LOADINGS:
        out.append({"loadings": ld, "rho_t": 0.7, "shared": SHARED, "family": 0.0, "own": 0.0, "kind": "null"})
    # family share only (twice the planted family share), own 0: G3 and G3b must not pass; G2 passing is right
    out.append({"loadings": "quality", "rho_t": 0.7, "shared": SHARED, "family": FAMILY_ONLY, "own": 0.0,
                "kind": "family_only"})
    # own share proportional to the quality loading that drives the rank-1 interaction: power reported only
    out.append({"loadings": "quality", "rho_t": 0.7, "shared": SHARED, "family": FAMILY, "own": 0.05,
                "kind": "own_quality", "own_mode": "quality"})
    # own 0, no family share, record noise varying 3x across records: G2 must not pass
    out.append({"loadings": "quality", "rho_t": 0.7, "shared": SHARED, "family": 0.0, "own": 0.0,
                "kind": "hetero", "noise_het": HETERO_NOISE})
    # residual model R3 null cards (ruling A11): own 0, family 0
    out.append({"loadings": "const", "rho_t": 0.7, "shared": SHARED, "family": 0.0, "own": 0.0,
                "kind": "instruct_axis", "instr": INSTRUCT_AXIS})
    out.append({"loadings": "const", "rho_t": 0.7, "shared": SHARED, "family": 0.0, "own": 0.0,
                "kind": "fan", "fan": FAN})
    out.append({"loadings": "const", "rho_t": 0.7, "shared": SHARED, "family": 0.0, "own": 0.0,
                "kind": "kron", "kron": True})
    for i, c in enumerate(out):
        c.setdefault("own_mode", "const")
        c.setdefault("noise_het", 1.0)
        c.setdefault("instr", 0.0)
        c.setdefault("fan", 0.0)
        c.setdefault("kron", False)
        c["id"] = i
    return out


def _card_init(base: dict) -> None:
    _BASE.clear()
    _BASE.update(base)


def _card_job(job) -> dict:
    spec, draw, n_boot = job
    t0 = time.time()
    g = np.random.default_rng([C.SMOKE_SEED, 501, spec["id"], draw])
    seed = 7_000_000 + 1000 * spec["id"] + draw
    inp = card({"shared": spec["shared"], "family": spec["family"], "own": spec["own"]}, spec["rho_t"],
               spec["loadings"], g, seed, n_boot, spec.get("own_mode", "const"), spec.get("noise_het", 1.0),
               spec.get("instr", 0.0), spec.get("fan", 0.0), spec.get("kron", False))
    r = SC.score_q2(inp, 1)
    e = SC.score_geq(inp, None)
    ps = r["per_set"]
    # per-set passes at this look (the A11 bars); G3b on a set also needs the pair count of score_q2
    set_pass = {s: {"G2": bool(ps[s].get("G2")), "G3": bool(ps[s].get("G3")),
                    "G3b": bool((not r["G3b_untestable"]) and ps[s].get("G3b_set"))} for s in CARD_SETS}
    return {"card": spec["id"], "draw": draw, "G2": r["G2"], "G3": r["G3"], "G3b": r["G3b"], "set_pass": set_pass,
            "G3b_untestable": r["G3b_untestable"], "n_testable": r["n_testable"],
            "p_G2": {s: ps[s]["p_G2"] for s in CARD_SETS}, "G2_lb": {s: ps[s]["G2_lb"] for s in CARD_SETS},
            "F": {s: ps[s]["signflip"]["F"] for s in CARD_SETS},
            "R": {s: {k: ps[s]["R"][k] for k in ("theta_T", "delta_I", "delta_S", "delta_N", "theta_U", "sv_Z",
                                                 "rank", "resid_sd_W", "skew_E_W")} for s in CARD_SETS},
            "p_B": {s: ps[s]["p_B"] for s in CARD_SETS}, "G3_lb": {s: ps[s]["G3_lb"] for s in CARD_SETS},
            "G3b_lb": {s: ps[s]["G3b_lb"] for s in CARD_SETS},
            "A": {s: ps[s]["A"] for s in CARD_SETS}, "B": {s: ps[s]["B"] for s in CARD_SETS},
            "geq_by_bound": {c: v["pass"] for c, v in e["by_bound"].items()},
            "own_norm_median": {s: float(np.median([e["per_set"][s][m]["shares"]["own_norm"]
                                                    for m in e["per_set"][s] if e["per_set"][s][m]["computable"]]))
                                for s in CARD_SETS},
            "seconds": round(time.time() - t0, 2)}


def _job_path(jdir: Path, spec: dict, draw: int) -> Path:
    return jdir / f"card{spec['id']:02d}_draw{draw:04d}.json"


def _summarise(specs: list, res: list) -> dict:
    rates = {}
    for sp in specs:
        rr = [r for r in res if r["card"] == sp["id"]]
        k = len(rr)
        if k == 0:
            continue
        rates[sp["id"]] = {"spec": sp, "draws": k,
                           "G2": sum(r["G2"] for r in rr) / k, "G3": sum(r["G3"] for r in rr) / k,
                           "G3b": sum(r["G3b"] for r in rr) / k,
                           "G2_and_G3": sum(r["G2"] and r["G3"] for r in rr) / k,
                           "G3b_untestable": sum(r["G3b_untestable"] for r in rr) / k,
                           "n_testable_mean": float(np.mean([r["n_testable"] for r in rr])),
                           "G_EQ_by_bound": {c: sum(r["geq_by_bound"][c] for r in rr) / k
                                             for c in rr[0]["geq_by_bound"]},
                           "own_norm_median": {s: float(np.median([r["own_norm_median"][s] for r in rr]))
                                               for s in CARD_SETS},
                           "p_G2_median": {s: float(np.median([r["p_G2"][s] for r in rr])) for s in CARD_SETS},
                           "pass_counts": {gk: int(sum(r[gk] for r in rr)) for gk in ("G2", "G3", "G3b")},
                           "pass_counts_by_set": {s: {gk: int(sum(r["set_pass"][s][gk] for r in rr))
                                                      for gk in ("G2", "G3", "G3b")} for s in CARD_SETS},
                           "seconds_mean": float(np.mean([r["seconds"] for r in rr]))}
    return rates


def run_cards(n: int = 1000, procs: int = 4, n_boot: int = 200, jdir: Path | None = None,
              n_power: int = 300) -> dict:
    """Every card through score_q2 (look 1) and score_geq: n draws for a card with own 0 (null and family
    cards), n_power draws for a card with own > 0 (power cards). With jdir: one JSON file per
    finished job (an interrupted run resumes and skips finished jobs; the specs and settings must match the
    ones stored in jdir/settings.json) and one progress line per finished job."""
    specs = card_specs()
    base = card_base()
    n_of = {sp["id"]: (n if sp["own"] == 0 else n_power) for sp in specs}
    jobs = [(sp, d, n_boot) for d in range(max(n, n_power)) for sp in specs if d < n_of[sp["id"]]]
    t0 = time.time()
    res, todo = [], jobs
    if jdir is not None:
        jdir = Path(jdir)
        jdir.mkdir(parents=True, exist_ok=True)
        settings = {"specs": specs, "n_boot": n_boot, "locked_sha256": C.locked_sha256()}
        sp_path = jdir / "settings.json"
        if sp_path.exists():
            old = json.loads(sp_path.read_text(encoding="ascii"))
            if old != json.loads(json.dumps(SC._clean(settings))):
                diff = sorted(k for k in settings if old.get(k) != json.loads(json.dumps(SC._clean(settings[k]))))
                raise SC.Refused(f"{jdir.name}/settings.json differs from this run in {diff} (a changed tvi or "
                                 f"locked module invalidates finished jobs): give a new --out")
        else:
            C.write_json_atomic(sp_path, SC._clean(settings))
        todo = []
        for j in jobs:
            fp = _job_path(jdir, j[0], j[1])
            if fp.exists():
                res.append(json.loads(fp.read_text(encoding="ascii")))
            else:
                todo.append(j)
    print(f"[gpre cards] {len(specs)} cards ({n} draws with own 0, {n_power} with own > 0) = {len(jobs)} jobs "
          f"({len(jobs) - len(todo)} done "
          f"before) on {procs} process(es)", flush=True)

    def keep(r):
        res.append(r)
        if jdir is not None:
            C.write_json_atomic(_job_path(jdir, specs[r["card"]], r["draw"]), SC._clean(r))
        print(f"[gpre cards] {len(res)}/{len(jobs)} card {r['card']} draw {r['draw']} {r['seconds']} s "
              f"G2 {int(r['G2'])} G3 {int(r['G3'])} G3b {int(r['G3b'])}", flush=True)

    if procs <= 1:
        for j in todo:
            keep(_card_job(j))
    elif todo:
        with Pool(procs, initializer=_card_init, initargs=(base,)) as pool:
            for r in pool.imap_unordered(_card_job, todo, chunksize=1):
                keep(r)
    res.sort(key=lambda r: (r["card"], r["draw"]))
    return {"specs": specs, "rates": _summarise(specs, res), "draws": res, "n": n, "n_power": n_power,
            "n_boot": n_boot, "seconds": round(time.time() - t0, 1),
            "job_seconds_mean": float(np.mean([r["seconds"] for r in res])) if res else None}


def geq_power(results: dict) -> dict:
    """G-EQ pass rate per candidate bound at s=0 (planted cards) and false pass at s=0.02; the bound rule:
    the smallest candidate whose s=0 pass rate is at least 0.8, else dropped."""
    rates = results["rates"]
    out = {"candidates": {}}
    for c in SC.GEQ_CANDIDATES:
        ck = str(c)
        z = [v["G_EQ_by_bound"][ck] for v in rates.values() if v["spec"]["kind"] == "planted" and v["spec"]["own"] == 0]
        f = [v["G_EQ_by_bound"][ck] for v in rates.values() if v["spec"]["kind"] == "planted"
             and v["spec"]["own"] == 0.02]
        out["candidates"][ck] = {"pass_rate_s0_min": min(z), "pass_rate_s0_mean": float(np.mean(z)),
                                 "pass_rate_s002_max": max(f), "pass_rate_s002_mean": float(np.mean(f))}
    chosen = next((c for c in SC.GEQ_CANDIDATES if out["candidates"][str(c)]["pass_rate_s0_min"] >= GEQ_MIN_PASS),
                  None)
    out["chosen_bound"] = chosen
    out["rule"] = "smallest candidate whose pass rate at s=0 is at least 0.8 on every planted s=0 card (minimum)"
    out["false_pass_s002_at_chosen"] = None if chosen is None else out["candidates"][str(chosen)]["pass_rate_s002_max"]
    out["false_pass_s002_ok"] = None if chosen is None else bool(out["false_pass_s002_at_chosen"] <= FALSE_PASS_MAX)
    return out


def power_table(results: dict) -> dict:
    """One row per card: rates of G2, G3, G3b, G2 and G3 together, untestable, and G-EQ per bound."""
    rows = []
    for v in results["rates"].values():
        sp = v["spec"]
        rows.append({"card": sp["id"], "kind": sp["kind"], "loadings": sp["loadings"], "rho_t": sp["rho_t"],
                     "family": sp["family"], "own": sp["own"], "G2": v["G2"], "G3": v["G3"], "G3b": v["G3b"],
                     "G2_and_G3": v["G2_and_G3"], "G3b_untestable": v["G3b_untestable"],
                     "G_EQ_by_bound": v["G_EQ_by_bound"], "draws": v["draws"]})
    pw = [r for r in rows if r["kind"] == "planted" and r["own"] == 0.05 and r["rho_t"] == 0.7]
    return {"rows": rows, "power_s005_rho07": {r["loadings"]: {k: r[k] for k in ("G2", "G3", "G3b")} for r in pw}}


# ------------------------------------------------------------------------------------------ part A card

def q1_block_card(g, procs: int = 4, n_records: int = 9, n_hidden: int = 6, n_null: int = 2000,
                  seed: int = 0) -> dict:
    """Block-only Q1 records (kind blocks plus seeded jitter 1e-3, no word structure) searched against stored
    J matrices of n_hidden models from distinct families, through tvi_score.join_set (no ceiling)."""
    import run_forward as rf
    import telepathy_lib as lib
    reps, names, ctl = rf.load()
    stored = [m for m in C.MODELS if m.stored_key]
    fams = sorted({m.family for m in stored})
    pick_f = [fams[int(i)] for i in g.choice(len(fams), n_hidden, replace=False)]
    hid = {}
    for f in pick_f:
        cand = [m for m in stored if m.family == f]
        m = cand[int(g.integers(len(cand)))]
        hid[m.key] = lib.profiles(np.asarray(reps["J"][m.stored_key], dtype=np.float64))[0]
    tk = list(card_base()["text_keys"])
    recs = [tk[int(i)] for i in g.choice(len(tk), n_records, replace=False)]
    kd = np.arange(C.NB) // C.GROUP
    q1 = {}
    for m in recs:
        J = g.random((C.NB, C.NB)) * 1e-3
        M = (kd[:, None] != kd[None, :]).astype(np.float64) + (J + J.T) / 2
        np.fill_diagonal(M, 0.0)
        q1[m] = M
    words = made_up_words(C.NB, 77)
    r = SC.join_set(q1, hid, "J", int(seed), procs, None, words=words, n_null=n_null, ceiling=False)
    return {"pass": r["pass"], "mean": r["mean"], "best_impostor": r["best_impostor"],
            "n_above_null": r["n_above_null"], "need": r["need"], "n_pairs_gated": r["n_pairs_gated"],
            "records": recs, "hidden": list(hid), "floor_and_null_only": bool(
                r["mean"] is not None and r["mean"] >= SC.G1_FLOOR and r["n_above_null"] >= r["need"])}


# ------------------------------------------------------------------------------------------ part D cards

def d2_models(g, kind: str, n_items: int = 384) -> dict:
    """Four made-up D2 models in score_d2's input form. kind: 'planted' (Delta follows g), 'reliable_null'
    (a w-specific effect repeated across orders, unrelated to g; transport equals mispaired), 'surface'
    (Delta follows the trigram gap of w to b versus c, and g tracks that gap)."""
    import tvi_steer as TS
    words = {0: made_up_words(2 * C.NB, 11), 1: made_up_words(2 * C.NB, 12)}
    passes = TS.pass_table(C.d2_layers(24))
    out = {}
    keys = list(C.D2_KEYS)
    for mi, key in enumerate(keys):
        I = n_items
        iset = (np.arange(I) >= I // 2).astype(np.int64)
        items = np.zeros((I, 3), dtype=np.int64)
        wrow = np.zeros((len(C.D2_FRACS), I, 3), dtype=np.int64)
        gg = np.zeros((len(C.D2_FRACS), I, 3))
        okk = np.zeros((len(C.D2_FRACS), I), dtype=bool)
        tgap = np.zeros((I, 3))
        for i in range(I):
            kind_blk = C.NB + C.GROUP * int(g.integers(8))
            rows = kind_blk + g.permutation(C.GROUP)[:6]
            q, b, c = int(rows[0]), int(min(rows[1], rows[2])), int(max(rows[1], rows[2]))
            items[i] = (q, b, c)
            ws = words[int(iset[i])]
            cand = rows[3:6]
            tg = np.array([S.trigram_dist(ws[w], ws[c]) - S.trigram_dist(ws[w], ws[b]) for w in cand])
            if kind == "surface":
                gv = tg + 0.05 * g.standard_normal(3)
            else:
                gv = np.array([g.uniform(0.05, 0.3), g.uniform(-0.02, 0.02), -g.uniform(0.05, 0.3)])
            order = np.argsort(-gv, kind="stable")
            wrow[:, i] = cand[order]
            gg[:, i] = gv[order]
            tgap[i] = tg[order]
            okk[:, i] = gv[order][0] > 0 > gv[order][2]
        P = 2 * I
        mg = np.zeros((P, len(passes)))
        eta = 0.05 * g.standard_normal((I, 3))
        eta_t = 0.05 * g.standard_normal((I, 2))
        for p in passes:
            col, kd, w, a, s = p["col"], p["kind"], p["w"], p["a"], p["s"]
            if kd == "own":
                wi = TS.W_NAMES.index(w)
                if kind == "planted":
                    x = 4.0 * a * gg[SC.SLOT_066, :, wi] + eta[:, wi]
                elif kind == "reliable_null":
                    x = eta[:, wi]
                else:
                    x = 4.0 * a * tgap[:, wi] + eta[:, wi]
                mg[:, col] = np.repeat(s * x, 2)
            elif kd in ("transport", "mispaired"):
                wi = 0 if w == "pos" else 2
                ti = 0 if w == "pos" else 1
                if kind == "planted" and kd == "transport":
                    x = 4.0 * a * gg[SC.SLOT_066, :, wi] * 0.6 + eta_t[:, ti]
                else:
                    x = eta_t[:, ti]
                mg[:, col] = np.repeat(s * x, 2)
            elif kd == "random":
                mg[:, col] = np.repeat(s * 0.02 * g.standard_normal(I), 2)
        mg += 0.02 * g.standard_normal(mg.shape)
        mg[:, 1] = mg[:, 0]
        out[key] = {"index": C.BY_KEY[key].index, "source": C.BY_KEY[key].transport_source, "margin": mg,
                    "passes": passes, "items": items, "item_set": iset, "prompt_item": np.repeat(np.arange(I), 2),
                    "prompt_order": np.tile([0, 1], I), "q_ok": np.ones(P, dtype=bool), "w": wrow, "g": gg,
                    "ok": okk, "gc0": 0.0, "words": words}
    return out


def d2_cards(n: int, n_boot: int) -> dict:
    out = {}
    for kind in ("planted", "reliable_null", "surface"):
        rr = []
        for d in range(n):
            g = np.random.default_rng([C.SMOKE_SEED, 700, ("planted", "reliable_null", "surface").index(kind), d])
            r = SC.score_d2(d2_models(g, kind), 8_000_000 + d, n_boot)
            rr.append({k: r[k] for k in ("GC0", "GC1", "GC2", "GC3")})
        out[kind] = {k: sum(x[k] for x in rr) / n for k in ("GC0", "GC1", "GC2", "GC3")}
        out[kind]["draws"] = n
    return out


# ------------------------------------------------------------------------------------------ dry run

E2E_REPOS = ("Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-1.5B-Instruct",
             "meta-llama/Llama-3.2-1B-Instruct", "meta-llama/Llama-3.2-1B", "gpt2", "gpt2-large",
             "EleutherAI/pythia-410m", "HuggingFaceTB/SmolLM2-1.7B", "ibm-granite/granite-3.1-2b-instruct",
             "TinyLlama/TinyLlama-1.1B-Chat-v1.0", "state-spaces/mamba-790m-hf")


def _frame(X) -> np.ndarray:
    """Anchor distance matrix in the profiles frame (centre on the anchor mean, unit rows, Euclidean)."""
    X = X - X.mean(0)
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    return np.sqrt(np.maximum(0.0, ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)))


def _unit_rows(X) -> np.ndarray:
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)


def write_e2e(root: Path, effect: float = 1.0) -> dict:
    """Made-up stage outputs in the contract's formats for the smoke words (text, layers, d2)."""
    import tvi_prompts as TP
    import tvi_records as TR
    import tvi_steer as TS
    seed = C.SMOKE_SEED
    words = list(C.SMOKE_WORDS)
    n, d = len(words), 32
    g = np.random.default_rng([C.SMOKE_SEED, 900])
    centers = np.repeat(g.standard_normal((2, d)) * 2.0, C.GROUP, 0)
    G0 = centers + g.standard_normal((n, d))
    famf = {f: g.standard_normal((n, d)) for f in C.FAMILIES}
    items = TP.build_items("S", seed)
    keys = []
    for repo in E2E_REPOS:
        row = C.BY_REPO[repo]
        key = C.smoke_key(repo)
        keys.append(key)
        L = row.n_layers
        rl = max(1, int(0.66 * L))
        own = g.standard_normal((n, d))
        core = G0 + 0.6 * famf[row.family] + 0.6 * own
        def rep(l, core=core, L=L, key=key):
            w = math.exp(-((l / L - 0.6) / 0.3) ** 2)
            gl = np.random.default_rng([C.SMOKE_SEED, 901, sum(map(ord, key)), l])
            return w * core + (1 - w) * 2.0 * gl.standard_normal((n, d))
        # layers
        ld = C.stage_dir(root, "layers", key)
        ld.mkdir(parents=True)
        mats, read = {}, {}
        for gname, nz in (("all", 0.0), ("t123", 0.05), ("t4567", 0.05)):
            gn = np.random.default_rng([C.SMOKE_SEED, 902, sum(map(ord, key)), len(gname)])
            stack = []
            for l in range(1, L):
                X = rep(l) + nz * gn.standard_normal((n, d))
                stack.append(_frame(X))
                if l == rl:
                    read[f"S|{gname}"] = _unit_rows(X).astype(np.float32)
            mats[f"S|{gname}"] = np.stack(stack).astype(np.float32)
        read["repeat|S|all"] = read["S|all"].copy()
        files = ["mats.npz", "states_read.npz"]
        C.write_npz_atomic(ld / "mats.npz", **mats)
        C.write_npz_atomic(ld / "states_read.npz", **read)
        if row.d2:
            d2s = {}
            for l in C.d2_layers(L):
                d2s[f"S|unit|{l}"] = _unit_rows(rep(l)).astype(np.float32)
                d2s[f"S|raw|{l}"] = rep(l).astype(np.float32)
            C.write_npz_atomic(ld / "d2_states.npz", **d2s)
            files.append("d2_states.npz")
        C.write_json_atomic(ld / "mats_sha256.json", {f"S|{gn_}|{l}": C.array_sha256(mats[f"S|{gn_}"][l - 1])
                                                      for gn_ in ("all", "t123", "t4567") for l in range(1, L)})
        facts = {"repo": repo, "model_type": row.model_type, "n_layers": L, "hidden": d, "read_layer": rl,
                 "usable_indices": [1, L - 1]}
        C.write_json_atomic(ld / "meta.json", {"mode": "smoke", "key": key, "repo": repo, "model_facts": facts,
                                               "smoke_seed_label": C.SMOKE_SEED_LABEL, "prereg": None,
                                               "made_up": True})
        C.write_done(ld, files + ["mats_sha256.json", "meta.json"], extra={"mode": "smoke"})
        # text (tvi_records' own made-up text writer and simulator: the contract's format by construction)
        if row.text_arm:
            Zt = core + 0.3 * g.standard_normal((n, d))
            D = _frame(Zt)
            D = D / D.max()
            sim = TR._simulate(items, D, 0.3, g)
            TR._write_made_up_text(root, key, items, sim, words, seed)
        # d2
        if row.d2:
            dd = C.stage_dir(root, "d2", key)
            dd.mkdir(parents=True)
            layers = C.d2_layers(L)
            it = TP.build_d2_items("S", seed, E2E_D2_PER_KIND).astype(np.int64)
            I = it.shape[0]
            passes = TS.pass_table(layers)
            ch = {}
            W = np.zeros((4, I, 3), dtype=np.int16)
            Gm = np.zeros((4, I, 3))
            for j, l in enumerate(layers):
                unit = _unit_rows(rep(l))
                ok = np.zeros(I, dtype=bool)
                for i, (q, b, c) in enumerate(it.tolist()):
                    wp, w0, wn, g3, okk = TS.pick_w(unit, q, b, c)
                    W[j, i], Gm[j, i], ok[i] = (wp, w0, wn), g3, okk
                ch[f"w|{j}"], ch[f"g|{j}"], ch[f"ok|{j}"] = W[j], Gm[j].astype(np.float32), ok
                ch[f"D|{j}"] = np.asarray(TS.step_size(rep(l), None, probe_start=0), dtype=np.float32)
            ch["pi|S"] = np.arange(n, dtype=np.int16)
            ch["pi_mis|S"] = TS.within_kind_perm(C.rng(seed, C.SMOKE_SET_INDEX, 5, 3, row.index), n).astype(np.int16)
            mg = np.zeros((2 * I, len(passes)))
            gd = np.random.default_rng([C.SMOKE_SEED, 903, row.index])
            for p in passes:
                if p["kind"] == "own":
                    wi = TS.W_NAMES.index(p["w"])
                    mg[:, p["col"]] = np.repeat(effect * p["s"] * p["a"] * 4 * Gm[p["slot"], :, wi], 2)
                elif p["kind"] == "transport":
                    wi = 0 if p["w"] == "pos" else 2
                    mg[:, p["col"]] = np.repeat(effect * p["s"] * p["a"] * 3 * Gm[SC.SLOT_066, :, wi], 2)
            mg += 0.01 * gd.standard_normal(mg.shape)
            mg[:, 1] = mg[:, 0]
            order = np.tile([0, 1], I).astype(np.int8)
            sgn = np.where(order == 0, 1.0, -1.0)[:, None]          # A is b in order 0, c in order 1
            lab = np.stack([sgn * mg / 2, -sgn * mg / 2], 2).astype(np.float32)
            marg = TS.margins(lab, order)
            if np.abs(marg - mg).max() > 1e-4:
                raise TviError("made-up D2 margins do not read back as b-label minus c-label")
            C.write_json_atomic(dd / "prompt_hashes.json", {"d2_items_sha256": {"S": C.array_sha256(it.astype("<i4"))},
                                                            "token_sha256": "made-up", "n_prompts": 2 * I,
                                                            "seed": None, "smoke_seed_label": C.SMOKE_SEED_LABEL})
            C.write_npz_atomic(dd / "d2_items.npz", items=it.astype(np.int16),
                               item_set=np.full(I, C.SMOKE_SET_INDEX, np.int8),
                               prompt_item=np.repeat(np.arange(I), 2).astype(np.int16), prompt_order=order,
                               q_pos=np.full(2 * I, 10, np.int32), q_ok=np.ones(2 * I, dtype=bool))
            C.write_npz_atomic(dd / "choices.npz", **ch)
            C.write_npz_atomic(dd / "logits.npz", lab=lab, margin=marg.astype(np.float32))
            C.write_json_atomic(dd / "passes.json", {"passes": passes, "cut": [], "layers": list(layers)})
            C.write_json_atomic(dd / "meta.json", {"mode": "smoke", "key": key, "repo": repo, "made_up": True,
                                                   "gc0_max_abs_diff": 0.0, "layers": list(layers)})
            C.write_done(dd, ["prompt_hashes.json", "d2_items.npz", "choices.npz", "logits.npz", "passes.json",
                              "meta.json"], extra={"mode": "smoke"})
    return {"keys": keys}


def dry_run(root: Path, procs: int, n_boot: int) -> dict:
    import tvi_records as TR
    t0 = time.time()
    if root.exists():
        raise SC.Refused(f"refusing to overwrite {root.name}")
    w = write_e2e(root)
    rr = TR.run_records(root, "smoke", C.SMOKE_SEED, None)
    rc = SC.run(root, "smoke", list(range(1, 9)), procs, None, None, None, None, n_boot)
    if rc != 0:
        raise TviError(f"dry run: tvi_score returned {rc}")
    rp = C.stage_dir(root, "score") / "receipt_tvi.json"
    rec = json.loads(rp.read_text(encoding="ascii"))
    res = rec["result"]
    return {"keys": w["keys"], "records_G0T_rule": rr["G0T"], "gate_pass": res["gate_pass"],
            "verdicts": res["verdicts"], "receipt_sha256": C.sha256_file(rp),
            "uncomputable": {g: v["reason"] for g, v in res["gate_status"].items() if not v["computable"]},
            "seconds": round(time.time() - t0, 1)}


# ------------------------------------------------------------------------------------------ main

def cp_interval(k: int, n: int, conf: float = 0.95) -> tuple:
    """Two-sided Clopper-Pearson interval of a binomial share k/n."""
    from scipy.stats import beta
    a = (1.0 - conf) / 2.0
    lo = 0.0 if k == 0 else float(beta.ppf(a, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1.0 - a, k + 1, n - k))
    return lo, hi


def bar_check(cards: dict, block: dict, d2: dict, geq: dict) -> dict:
    """Ruling A11 bars for the own gates: per card, gate and set (one set at one look), the pass share, its 95%
    interval and FAIL when the lower end is above the gate's level (G2 on cards with own 0 and family 0; G3 and
    G3b on every card with own 0). The N-and-R conjunction is a reported row (set 'N&R', bar False), never a
    bar. The block-only G1, part D and G-EQ bars stay point bars at FALSE_PASS_MAX."""
    rates = cards["rates"]
    rows = []
    for v in rates.values():
        sp = v["spec"]
        if sp["own"] != 0:
            continue
        gates = ("G2", "G3", "G3b") if sp["family"] == 0 else ("G3", "G3b")
        for gk in gates:
            n = v["draws"]
            for st in CARD_SETS + ("N&R",):
                k = v["pass_counts"][gk] if st == "N&R" else v["pass_counts_by_set"][st][gk]
                lo, hi = cp_interval(k, n)
                bar = st != "N&R"
                rows.append({"card": sp["id"], "kind": sp["kind"], "gate": gk, "set": st, "bar": bar, "passes": k,
                             "draws": n, "share": k / n, "ci95": [lo, hi], "level": GATE_LEVEL[gk],
                             "fail": bool(bar and lo > GATE_LEVEL[gk]),
                             "blocking": bool(bar and lo > 2 * GATE_LEVEL[gk])})
    point = {"block_G1": block["pass_rate"], "d2_GC1_reliable_null": d2["reliable_null"]["GC1"],
             "d2_GC3_reliable_null": d2["reliable_null"]["GC3"], "d2_GC2_surface": d2["surface"]["GC2"]}
    ok = {k: bool(v <= FALSE_PASS_MAX) for k, v in point.items()}
    geq_ok = geq["false_pass_s002_ok"] is not False
    # ruling D9: every false-pass bar with its count, 95% interval, fail and blocking (fields only; the point
    # bars above and all_ok below stay as built)
    pcount = {"block_G1": (block["pass_rate"], block["draws"]),
              "d2_GC1_reliable_null": (d2["reliable_null"]["GC1"], d2["reliable_null"]["draws"]),
              "d2_GC3_reliable_null": (d2["reliable_null"]["GC3"], d2["reliable_null"]["draws"]),
              "d2_GC2_surface": (d2["surface"]["GC2"], d2["surface"]["draws"])}
    if geq["chosen_bound"] is not None:
        for v in rates.values():
            sp = v["spec"]
            if sp["kind"] == "planted" and sp["own"] == 0.02:
                pcount[f"geq_s002_card{sp['id']}"] = (v["G_EQ_by_bound"][str(geq["chosen_bound"])], v["draws"])
    point_rows = []
    for name, (rate, n) in pcount.items():
        n = int(n)
        k = int(round(float(rate) * n))
        if n < 1 or abs(k / n - float(rate)) > 1e-9:
            raise TviError(f"bar {name}: rate {rate} is not a count over {n} draws")
        lo, hi = cp_interval(k, n)
        point_rows.append({"bar": name, "passes": k, "draws": n, "share": k / n, "ci95": [lo, hi],
                           "level": FALSE_PASS_MAX, "fail": bool(lo > FALSE_PASS_MAX),
                           "blocking": bool(lo > 2 * FALSE_PASS_MAX)})
    any_blocking = bool(any(r["blocking"] for r in rows) or any(r["blocking"] for r in point_rows))
    by_kind = {v["spec"]["kind"]: v for v in rates.values()}
    reported = {"G2_family_only": by_kind["family_only"]["G2"],
                "own_quality_power": {k: by_kind["own_quality"][k] for k in ("G2", "G3", "G3b")}}
    return {"own_gate_rows": rows, "own_gate_failures": [r for r in rows if r["fail"]], "point_bars": point,
            "point_ok": ok, "reported_not_bars": reported, "geq_bound": geq["chosen_bound"],
            "geq_false_pass_s002_ok": geq["false_pass_s002_ok"], "point_bar_rows": point_rows,
            "any_blocking": any_blocking,
            "all_ok": bool(not any(r["fail"] for r in rows) and all(ok.values()) and geq_ok)}


def gpre_summary(out: dict) -> dict:
    """Ruling G-d: the locked G-PRE summary written by full mode next to this file (tvi_gpre.json): the cards,
    the per-set bars, the chosen G-EQ bound, the draws, n_boot and the locked files' sha256 read before any job (the
    scorer's GEQ_BOUND is set from this file afterwards, so tvi_score.py's hash here is the one before)."""
    return {"version": 1, "geq_bound": out["geq"]["chosen_bound"], "geq_rule": out["geq"]["rule"],
            "geq_candidates": out["geq"]["candidates"], "cards": out["power_table"]["rows"],
            "card_specs": out["cards"]["specs"], "per_set_bars": out["bar_check"]["own_gate_rows"],
            "bar_failures": out["bar_check"]["own_gate_failures"], "point_bars": out["bar_check"]["point_bars"],
            "all_ok": out["bar_check"]["all_ok"], "mode": out["mode"], "draws": out["settings"]["draws"],
            "power_draws": out["settings"]["power_draws"], "n_boot": out["settings"]["n_boot"],
            "gate_levels": GATE_LEVEL, "text_keys": list(out["text_keys"]),
            "text_keys_source": out["text_keys_source"], "point_bar_rows": out["bar_check"]["point_bar_rows"],
            "any_blocking": out["bar_check"]["any_blocking"], "locked_sha256": out["locked_sha256"],
            "tvi_score_bound_free_sha256": out["tvi_score_bound_free_sha256"]}


def full_preflight(table_path=None, score_path=None) -> dict:
    """Full mode, before any job (rulings D7, D8): the sealed table must exist (the full G-PRE runs after the
    pilot) and tvi_score.py must carry its GEQ_BOUND line once (the bound-free sha256)."""
    tk, src = text_keys_info(table_path)
    if src != "sealed_table":
        raise SC.Refused(f"full mode needs {C.SEALED_TABLE_NAME} (the full G-PRE runs after the pilot); "
                         f"none next to made_up_tvi.py")
    return {"text_keys": list(tk), "text_keys_source": src,
            "tvi_score_bound_free_sha256": SC.bound_free_sha256(score_path)}


def _txt(g: dict) -> str:
    L = [f"G-PRE made-up check ({g['mode']}): {g['cards']['n']} draws per card with own 0, "
         f"{g['cards'].get('n_power')} per power card, n_boot {g['cards']['n_boot']}",
         ""]
    L.append("card  kind         load     rho  fam   own    G2     G3     G3b    G2&G3  untest  G_EQ(.01/.02/.03/.05)")
    for r in g["power_table"]["rows"]:
        ge = "/".join(f"{r['G_EQ_by_bound'][str(c)]:.2f}" for c in SC.GEQ_CANDIDATES)
        L.append(f"{r['card']:>4}  {r['kind']:<12} {r['loadings']:<8} {r['rho_t']:.1f}  {r['family']:.2f}  "
                 f"{r['own']:.2f}  {r['G2']:.3f}  {r['G3']:.3f}  {r['G3b']:.3f}  {r['G2_and_G3']:.3f}  "
                 f"{r['G3b_untestable']:.2f}    {ge}")
    L.append("")
    L.append(f"G-EQ: chosen bound {g['geq']['chosen_bound']} (rule: {g['geq']['rule']}); false pass at s=0.02 at "
             f"the chosen bound {g['geq']['false_pass_s002_at_chosen']}")
    for c, v in g["geq"]["candidates"].items():
        L.append(f"  bound {c}: pass at s=0 min {v['pass_rate_s0_min']:.3f} mean {v['pass_rate_s0_mean']:.3f}; "
                 f"at s=0.02 max {v['pass_rate_s002_max']:.3f}")
    b = g["block_card"]
    L.append(f"block-only Q1 card: G1 pass rate {b['pass_rate']:.3f} over {b['draws']} draws; floor-and-null-only "
             f"rate {b['floor_and_null_only_rate']:.3f}; mean accuracy given kind {b['mean_acc']}")
    for k, v in g["d2_cards"].items():
        L.append(f"part D card {k}: GC0 {v['GC0']:.3f} GC1 {v['GC1']:.3f} GC2 {v['GC2']:.3f} GC3 {v['GC3']:.3f} "
                 f"({v['draws']} draws)")
    e = g["dry_run"]
    L.append(f"dry run: verdicts {e['verdicts']['combined']}; gates {e['gate_pass']}")
    L.append(f"dry run uncomputable gates: {e['uncomputable']}")
    L.append("")
    L.append("own-gate bars, one set at one look (FAIL when the lower end of the 95% interval is above the level;")
    L.append("the N&R conjunction is reported, not barred):")
    for r in g["bar_check"]["own_gate_rows"]:
        L.append(f"  card {r['card']:>2} {r['kind']:<13} {r['gate']:<4} {r['set']:<3} {r['passes']}/{r['draws']} = "
                 f"{r['share']:.3f} [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}] level {r['level']}  "
                 f"{('FAIL' if r['fail'] else 'ok') if r['bar'] else 'reported'}")
    L.append(f"point bars (at most {FALSE_PASS_MAX}): {g['bar_check']['point_bars']}")
    L.append("false-pass bars with 95% interval (fail: lower end above the level; blocking: above twice it):")
    for r in g["bar_check"]["own_gate_rows"]:
        if r["bar"]:
            L.append(f"  card {r['card']:>2} {r['gate']:<4} {r['set']:<3} {r['passes']}/{r['draws']} "
                     f"[{r['ci95'][0]:.4f}, {r['ci95'][1]:.4f}] level {r['level']} fail {int(r['fail'])} "
                     f"blocking {int(r['blocking'])}")
    for r in g["bar_check"]["point_bar_rows"]:
        L.append(f"  {r['bar']:<22} {r['passes']}/{r['draws']} [{r['ci95'][0]:.4f}, {r['ci95'][1]:.4f}] level "
                 f"{r['level']} fail {int(r['fail'])} blocking {int(r['blocking'])}")
    L.append(f"any_blocking: {g['bar_check']['any_blocking']}; text keys ({g['text_keys_source']}): "
             f"{len(g['text_keys'])}")
    L.append(f"reported, not bars: {g['bar_check']['reported_not_bars']}")
    L.append(f"card job seconds mean {g['cards']['job_seconds_mean']}")
    L.append(f"all G-PRE bars hold: {g['bar_check']['all_ok']}"
             + ("  (quick mode: too few draws to gate the seal)" if g["mode"] == "quick" else ""))
    L.append(f"seconds {g['seconds']}")
    return "\n".join(L) + "\n"


def selftest() -> int:
    """Small CPU check: card shapes and planted shares, one scored draw, part D planted against null."""
    print("made_up_tvi selftest (CPU, made-up data and the stored arrays only)", flush=True)
    t0 = time.time()
    g = np.random.default_rng([C.SMOKE_SEED, 980])
    inp = card({"shared": SHARED, "family": FAMILY, "own": 0.05}, 0.7, "quality", g, 1234, 10)
    for s in CARD_SETS:
        d = inp["sets"][s]
        ok = (d["t"].shape == (len(card_base()["text_keys"]), d["pairs"].shape[0]) and d["h"].shape[0] == len(C.KEYS)
              and np.all(np.isfinite(d["t"])) and np.all(np.isfinite(d["h"])))
        if not ok:
            raise TviError(f"selftest: card arrays on {s} have wrong shapes or non-finite values")
    print("  ok  card arrays have the contract's shapes", flush=True)
    rt = np.concatenate([inp["sets"][s]["rho_t_true"] for s in CARD_SETS])
    rm = np.concatenate([inp["sets"][s]["rho_t"] for s in CARD_SETS])
    da = np.sqrt(rm) - np.sqrt(rt)
    if not (np.all(rm >= 0.05 ** 2) and np.all(rm <= 1.0) and 0.0 < np.abs(da).max() < 0.15 and np.abs(da).mean() < 0.05):
        raise TviError(f"selftest: measured reliability off (max |a_meas - a_true| {np.abs(da).max():.3f})")
    print(f"  ok  the scorer sees a measured reliability (mean |a_meas - a_true| {np.abs(da).mean():.3f}, sd "
          f"{REL_MEAS_SD})", flush=True)
    for kw in ({"instr": INSTRUCT_AXIS}, {"fan": FAN}, {"kron": True}):
        ci = card({"shared": SHARED, "family": 0.0, "own": 0.0}, 0.7, "const", g, 1235, 10, **kw)
        for s in CARD_SETS:
            d = ci["sets"][s]
            if not (np.all(np.isfinite(d["t"])) and np.all(np.isfinite(d["h"])) and np.all(d["rho_t"] > 0)):
                raise TviError(f"selftest: card {kw} on {s} has non-finite values or rho_t <= 0")
    kn = _kron_noise(list(C.KEYS), np.random.default_rng([C.SMOKE_SEED, 983]), 20000)
    kp = list(C.KEYS)
    c_tw = np.corrcoef(kn[kp.index("Qwen2.5-0.5B")], kn[kp.index("Qwen2.5-0.5B-base")])[0, 1]
    c_sb = np.corrcoef(kn[kp.index("Qwen2.5-0.5B")], kn[kp.index("Qwen2.5-3B")])[0, 1]
    c_of = np.corrcoef(kn[kp.index("Qwen2.5-0.5B")], kn[kp.index("gpt2")])[0, 1]
    if not (abs(c_tw - KRON_TWIN) < 0.01 and abs(c_sb - KRON_SIB) < 0.01 and abs(c_of) < 0.03):
        raise TviError(f"selftest: Kronecker noise correlations {c_tw:.3f} {c_sb:.3f} {c_of:.3f}")
    print(f"  ok  instruct-axis, fan and Kronecker cards are finite; noise correlation twins {c_tw:.3f}, siblings "
          f"{c_sb:.3f}, across families {c_of:+.3f}", flush=True)
    r = _card_job((card_specs()[5], 0, 10))
    if not (r["p_B"]["N"] is not None and r["p_B"]["N"] <= SC.G3_ALPHA):
        raise TviError(f"selftest: planted own 0.05 at rho 0.7 gave p_B {r['p_B']['N']} on N")
    print(f"  ok  planted own share is seen by the exact family test (p_B N {r['p_B']['N']:.2e})", flush=True)
    for gk in ("G2", "G3", "G3b"):
        if r[gk] and not all(r["set_pass"][s][gk] for s in CARD_SETS):
            raise TviError(f"selftest: conjunction {gk} passes while a set fails: {r['set_pass']}")
    fake = {"rates": {0: {"spec": {"id": 0, "kind": "null", "own": 0.0, "family": 0.0}, "draws": 1000,
                          "pass_counts": {"G2": 0, "G3": 10, "G3b": 10},
                          "pass_counts_by_set": {"N": {"G2": 2, "G3": 60, "G3b": 20},
                                                 "R": {"G2": 3, "G3": 20, "G3b": 20}}},
                      1: {"spec": {"id": 1, "kind": "family_only", "own": 0.0, "family": 0.1}, "draws": 1000, "G2": 0.9,
                          "pass_counts": {"G2": 900, "G3": 0, "G3b": 0},
                          "pass_counts_by_set": {"N": {"G2": 950, "G3": 5, "G3b": 5},
                                                 "R": {"G2": 950, "G3": 5, "G3b": 5}}},
                      2: {"spec": {"id": 2, "kind": "own_quality", "own": 0.05, "family": 0.05}, "draws": 300,
                          "G2": 1.0, "G3": 1.0, "G3b": 1.0}}}
    bc = bar_check(fake, {"pass_rate": 0.0, "draws": 40},
                   {"reliable_null": {"GC1": 0.0, "GC3": 0.0, "draws": 200}, "surface": {"GC2": 0.0, "draws": 200}},
                   {"false_pass_s002_ok": True, "chosen_bound": 0.02})
    fails = {(x["card"], x["gate"], x["set"]) for x in bc["own_gate_failures"]}
    nrows = len(bc["own_gate_rows"])
    if fails != {(0, "G3", "N")} or nrows != 15 or any(x["fail"] for x in bc["own_gate_rows"] if x["set"] == "N&R"):
        raise TviError(f"selftest: per-set bars {sorted(fails)} over {nrows} rows")
    print("  ok  G-PRE bars are taken per set (a one-set G3 rate of 0.06 fails though the conjunction is 0.01)",
          flush=True)
    _selftest_round4(fake, bc)
    pl = SC.score_d2(d2_models(np.random.default_rng([C.SMOKE_SEED, 981]), "planted"), 1, 50)
    nu = SC.score_d2(d2_models(np.random.default_rng([C.SMOKE_SEED, 982]), "reliable_null"), 1, 50)
    if not (pl["GC1"] and pl["GC2"] and not nu["GC1"]):
        raise TviError(f"selftest: part D planted {pl['GC1']},{pl['GC2']} null {nu['GC1']}")
    print("  ok  part D: planted effect passes GC1 and GC2, a reliable effect unrelated to g fails GC1", flush=True)
    print(f"selftest PASS ({time.time() - t0:.1f} s)", flush=True)
    return 0


def _selftest_round4(fake: dict, bc: dict) -> None:
    """Rulings D7, D8 and D9 in a temporary folder (a copy of tvi_score.py and a made-up sealed table)."""
    import tempfile
    # D9: blocking per bar and any_blocking; all_ok as built
    blk = [x for x in bc["own_gate_rows"] if x["blocking"]]
    if blk or bc["any_blocking"] is not False or len(bc["point_bar_rows"]) != 4 or bc["all_ok"] is not False:
        raise TviError(f"selftest: D9 fields {len(blk)} blocking rows, any_blocking {bc['any_blocking']}, "
                       f"{len(bc['point_bar_rows'])} point rows, all_ok {bc['all_ok']}")
    fk = json.loads(json.dumps(fake))
    fk = {"rates": {int(k): v for k, v in fk["rates"].items()}}
    fk["rates"][0]["pass_counts_by_set"]["N"]["G3"] = 120
    bb = bar_check(fk, {"pass_rate": 0.0, "draws": 40},
                   {"reliable_null": {"GC1": 0.0, "GC3": 0.0, "draws": 200}, "surface": {"GC2": 0.0, "draws": 200}},
                   {"false_pass_s002_ok": True, "chosen_bound": 0.02})
    bp = bar_check(fake, {"pass_rate": 10 / 40, "draws": 40},
                   {"reliable_null": {"GC1": 0.0, "GC3": 0.0, "draws": 200}, "surface": {"GC2": 0.0, "draws": 200}},
                   {"false_pass_s002_ok": True, "chosen_bound": 0.02})
    row_n = [x for x in bb["own_gate_rows"] if (x["card"], x["gate"], x["set"]) == (0, "G3", "N")][0]
    if not (row_n["blocking"] and row_n["ci95"][0] > 2 * GATE_LEVEL["G3"] and bb["any_blocking"] is True
            and bp["any_blocking"] is True and bp["point_bar_rows"][0]["blocking"]):
        raise TviError("selftest: D9 a blocking bar does not set any_blocking")
    print(f"  ok  D9: a one-set G3 rate of 0.06 fails without blocking (lower end "
          f"{[x for x in bc['own_gate_rows'] if x['fail']][0]['ci95'][0]:.4f}); 0.12 blocks (lower end "
          f"{row_n['ci95'][0]:.4f}), as does a block-only G1 rate of 10/40; any_blocking follows", flush=True)
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        # D8: static keys without a table, sealed keys with one; full mode refuses without the table
        tk0, src0 = text_keys_info(d / C.SEALED_TABLE_NAME)
        try:
            full_preflight(d / C.SEALED_TABLE_NAME, HERE / "tvi_score.py")
            refused_full = False
        except SC.Refused:
            refused_full = True
        cut = [k for k in C.TEXT_KEYS if k != "Phi-3.5-mini"]
        C.write_json_atomic(d / C.SEALED_TABLE_NAME, C.made_up_sealed_table(cut))
        own = (HERE / "tvi_score.py").read_bytes()
        # the copy starts from the bound-free form, so the accepted case below tests the None-to-0.02 step also
        # once GEQ_BOUND is set (D14)
        if len(SC.BOUND_LINE_RE.findall(own)) != 1:
            raise TviError("selftest: tvi_score.py does not carry its GEQ_BOUND line exactly once")
        own = SC.BOUND_LINE_RE.sub(b"GEQ_BOUND = None", own, count=1)
        if own.count(b"\nGEQ_BOUND = None\n") != 1:
            raise TviError("selftest: the bound-free copy of tvi_score.py does not carry GEQ_BOUND = None once")
        (d / "tvi_score.py").write_bytes(own)
        pf = full_preflight(d / C.SEALED_TABLE_NAME, d / "tvi_score.py")
        if not (src0 == "static" and list(tk0) == list(C.TEXT_KEYS) and refused_full
                and pf["text_keys_source"] == "sealed_table" and pf["text_keys"] == cut):
            raise TviError(f"selftest: D8 text keys {src0} {len(tk0)}, full refused {refused_full}, "
                           f"{pf['text_keys_source']} {len(pf['text_keys'])}")
        print(f"  ok  D8: {len(tk0)} static text keys without a table, {len(pf['text_keys'])} from a sealed table "
              f"with a cut; full mode refuses to start without the table", flush=True)
        # D7: the summary, then only the bound line set: accepted; a blocking summary: refused
        gs = gpre_summary({"geq": {"chosen_bound": 0.02, "rule": "r", "candidates": {}}, "power_table": {"rows": []},
                           "cards": {"specs": []}, "bar_check": bc, "settings": {"draws": 200, "power_draws": 100,
                                                                                  "n_boot": 200},
                           "locked_sha256": SC.locked_now(d), "mode": "full", **pf})
        gs = json.loads(json.dumps(SC._clean(gs)))
        if "tvi_gpre.json" in gs["locked_sha256"] or gs["gate_levels"]["G3b"] != 0.03125:
            raise TviError("selftest: G-PRE summary hashes itself or carries the wrong G3b level")
        (d / "tvi_score.py").write_bytes(own.replace(b"\nGEQ_BOUND = None\n", b"\nGEQ_BOUND = 0.02\n", 1))
        SC.check_gpre_bound(summary=gs, bound=0.02, folder=d)
        refusals = {}
        for name, edit in (("blocking", {"any_blocking": True}), ("static", {"text_keys_source": "static"}),
                           ("keys", {"text_keys": list(C.TEXT_KEYS)}), ("quick", {"mode": "quick"}),
                           ("draws", {"draws": 2})):
            try:
                SC.check_gpre_bound(summary=dict(gs, **edit), bound=0.02, folder=d)
                refusals[name] = False
            except TviError:
                refusals[name] = True
        (d / "tvi_score.py").write_bytes(own.replace(b"\nGEQ_BOUND = None\n", b"\nGEQ_BOUND = 0.02\n", 1)
                                         + b"# changed\n")
        try:
            SC.check_gpre_bound(summary=gs, bound=0.02, folder=d)
            refusals["score"] = False
        except TviError:
            refusals["score"] = True
        if not all(refusals.values()):
            raise TviError(f"selftest: the sealed scorer accepted a summary it must refuse: {refusals}")
    print("  ok  the G-PRE summary carries the chosen bound, the levels, the locked hashes, the bound-free hash, "
          f"the text keys and the D9 bars; the scorer accepts it after only the bound line was set and refuses "
          f"{sorted(refusals)}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="made_up_tvi: G-PRE and the end-to-end dry run")
    ap.add_argument("--out")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--draws", type=int, default=None)
    ap.add_argument("--power-draws", type=int, default=None)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=None)
    ap.add_argument("--block-draws", type=int, default=None)
    ap.add_argument("--d2-draws", type=int, default=None)
    a = ap.parse_args()
    if a.selftest:
        try:
            return selftest()
        except TviError as e:
            print(f"FAIL: {e}", file=sys.stderr)
            return 1
    if not a.out:
        ap.error("give --out OUT (or --selftest)")
    t0 = time.time()
    q = a.quick
    draws = a.draws if a.draws is not None else (2 if q else 200)
    power_draws = a.power_draws if a.power_draws is not None else (2 if q else 100)
    n_boot = a.n_boot if a.n_boot is not None else (20 if q else 200)
    block_draws = a.block_draws if a.block_draws is not None else (1 if q else 40)
    d2_draws = a.d2_draws if a.d2_draws is not None else (5 if q else 200)
    try:
        gdir = C.stage_dir(a.out, "gpre")
        C.refuse_existing(gdir / "gpre.json", gdir / "made_up_tvi.txt")
        if not q:
            C.refuse_existing(HERE / SC.GPRE_NAME)
            pre = full_preflight()
        else:
            tkq, srcq = text_keys_info()
            pre = {"text_keys": list(tkq), "text_keys_source": srcq,
                   "tvi_score_bound_free_sha256": SC.bound_free_sha256()}
        # ruling D7: the summary records the locked files' sha256 read before any job; a locked file (tvi_score.py
        # included) that changes during the run makes the run refuse at its end
        locked0 = C.locked_sha256()
        gdir.mkdir(parents=True, exist_ok=True)
        print(f"[gpre] mode {'quick' if q else 'full'}: draws {draws} (power cards {power_draws}), n_boot "
              f"{n_boot}, block "
              f"draws {block_draws}, d2 draws {d2_draws}, procs {a.procs} (resumable: finished jobs in "
              f"{gdir.name}/jobs are kept and skipped)", flush=True)
        cards = run_cards(draws, a.procs, n_boot, gdir / "jobs", power_draws)
        if [card_base()["text_keys_source"], list(card_base()["text_keys"])] != \
                [pre["text_keys_source"], pre["text_keys"]]:
            raise TviError("the text keys of the cards differ from the ones read before the jobs (the sealed "
                           "table appeared or changed during the run): give a new --out")
        geq = geq_power(cards)
        pt = power_table(cards)
        C.write_json_atomic(gdir / f"cards_table_{len(cards['draws'])}.json",
                            SC._clean({"power_table": pt, "geq": geq}), overwrite=True)
        blocks = []
        for d in range(block_draws):
            bp = gdir / "jobs" / f"block_draw{d:04d}.json"
            if bp.exists():
                blocks.append(json.loads(bp.read_text(encoding="ascii")))
            else:
                blocks.append(SC._clean(q1_block_card(np.random.default_rng([C.SMOKE_SEED, 600, d]), a.procs,
                                                      n_null=2000 if q else C.NB * 100, seed=9_000_000 + d)))
                C.write_json_atomic(bp, blocks[-1])
            print(f"[gpre] block card {d + 1}/{block_draws}: G1 {blocks[-1]['pass']} mean {blocks[-1]['mean']}",
                  flush=True)
        block = {"draws": block_draws, "pass_rate": sum(b["pass"] for b in blocks) / block_draws,
                 "floor_and_null_only_rate": sum(b["floor_and_null_only"] for b in blocks) / block_draws,
                 "mean_acc": float(np.mean([b["mean"] for b in blocks if b["mean"] is not None]))
                 if any(b["mean"] is not None for b in blocks) else None, "per_draw": blocks}
        d2p = gdir / "jobs" / f"d2_cards_{d2_draws}.json"
        if d2p.exists():
            d2 = json.loads(d2p.read_text(encoding="ascii"))
        else:
            d2 = SC._clean(d2_cards(d2_draws, n_boot if q else 2000))
            C.write_json_atomic(d2p, d2)
        print(f"[gpre] part D cards done ({d2_draws} draws each)", flush=True)
        e2p = gdir / "e2e_summary.json"
        if e2p.exists():
            e2e = json.loads(e2p.read_text(encoding="ascii"))
        else:
            k = 0
            while (gdir / f"e2e_try{k}").exists():
                k += 1
            e2e = SC._clean(dry_run(gdir / f"e2e_try{k}", a.procs, max(n_boot, 50)))
            e2e["folder"] = f"e2e_try{k}"
            C.write_json_atomic(e2p, e2e)
        print(f"[gpre] dry run: {e2e['verdicts']['combined']} ({e2e['seconds']} s)", flush=True)
        bc = bar_check(cards, block, d2, geq)
        out = {"mode": "quick" if q else "full", "settings": {"draws": draws, "power_draws": power_draws,
                                                               "n_boot": n_boot,
                                                               "block_draws": block_draws, "d2_draws": d2_draws,
                                                               "procs": a.procs},
               "planted": {"shared": SHARED, "family": FAMILY, "own_levels": OWN_LEVELS, "rho_levels": RHO_LEVELS,
                           "hidden_family_share": HIDDEN_FAMILY, "twin_keep": TWIN_KEEP, "half_noise": HALF_NOISE},
               "cards": {k: v for k, v in cards.items() if k != "draws"}, "geq": geq, "power_table": pt,
               "block_card": block, "d2_cards": d2, "dry_run": e2e, "bar_check": bc,
               "locked_sha256": locked0, "versions": C.env_facts(None),
               "text_keys": pre["text_keys"], "text_keys_source": pre["text_keys_source"],
               "tvi_score_bound_free_sha256": pre["tvi_score_bound_free_sha256"],
               "seconds": round(time.time() - t0, 1)}
        if SC.bound_free_sha256() != pre["tvi_score_bound_free_sha256"]:
            raise TviError("tvi_score.py changed during the run: give a new --out")
        if C.locked_sha256() != locked0:
            moved = sorted(f for f, h in C.locked_sha256().items() if locked0.get(f) != h)
            raise TviError(f"a locked file changed during the run ({moved}): give a new --out")
        C.write_json_atomic(gdir / "gpre.json", SC._clean(out))
        if not q:
            C.write_json_atomic(HERE / SC.GPRE_NAME, SC._clean(gpre_summary(out)))
            print(f"[gpre] wrote {SC.GPRE_NAME} (G-EQ bound {out['geq']['chosen_bound']}): set GEQ_BOUND in "
                  f"tvi_score.py to it and lock the file", flush=True)
        txt = _txt(SC._clean(out))
        with open(gdir / "made_up_tvi.txt", "w", encoding="ascii", newline="\n") as f:
            f.write(txt)
        print(txt, flush=True)
        return 0
    except SC.Refused as e:
        print(f"FAIL: {e}", file=sys.stderr)
        return 2
    except TviError as e:
        print(f"FAIL: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
