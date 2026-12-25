"""Text against insides, the second plan: the scorer of the same run outputs with list R taken out.

Every rule of the earlier plan holds with R taken out: sets J and N, gated N, J the selection set; G1R is not
computed; the own, depth and twin rules read N alone. The locked modules of the earlier plan (tvi_common,
tvi_stats, tvi_score) are imported and called unchanged; nothing in them is edited or reassigned. This module
narrows the locked World, runs the locked stages 1 to 7, runs the exploratory readings and the negative control
(tvi_kinds_extras.py, never part of a verdict), and ends every path that started stage 1 in a receipt:

  - a computed receipt (exit 0): the verdict of the second plan's fence, checked against verdict_kinds();
  - a STOP receipt (exit 6): a stage raised; result.not_computed_stage = n, scored by the fence to
    NO_VERDICT__STAGE_n_NOT_COMPUTED; final, never scored again. Where the fence cannot score a computed run (a
    derived gate refuses, a stage-8 check fails) the receipt is the stage-8 STOP. The verdict is never null
    (ruling K3-8): a STOP receipt that the lab's rescore cannot score is not written (exit 4);
  - no receipt (exit 4): MemoryError, OSError, an interrupt, a stage file that changed between the preflight's
    read and the run's read (kept so by ruling K3-15), or a receipt that could not be built or written;
    resumable with --resume;
  - refused before stage 1 (exit 3): nothing written but, at most, the score folder and its lock file.

No exit code of its own (rulings K3-2, K3-3): the locked stage 3 searches with multiprocessing.Pool, which raises
nothing when a worker dies; the stage then waits for ever. No watchdog is built in: the lead ends such a hang by
killing the scorer's own process tree by pid. A scorer killed from outside (by the lead, the outside guard or the
system) leaves no exit code of its own: its parent sees 1 or the killer's code. It is resumed like exit 4.
concurrent.futures.BrokenExecutor stays among the abort classes, but no code path of this scoring raises it.

Search cache (rulings K3-1, K5-1): the locked stage 3 keeps its searched batches in DIR/search_cache/*.npz,
written in place by np.savez (no temporary name), so an abort or a kill during a write can leave a file cut short.
Only the locked stage 3 reads that folder (tvi_score.py line 1278), so the check runs once, right before stage 3
runs (at a fresh start or at a resume after stage 0, 1 or 2), and at no other time: every such file is opened and
each member read whole; a file that cannot be opened or read whole, for whatever reason (an OSError while reading
it included), is recorded in the identity file's "cache_dropped" as {"resume": k, "stage": 3, "file": name, "why":
exception class} (k: 0 for the fresh start, k for the k-th resume) BEFORE it is removed, then removed (a file that
vanished in between counts as removed) and the removal printed; stage 3 searches its batch again from its own
seeds and gives the same values. The receipt copies that list ([] for a clean run). A removal is never a refusal;
a failed identity write or a failed removal is an abort (exit 4) of stage 3 whose message starts "search-cache
check before stage 3: "; after a failed removal the entry stands, and the next attempt meets the file again and
records it again. A cache file damaged after stage 3 is read by nobody: it is not checked, removed or recorded.

A STOP that cannot be written as a receipt (the lab's rescore cannot score it, twice) exits 4 and writes none
(ruling K4-10): the folder then resumes from the stage files on disk, so a resume runs the stopped stage again
from the same inputs and seeds, and a stage that stopped for a reason in its inputs stops again.

Seed (ruling K2-1): every random stream of the scoring, the negative control's stratum 9 included, draws from the
EARLIER plan's seal seed (the leading 16 hex digits of its sha256, as tvi_common.seal_line gives it). The second
plan's own seal seed is read with its seal record and used for nothing. The receipt says "seed_source":
"earlier plan".

Resume (ruling K2-2): --resume takes a score folder whose identity file names this plan, the earlier plan, the
seed and the inputs manifest, that holds no receipt, and either no stage file or the stage files 1..m with an
intact chain (with or without the extras file). Every resume is appended to the identity file's "resumes"; the
receipt's resumed_after_stage is that list. Resumes are started by hand, one at a time (ruling K3-15); every
attempt is appended before any of its stages runs, an attempt that then aborts included, so the list counts
attempts. When attempts that end at the same stage stop the scoring (three in a row) is the rule of the plan's
section 7 (ruling K5-2), applied by the runner: such a scoring did not complete and has no receipt. A start
without --resume needs a FRESH score folder (ruling K3-13 a): absent, empty, or holding only
scoring_lock_kinds (the runner uses the same rule). One process at a time: an operating-system lock on the file
scoring_lock_kinds in the score folder, held until the process ends.

    python -B tvi_score_kinds.py --plan FINAL2 --run-plan FINAL1 --out OUT --score-dir DIR [--procs 8] [--resume]
    python -B tvi_score_kinds.py --selftest
    python -B tvi_score_kinds.py --print-fence
    python -B tvi_score_kinds.py --check-fence FINAL2

Contract: CONTRACT_K.md sections 1 to 6 and 9, with the rulings RULINGS_K1.md, RULINGS_K2.md (K2-13 is the
interface) and RULINGS_K3.md, which overrides both. Nothing is ever written under OUT.
Ids such as K3-1 name the lead's working notes of this plan's build, which are not in the repository; the plan's
text is the authority.
"""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")      # one BLAS thread per process, as the locked scorer sets it

import sys                                # noqa: E402
from pathlib import Path                  # noqa: E402

HERE = Path(__file__).resolve().parent


def _locked_dir() -> Path:
    """The folder that holds the locked tvi_score.py: next to this file (the sealed layout), else the folder
    named by TVI_LOCKED_DIR (the build layout, where the new files sit in their own folder)."""
    if (HERE / "tvi_score.py").is_file():
        return HERE
    env = os.environ.get("TVI_LOCKED_DIR")
    if env and (Path(env) / "tvi_score.py").is_file():
        return Path(env).resolve()
    raise ImportError("tvi_score.py is neither next to tvi_score_kinds.py nor in the folder TVI_LOCKED_DIR names")


try:
    LOCKED_DIR = _locked_dir()
except ImportError as _e:
    if __name__ == "__main__":
        print(f"REFUSED before stage 1: {_e}", file=sys.stderr)
        sys.exit(3)
    raise
if str(LOCKED_DIR) not in sys.path:
    sys.path.insert(0, str(LOCKED_DIR))

import argparse                           # noqa: E402
import concurrent.futures                 # noqa: E402
import copy                               # noqa: E402
import gc                                 # noqa: E402
import hashlib                            # noqa: E402
import importlib.util                     # noqa: E402
import json                               # noqa: E402
import multiprocessing                    # noqa: E402
import re                                 # noqa: E402
import time                               # noqa: E402
import traceback                          # noqa: E402

import numpy as np                        # noqa: E402

import tvi_common as C                    # noqa: E402
import tvi_score as T                     # noqa: E402

TviError = C.TviError

# ------------------------------------------------------------------------------------------ constants

RUN_PREREG_NAME = "PREREG_text_vs_insides_2026_12_23.md"    # the earlier plan, under which the outputs were made
SELF_NAME = "tvi_score_kinds.py"
EXTRAS_NAME = "tvi_kinds_extras.py"
INPUTS_NAME = "tvi_kinds_inputs.json"
NEW_FILES = (SELF_NAME, EXTRAS_NAME, INPUTS_NAME)            # sha256 checked in HERE (the folder of this file)
PLAN_TABLE = NEW_FILES + (RUN_PREREG_NAME,)                  # rows of the plan's new-files table
NEW_TABLE_HEADING = "### new locked files (sha256)"
NEW_TABLE_ROW = re.compile(r"^\|\s*`([A-Za-z0-9_.\-]+)`\s*\|\s*`([0-9a-f]{64})`\s*\|\s*$")

RECEIPT_NAME = "receipt_tvi_kinds.json"
EXTRAS_FILE = "extras_kinds.json"
IDENTITY_FILE = "scoring_identity_kinds.json"    # binds a score folder to one plan, seed and input manifest
IDENTITY_KEYS = ("prereg_sha256", "run_prereg_sha256", "seed", "manifest_sha256")   # compared at a resume
LOCK_FILE = "scoring_lock_kinds"                 # an operating-system lock: one scorer per score folder
SEED_SOURCE = "earlier plan"                     # ruling K2-1: the scoring seed is the earlier plan's seal seed
SEED_SOURCE_OTHER = "rehearsal"                  # ruling K3-19 d: a library caller that scores with another seed
INPUT_FOLDERS = ("prompts", "layers", "text", "d2", "records")
CACHE_DIR = "search_cache"                       # the locked stage 3's searched batches (tvi_score.py line 1278)
CACHE_MEMBERS = ("tag", "out")                   # the members run_forward._phase writes and reads back
CACHE_STAGES = (3,)                              # ruling K5-1: checked once, right before stage 3 (its only reader)
CACHE_ABORT_PREFIX = "search-cache check before stage 3: "   # ruling K5-1 c: an abort raised inside the check
K_CTRL = 1000                                    # decoys of the negative control (ruling K1-13)

SETS, GATED, JSET = ("J", "N"), ("N",), "J"

# The 15 raw gates: the earlier plan's GATE_IDS without G1R (tvi_score.py line 88), in the same order.
RAW_GATES = tuple(g for g in T.GATE_IDS if g != "G1R")
DERIVED = ("O_UNT", "O_INCONSISTENT", "O_SEEN", "O_BSS", "O_OFO")
OWN_OF = {"O_UNT": "OWN_AXIS_UNTESTABLE", "O_INCONSISTENT": "INCONSISTENT", "O_SEEN": "OWN_SEEN",
          "O_BSS": "OWN_SEEN_BEYOND_SIZE_SIBLINGS", "O_OFO": "OWN_OR_FAMILY_ONLY"}
OWN_NEEDS_GEQ = ("SHARED_AND_FAMILY_ONLY", "SHARED_MAP_ONLY")    # need a G-EQ bound; GEQ_BOUND is None
# The earlier join tokens speak about R (a set without kinds); the two that can occur are renamed (ruling K1-9).
JOIN_RENAME = {"JOINS_WITHIN_KINDS_ONLY": "JOINS_WITHIN_KINDS", "NO_WORD_JOIN": "NO_JOIN_WITHIN_KINDS"}
STAGES = (1, 2, 3, 4, 5, 6, 7)
RESULT_PART = {1: "stage1", 2: "stage2", 3: "partA", 4: "partB", 5: "partC", 6: "partE", 7: "partD"}

# The stages each raw gate reads (as tvi_score.gate_pass_from reads them, lines 1628-1683). A STOP receipt keeps
# a gate's number only when every stage it reads was written; the others read 0 with the reason.
GATE_STAGES = {"G0T": (1,), "G0H": (2,), "G1": (3,), "G2": (4, 5), "G2_untestable": (4, 5), "G3": (4, 5),
               "G3b": (2, 4, 5), "G3b_untestable": (2,), "G_EQ": (6,), "G_EQ_dropped": (), "G_L1": (5,),
               "GC0": (7,), "GC1": (7,), "GC2": (7,), "GC3": (7,)}

# Bar texts. G0T, G0H and G1 come from the stage files (their texts name J and N through W.sets); the others are
# the locked texts of gate_pass_from with "on N and R" / "on a gated set" read as "on N".
BARS = {
    "G0T": f"at least {T.G0T_MIN_RECORDS} records enter on each of ['J', 'N']",
    "G0H": "every loaded model: repeat rows cosine >= 0.999; every stored model: per-word cosine >= 0.999 against "
           "run_forward.load() on all 576 words",
    "G1": "J and N: pooled within-kind accuracy given the right kind >= 0.25, >= 0.08 above the best impostor, "
          "ceil(2n/3) records above their 99th null percentile",
    "G2": "on N at one look: sign flip over text families (F >= 8) p <= 0.005 and bootstrap lower bound of "
          "own-minus-other > 0",
    "G2_untestable": "fewer than 8 text families with an own cell on N at look 1, and the same at look 2 or look 2 "
                     "not computed (own axis OWN_AXIS_UNTESTABLE)",
    "G3": "on N at one look: exact within-family p(B) <= 0.025 and pooled lower bound > 0",
    "G3b": f"at least {T.G3B_MIN_PAIRS} testable pairs; crossover > 0 in each and pooled lower bound > 0 on N at "
           "one look",
    "G3b_untestable": f"fewer than {T.G3B_MIN_PAIRS} testable twin pairs",
    "G_EQ": "upper bound of own/rho_t below the sealed bound on N in ceil(2n/3) of n models",
    "G_EQ_dropped": "GEQ_BOUND is None",
    "G_L1": "depth gain lower bound > 0 on N in ceil(2n/3) of n models",
    "GC0": "zero hook <= 1e-3, finite, split-half >= 0.30; at least 3 of 4 models remain",
    "GC1": "item-bootstrap lower bound of mean Gamma > 0 in at least 3 models",
    "GC2": "g coefficient lower bound > 0 in every GC1-passing model",
    "GC3": "lower bound of mean(Gamma_transport - Gamma_mispaired) > 0 in at least 3 of 4 pairs",
}
BARS_FROM_STAGE = ("G0T", "G0H", "G1")
BARS_RENAMED = ("G2", "G2_untestable", "G3", "G3b", "G_EQ", "G_L1")   # the texts that differ from the locked ones

# Exit codes (contract section 2).
EXIT_COMPUTED, EXIT_REFUSED, EXIT_ABORTED, EXIT_STOP = 0, 3, 4, 6
ABORT_HINT = ("no receipt; this attempt is recorded in scoring_identity_kinds.json; resume by hand with --resume, "
              "one at a time; when attempts ending at the same stage stop the scoring (three in a row) is the rule "
              "of the plan's section 7")

# Not caught as a STOP: the run is resumable from its last stage file (ruling K1-7). Everything else is a STOP.
# BrokenExecutor is kept, but nothing here raises it: the locked stage 3 uses multiprocessing.Pool, which waits for
# ever when a worker dies (ruling K3-2: the lead kills the process tree; resumed like exit 4).
ABORT_CLASSES = (MemoryError, OSError, KeyboardInterrupt, SystemExit, concurrent.futures.BrokenExecutor,
                 multiprocessing.ProcessError)


class Refusal(TviError):
    """A check before stage 1 failed: nothing is written, exit 3."""


class StageFileChanged(TviError):
    """A stage file read by the preflight is not the file the run reads: exit 4, no receipt. It is the one class
    outside the abort classes that does not end in a STOP receipt; ruling K3-15 keeps it so (K2-3 alone would
    make it a STOP). If the change broke the chain, a later --resume is refused (exit 3) until the lead rules."""


def is_abort(e: BaseException) -> bool:
    return isinstance(e, ABORT_CLASSES)


# ------------------------------------------------------------------------------------------ verdict and fence

def _check_gp(gp: dict) -> None:
    """A gate_pass record must name every raw gate with 0 or 1; the locked verdict() reads a missing key as 0,
    which must never happen silently here. G1R may be present (it is overridden with 0)."""
    missing = [g for g in RAW_GATES if g not in gp]
    extra = [g for g in gp if g not in RAW_GATES and g != "G1R"]
    bad = [g for g in RAW_GATES if g in gp and (isinstance(gp[g], bool) or gp[g] not in (0, 1))]
    if missing or extra or bad:
        raise TviError(f"gate_pass: missing {missing}, unknown {extra}, not 0 or 1 {bad}")


def verdict_kinds(gp: dict) -> dict:
    """Ruling K1-9: the locked verdict() with G1R held at 0, the two join tokens renamed; every other token as
    the locked verdict() returns it; INVALID stays INVALID."""
    _check_gp(gp)
    v = dict(T.verdict(dict(gp, G1R=0)))
    if v["apparatus"] == "INVALID":
        return v
    v["join"] = JOIN_RENAME[v["join"]]     # with G1R at 0 the locked join is one of the two renamed tokens
    v["combined"] = "__".join(x for x in (v["join"], v["own"], v["causal"], v["depth"]) if x)
    return v


def derived_gates(gp: dict) -> dict:
    """The five own-axis gates of the fence: each 1 iff the locked own axis reads that token; all 0 means
    INCONCLUSIVE (or INVALID, decided by G0T and G0H). The two SHARED_* tokens need a G-EQ bound; with
    GEQ_BOUND None the scorer's gate_pass always has G_EQ 0 and G_EQ_dropped 1, so they cannot occur. An
    assignment that gives one is refused rather than read as INCONCLUSIVE."""
    v = verdict_kinds(gp)
    if v["apparatus"] == "INVALID":
        return {d: 0 for d in DERIVED}
    if v["own"] in OWN_NEEDS_GEQ:
        raise TviError(f"own axis {v['own']} needs a G-EQ bound; this plan has none (G_EQ {gp['G_EQ']}, "
                       f"G_EQ_dropped {gp['G_EQ_dropped']})")
    return {d: int(v["own"] == OWN_OF[d]) for d in DERIVED}


# One decision list per axis (read in row order: the earliest matching row decides). The fence is their product in
# lexicographic order, which is again read in row order and gives the product of the axis readings (the axes read
# disjoint gates).
_JOIN_ROWS = (({"G1": True}, "JOINS_WITHIN_KINDS"), ({"G1": False}, "NO_JOIN_WITHIN_KINDS"))
_OWN_ROWS = tuple(({o: o == d for o in DERIVED}, OWN_OF[d]) for d in DERIVED) + \
    (({o: False for o in DERIVED}, "INCONCLUSIVE"),)
_CAUSAL_ROWS = (({"GC0": False}, "VOID"),
                ({"GC0": True, "GC1": True, "GC2": True, "GC3": True}, "READ_GEOMETRY_USED_AND_TRANSPORTS"),
                ({"GC0": True, "GC1": True, "GC2": True, "GC3": False}, "READ_GEOMETRY_USED"),
                ({"GC0": True}, "CORRELATIONAL_ONLY"))     # GC0 and not (GC1 and GC2): reached after the rows above
_DEPTH_ROWS = (({"G_L1": True}, "DEPTH_MATTERS"), ({"G_L1": False}, ""))
FENCE_GATES = tuple(f"NC_S{n}" for n in range(1, 9)) + ("G0T", "G0H", "G1") + DERIVED + \
    ("GC0", "GC1", "GC2", "GC3", "G_L1")


def _no_verdict(n: int) -> str:
    return f"NO_VERDICT__STAGE_{n}_NOT_COMPUTED"


# Ruling K3-7: what each raw gate of the fence rests on, said as the earlier plan's text says it (its gate table,
# its section on sizes and power, its G-PRE section 5 and point-bar table). Prose: no scorer reads it.
_GPRE_POINT = "G-PRE (the earlier plan's made-up-data check, section 5) measured it as a point bar at 0.05: "
POWER_BASIS = {
    "G0T": f"apparatus check, no error rate claimed: at least {T.G0T_MIN_RECORDS} records enter on each of J and N "
           f"(stage 1, records alone; split-half reliability bar {T.REL_MIN['J']} on J and N); the earlier plan "
           f"required {T.G0T_MIN_RECORDS} on R too, with the bar {T.REL_MIN['R']} there",
    "G0H": "apparatus check, no error rate claimed: the earlier plan's hidden-side rule, unchanged (repeat rows "
           "cosine >= 0.999 on N for every loaded model; per-word cosine >= 0.999 against the stored arrays for "
           "every stored model on all 576 words; the locked stage 2 reads J, N and R for it under both plans)",
    "G1": "the earlier plan's join gate and bars on J and N, unchanged (stage 3 reads J and N under both plans); "
          + _GPRE_POINT + "the block-only G1 false pass on J, 0 of 40 draws (95% CP [0.0000, 0.0881]); no other "
          "false-pass rate of G1 was measured",
    "GC0": "apparatus check, no error rate claimed: the earlier plan's steering rule, unchanged (stage 7 reads no "
           "word set)",
    "GC1": "the earlier plan's bar, unchanged (stage 7 reads no word set); " + _GPRE_POINT + "GC1 under a reliable "
           "null, 0 of 200 draws (95% CP [0.0000, 0.0183])",
    "GC2": "the earlier plan's bar, unchanged (stage 7 reads no word set); " + _GPRE_POINT + "GC2 under a "
           "surface-driven effect, 0 of 200 draws (95% CP [0.0000, 0.0183])",
    "GC3": "the earlier plan's bar, unchanged (stage 7 reads no word set); " + _GPRE_POINT + "GC3 under a reliable "
           "null, 0 of 200 draws (95% CP [0.0000, 0.0183])",
    "G_L1": "no false-pass rate measured (the earlier plan measured none for G-L1); read on N alone, where the "
            "earlier plan required N and R, so it is easier to pass than the earlier rule; the layer is chosen on J",
}


def gates_fence() -> dict:
    """The second plan's gates fence (contract section 6): eight could-not-compute rows, one row per valid
    verdict string, INVALID last; read in row order by the lab's rescore."""
    gates = {}
    for n in range(1, 9):
        gates[f"NC_S{n}"] = {"metric": "result.not_computed_stage", "op": "==", "value": n,
                             "power_basis": "not a test: the scorer records the stage it could not compute"}
    for g in ("G0T", "G0H", "G1"):
        gates[g] = {"metric": f"result.gate_pass.{g}", "op": ">=", "value": 1, "power_basis": POWER_BASIS[g]}
    for d in DERIVED:
        gates[d] = {"metric": f"result.derived.{d}", "op": ">=", "value": 1,
                    "power_basis": "derived by the scorer, no rate of its own: 1 iff the earlier plan's own-axis rule "
                                   "(its verdict function), applied to the raw gates G0T, G0H, G2, G2_untestable, G3, "
                                   "G3b, G3b_untestable, G_EQ and G_EQ_dropped, reads " + OWN_OF[d] + "; G2, G3, G3b "
                                   "and twin testability are judged on N alone (the earlier plan: on N and on R), "
                                   "which makes them easier to pass; the earlier plan measured the sizes of G2, G3 "
                                   "and G3b per set at one look (V1, and G-PRE with N and R apart)"}
    for g in ("GC0", "GC1", "GC2", "GC3", "G_L1"):
        gates[g] = {"metric": f"result.gate_pass.{g}", "op": ">=", "value": 1, "power_basis": POWER_BASIS[g]}
    if tuple(gates) != FENCE_GATES:
        raise TviError("gates_fence: gate order differs from FENCE_GATES")
    rows = [{"when": {f"NC_S{n}": True}, "verdict": _no_verdict(n)} for n in range(1, 9)]
    for jw, jv in _JOIN_ROWS:
        for ow, ov in _OWN_ROWS:
            for cw, cv in _CAUSAL_ROWS:
                for dw, dv in _DEPTH_ROWS:
                    when = dict({"G0T": True, "G0H": True}, **jw, **ow, **cw, **dw)
                    rows.append({"when": when, "verdict": "__".join(x for x in (jv, ov, cv, dv) if x)})
    rows.append({"when": {}, "verdict": "INVALID"})
    return {"receipt_pointer": "", "gates": gates, "outcomes": rows, "smoke_verdict": "SMOKE_NOT_SCORED"}


def fence_values(result: dict) -> dict:
    """The fence's gate values from a receipt's result block, read as the fence's metrics read them."""
    vals = {f"NC_S{n}": result["not_computed_stage"] == n for n in range(1, 9)}
    for g in FENCE_GATES[8:]:
        src = result["derived"] if g in DERIVED else result["gate_pass"]
        vals[g] = src[g] >= 1
    return vals


def fence_verdict(fence: dict, vals: dict) -> str:
    """The earliest matching row (the reading of styxx.prereg_ci; used by the selftest, never instead of rescore)."""
    for row in fence["outcomes"]:
        if all(vals[g] == b for g, b in row["when"].items()):
            return row["verdict"]
    raise TviError("fence_verdict: no row matches")


def _strict_json(text: str):
    def no_dup(pairs):
        keys = [k for k, _ in pairs]
        if len(keys) != len(set(keys)):
            raise TviError(f"duplicate key in the plan's gates block: {sorted(k for k in keys if keys.count(k) > 1)}")
        return dict(pairs)
    return json.loads(text, object_pairs_hook=no_dup)


def _prereg_core():
    """styxx.prereg_ci.core from the work tree, loaded through the locked T._prereg_rescore() guard."""
    rescore = T._prereg_rescore()
    return sys.modules[rescore.__module__], rescore


def check_fence(plan_bytes: bytes):
    """None when the plan's gates block (selected as the lab's rescore selects it) equals gates_fence(), else
    the reason."""
    core, _ = _prereg_core()
    dec = core._decision(plan_bytes)
    if dec["form"] != "gates":
        return f"the plan holds no gates decision ({dec['code']}: {dec['detail']})"
    try:
        spec = _strict_json(dec["block"])
    except (ValueError, TviError) as e:
        return f"the plan's gates block is not strict JSON: {e}"
    if spec != gates_fence():
        want = gates_fence()
        diff = [k for k in sorted(set(spec) | set(want)) if spec.get(k) != want.get(k)]
        return f"the plan's gates block differs from this scorer's fence in {diff}"
    return None


# ------------------------------------------------------------------------------------------ the world

def make_world(out, score_dir, info1: dict, seed: int, n_boot: int = T.N_BOOT, procs: int = 8):
    """Contract 3.g, way (b) of the reuse report: the locked World in sealed mode, built with the EARLIER plan's
    seal record (records, layers and d2 name its sha256; tvi_score.py lines 1036, 1206, 1579) and the seed it
    is given (in the sealed scoring the EARLIER plan's seal seed, ruling K2-1; a rehearsal may give its own), then
    narrowed to J and N before any input is read. No seal or manifest check here."""
    W = T.World(out, "sealed", seed, info1, n_boot, procs)
    if hasattr(W, "_rec") or W._mats or W._hv:
        raise TviError("make_world: the locked World read inputs before it was narrowed")
    W.sets, W.gated = SETS, GATED
    W.r_join = ()
    W.words = {s: W.words[s] for s in SETS}
    W.score_dir = Path(score_dir)
    # the locked __init__ sets jset J and kind_join (J, N); check that the narrowed world holds no R anywhere
    if W.jset != JSET or tuple(W.kind_join) != ("J", "N"):
        raise TviError(f"make_world: jset {W.jset}, kind_join {W.kind_join}")
    for name in ("sets", "gated", "r_join", "kind_join"):
        if "R" in getattr(W, name):
            raise TviError(f"make_world: World.{name} still names R")
    if "R" in W.words or sorted(W.words) != ["J", "N"]:
        raise TviError("make_world: World.words holds a set other than J and N")
    if W.seed != int(seed) or W.prereg is not info1:
        raise TviError("make_world: seed or seal record not taken as given")
    return W


def _world_fingerprint(W) -> tuple:
    """What the receipt reads from W after the extras ran; the extras must leave it as it was."""
    return (W.out, W.mode, W.seed, json.dumps(W.prereg, sort_keys=True, default=str), W.n_boot, tuple(W.sets),
            tuple(W.gated), W.jset, tuple(W.kind_join), tuple(W.r_join), tuple(sorted(W.words)),
            tuple(len(W.words[s]) for s in sorted(W.words)), tuple(W.keys), tuple(W.d2), W.score_dir)


# ------------------------------------------------------------------------------------------ stop records

def _scrub(text: str, W=None) -> str:
    """No local path in a receipt: the run folders and code folders become tags, any other drive path <path>."""
    roots = []
    if W is not None:
        roots += [(W.score_dir, "<DIR>"), (W.out, "<OUT>")]
    roots += [(LOCKED_DIR, "<LOCKED>"), (HERE, "<HERE>")]
    for p, tag in sorted(roots, key=lambda r: -len(str(r[0]))):
        for form in {str(p), Path(p).as_posix(), str(p).replace("\\", "/")}:
            text = text.replace(form, tag)
    return re.sub(r"[A-Za-z]:[\\/][^\s'\",;)]*", "<path>", text)


_SCRUB_KEYS = ("reason", "error", "message", "detail")


def _scrub_texts(obj, W=None):
    """Ruling K3-14: every text recorded under a key reason, error, message or detail, at any depth (the
    exception texts of the extras among them), passes _scrub before it reaches a receipt."""
    if isinstance(obj, dict):
        return {k: (_scrub(v, W) if isinstance(v, str) and k in _SCRUB_KEYS else _scrub_texts(v, W))
                for k, v in obj.items()}
    if isinstance(obj, list):
        return [_scrub_texts(v, W) for v in obj]
    return obj


def _stop_record(n: int, e: BaseException, W=None) -> dict:
    frames = traceback.extract_tb(e.__traceback__) if e.__traceback__ is not None else []
    tail = [f"{Path(f.filename).name}:{f.lineno} {f.name}" for f in frames[-8:]]
    where = f"{Path(frames[-1].filename).name}:{frames[-1].lineno}" if frames else None
    return {"stage": n, "class": type(e).__name__, "message": _scrub(str(e), W), "where": where, "tail": tail}


# ------------------------------------------------------------------------------------------ the stages

def _stage_sha(W, n: int) -> str:
    return C.sha256_file(W.stage_path(n))


def _read_chain(W, upto: int, expect_sha: dict | None = None) -> dict:
    """Stage files 1..upto read with the locked reader W.need; each must name the files before it on disk, and
    (expect_sha {n: sha256}) each must be the file an earlier read saw. A failure names the file."""
    st = {n: W.need(n) for n in range(1, upto + 1)}
    sha = {n: _stage_sha(W, n) for n in st}
    for n in st:
        name = T.STAGE_FILES[n]
        if expect_sha is not None and expect_sha.get(n) != sha[n]:
            raise TviError(f"{name} is not the file the preflight read (sha256 {sha[n]}, "
                           f"preflight {expect_sha.get(n)})")
        want = {str(j): sha[j] for j in range(1, n)}
        if st[n].get("prior_stage_sha256") != want:
            raise TviError(f"{name} does not name the stage files 1..{n - 1} on disk: the staged order is broken")
    return st


def check_search_cache(score_dir, resume_k: int, stage: int, log=print, on_drop=None) -> list:
    """Rulings K3-1, K4-10 and K5-1. Every DIR/search_cache/*.npz is opened with numpy and each member is read
    whole inside a try; a file that cannot be opened or read whole FOR WHATEVER REASON (a file cut short, a bad zip,
    a missing member tag or out, and also an OSError such as a PermissionError while opening or reading it) is
    handed to on_drop(entry) BEFORE it is removed (main() writes the entry to the identity file there, so neither a
    failed removal nor a kill after it can lose it), then removed with unlink(missing_ok=True) (a file that vanished
    between the listing and the removal counts as removed) and the removal printed. Returns the entries
    {"resume": resume_k, "stage": stage, "file": name, "why": exception class} of the files removed; resume_k is 0
    for the fresh start and k for the k-th resume. MemoryError and an interrupt propagate; an OSError while listing
    the folder, in on_drop or while removing a file propagates too: an abort (exit 4); after a failed removal the
    entry stands and the next attempt records the file again. A removal is never a refusal: only the locked stage
    3 reads the cache, and it searches a missing batch again from its own seeds, which gives the same values.
    run_stages calls it only right before stage 3 (stage = 3)."""
    cdir = Path(score_dir) / CACHE_DIR
    if not cdir.is_dir():
        return []
    dropped = []
    for p in sorted(cdir.glob("*.npz")):
        why = None
        try:
            with np.load(p, allow_pickle=False) as z:
                names = list(z.files)
                for name in names:
                    np.asarray(z[name])
            missing = [mb for mb in CACHE_MEMBERS if mb not in names]
            if missing:
                raise KeyError(f"no member {missing}")
        except (MemoryError, KeyboardInterrupt, SystemExit):
            raise
        except Exception as e:                  # noqa: BLE001  (BadZipFile, EOFError, ValueError, zlib.error, ...)
            why = type(e).__name__
        if why is None:
            continue
        entry = {"resume": int(resume_k), "stage": int(stage), "file": p.name, "why": why}
        if on_drop is not None:
            on_drop(dict(entry))                # the entry is on record before the file is touched (ruling K5-1 b)
        gc.collect()                            # a failed np.load may leave its handle to the collector (Windows)
        p.unlink(missing_ok=True)               # a file that vanished since the listing counts as removed
        dropped.append(entry)
        again = ("stage 3 searches its batch again from its own seeds" if stage <= 3
                 else "no later stage reads it (stage 3 has run)")
        log(f"[kinds] search cache: {p.name} could not be read whole ({why}): removed before stage {stage}; "
            f"{again}")
    return dropped


def _load_extras():
    """tvi_kinds_extras.compute from the file next to this one, by path (never another module on sys.path)."""
    p = HERE / EXTRAS_NAME
    if not p.is_file():
        raise TviError(f"{EXTRAS_NAME} not found next to {SELF_NAME}")
    spec = importlib.util.spec_from_file_location("tvi_kinds_extras", p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["tvi_kinds_extras"] = mod
    spec.loader.exec_module(mod)
    return mod.compute, C.sha256_file(p)


def _run_extras(W, st: dict, k_ctrl: int, extras, log) -> dict:
    """Section 7 and ruling K2-4. An abort class from the extras (MemoryError, OSError, an interrupt) propagates:
    the run aborts (exit 4, no receipt) and is resumable. Every other Exception (an import error among them) is
    recorded (computable false, class and message) and the receipt goes on. Every text recorded under reason,
    error, message or detail passes _scrub (ruling K3-14). The extras get a copy of the stage outputs, and the
    world must come back unchanged (checked after the call; a change is a stage-8 stop)."""
    t0 = time.time()
    rec = {"k_ctrl": int(k_ctrl), "source": None, "source_sha256": None}
    before = _world_fingerprint(W)
    try:
        if extras is None:
            fn, rec["source_sha256"] = _load_extras()
            rec["source"] = EXTRAS_NAME
        else:
            fn, rec["source"] = extras, "harness callable"
        out = fn(W, copy.deepcopy(st), int(k_ctrl))
        if not isinstance(out, dict) or not isinstance(out.get("exploratory"), dict) \
                or not isinstance(out.get("control"), dict):
            raise TviError("the extras did not return {'exploratory': {...}, 'control': {...}}")
        rec.update(exploratory=_scrub_texts(T._clean(out["exploratory"]), W),
                   control=_scrub_texts(T._clean(out["control"]), W), error=None)
    except Exception as e:                                              # noqa: BLE001  (rulings K1-13, K2-4)
        if is_abort(e):
            raise
        err = _stop_record(8, e, W)
        reason = f"the extras failed: {err['class']}: {err['message']}"
        rec.update(exploratory={"computable": False, "reason": reason},
                   control={"computable": False, "reason": reason}, error=err)
        log(f"[kinds] extras failed ({err['class']} at {err['where']}); recorded, the receipt goes on")
    if _world_fingerprint(W) != before:
        raise TviError("the extras changed the world the receipt reads")
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


def _reusable_extras(ef: Path, want: dict):
    """The extras file of an earlier attempt, if it names exactly the stage files 1..7 on disk (want) and holds an
    exploratory and a control record (dicts); else None (absent, unreadable, naming other files or lacking a
    record: the extras are computed again). An OSError propagates (abort)."""
    if not ef.is_file():
        return None
    try:
        ext = json.loads(ef.read_text(encoding="ascii"))
    except (ValueError, UnicodeDecodeError):
        return None
    if not isinstance(ext, dict) or ext.get("stage_sha256") != want:
        return None
    if not isinstance(ext.get("exploratory"), dict) or not isinstance(ext.get("control"), dict):
        return None
    return ext


def _note_drop(state: dict, entry: dict, on_cache_drop) -> None:
    """One removal of the search-cache check: appended to the state's cache_dropped at once, and the whole list
    handed to on_cache_drop (main(): the identity file) before the file is removed (rulings K4-10, K5-1)."""
    state["cache_dropped"].append(dict(entry))
    if on_cache_drop is not None:
        on_cache_drop(list(state["cache_dropped"]))


def run_stages(W, start_at: int = 1, stages=None, k_ctrl: int = K_CTRL, log=print, extras=None, resumes=None,
               expect_sha=None, cache_dropped=None, on_cache_drop=None) -> dict:
    """Stages start_at..7 with the locked stage functions (stages: None, or a dict {n: callable} that replaces
    some of them; a test harness only), then the extras and their file. start_at = m + 1 > 1 reads stage files
    1..m with the locked reader and checks their chain (and, with expect_sha {n: sha256}, that each is the file
    the preflight read) before anything runs: a failure there raises StageFileChanged naming the file (exit 4);
    an abort class raised there propagates.
    The extras file of an earlier attempt is reused only if its stage_sha256 names the stage files 1..7 on disk;
    otherwise the extras are computed again and the file is replaced (atomic rename; ruling K2-2).
    extras: None (tvi_kinds_extras.py next to this file) or a callable (a test harness only).
    resumes: the list for the receipt's resumed_after_stage (main() passes the identity file's list); None gives
    [start_at - 1] for start_at > 1 and [] otherwise.
    The search cache (rulings K3-1, K4-10, K5-1): right before stage 3 runs (fresh or resumed) and at no other
    time, check_search_cache removes every cache file that cannot be read whole; each entry (resume =
    len(resumes): 0 for the fresh start, k for the k-th resume; stage 3) is added to cache_dropped (the earlier
    attempts' list) and on_cache_drop(whole list) is called (main() rewrites the identity file there) BEFORE the
    file is removed, one call per file. An abort class there is an abort of stage 3 whose message starts with
    CACHE_ABORT_PREFIX. A resume after stage 3 checks no cache: no later stage and not the extras read it.
    Returns {"st", "stopped", "aborted", "extras", "resumed_after_stage", "cache_dropped", "t0"}."""
    fns = {1: T.stage1, 2: T.stage2, 3: T.stage3, 4: T.stage4, 5: T.stage5, 6: T.stage6, 7: T.stage7}
    if stages:
        unknown = [n for n in stages if n not in fns]
        if unknown:
            raise TviError(f"run_stages: no stage {unknown}")
        fns.update(stages)
    if not 1 <= int(start_at) <= 8:
        raise TviError(f"run_stages: start_at {start_at} is not 1..8")
    if resumes is None:
        resumes = [int(start_at) - 1] if start_at > 1 else []
    state = {"st": {}, "stopped": None, "aborted": None, "extras": None,
             "resumed_after_stage": [int(x) for x in resumes], "cache_dropped": list(cache_dropped or []),
             "t0": time.time()}
    resume_k = len(state["resumed_after_stage"])
    if start_at > 1:
        try:
            state["st"] = _read_chain(W, start_at - 1, expect_sha)
        except BaseException as e:              # noqa: BLE001  (an abort class propagates; nothing else is a stop)
            if is_abort(e):
                raise
            raise StageFileChanged(f"a stage file changed between the preflight's read and the run's read: "
                                   f"{type(e).__name__}: {_scrub(str(e), W)}") from e
    for n in range(start_at, 8):
        in_check = False
        try:
            if W.stage_path(n).exists():         # write_stage would refuse it only after the stage's work
                raise T.Refused(f"refusing to overwrite {W.stage_path(n).name}")
            if n in CACHE_STAGES:
                in_check = True
                check_search_cache(W.score_dir, resume_k, n, log, on_drop=lambda e: _note_drop(state, e, on_cache_drop))
                in_check = False
            ts = time.time()
            res = fns[n](W)
            res["seconds_stage"] = round(time.time() - ts, 1)
            W.write_stage(n, res)
            state["st"][n] = W.need(n)          # keep what is on disk, as stage 8 and the reader see it
        except BaseException as e:              # noqa: BLE001  (classified at once; nothing is swallowed)
            msg = _scrub(str(e), W)
            if is_abort(e):
                if in_check:                    # ruling K5-1 c: an abort of the cache check says so; stage stays 3
                    msg = CACHE_ABORT_PREFIX + msg
                state["aborted"] = {"stage": n, "class": type(e).__name__, "message": msg}
            else:
                state["stopped"] = _stop_record(n, e, W)
            log(f"[kinds] stage {n} raised {type(e).__name__}: {msg}")
            return state
    try:
        ef = W.score_dir / EXTRAS_FILE
        ext = _reusable_extras(ef, {str(n): _stage_sha(W, n) for n in STAGES})
        if ext is not None:
            log(f"[kinds] {EXTRAS_FILE} of an earlier attempt names the stage files on disk: read back, not computed")
        else:
            if ef.exists():
                log(f"[kinds] {EXTRAS_FILE} of an earlier attempt does not name the stage files on disk: computed "
                    f"again and replaced")
            ext = _run_extras(W, state["st"], k_ctrl, extras, log)
            ext["stage_sha256"] = {str(n): _stage_sha(W, n) for n in STAGES}
            C.write_json_atomic(ef, ext, overwrite=ef.exists())
        state["extras"] = ext
    except BaseException as e:                  # noqa: BLE001
        if is_abort(e):
            state["aborted"] = {"stage": 8, "class": type(e).__name__, "message": _scrub(str(e), W)}
        else:
            state["stopped"] = _stop_record(8, e, W)
        log(f"[kinds] extras step raised {type(e).__name__}: {_scrub(str(e), W)}")
    return state


# ------------------------------------------------------------------------------------------ gates

def gates_from_stages(st: dict) -> tuple:
    """(gate_pass, gate_status) of the 15 raw gates from the stage outputs present, exactly as
    tvi_score.gate_pass_from (lines 1628-1683) computes them, without G1R and with bar texts on N. A gate whose
    stages are not all present reads 0, computable false (a STOP receipt only)."""
    gp, status = {}, {}
    s1, s2, s3, s4, s5, s6, s7 = (st.get(n) for n in STAGES)
    for g in RAW_GATES:
        lost = [n for n in GATE_STAGES[g] if n not in st]
        if lost:
            gp[g] = 0
            status[g] = T.gate(BARS[g], None, 0, computable=False, reason=f"stage {lost[0]} was not computed")
    if s1 is not None:
        gp["G0T"], status["G0T"] = s1["gate"]["G0T"]["pass"], s1["gate"]["G0T"]
    if s2 is not None:
        gp["G0H"], status["G0H"] = s2["gate"]["G0H"]["pass"], s2["gate"]["G0H"]
        gp["G3b_untestable"] = int(bool(s2["n_testable"] < T.G3B_MIN_PAIRS))
        status["G3b_untestable"] = T.gate(BARS["G3b_untestable"], s2["n_testable"], gp["G3b_untestable"])
    if s3 is not None:
        gp["G1"], status["G1"] = s3["gate"]["G1"]["pass"], s3["gate"]["G1"]
    if s4 is not None and s5 is not None:
        for g in ("G2", "G3", "G3b"):
            gp[g] = int(bool(s4.get(g)) or bool(s5.get(g)))
        gp["G2_untestable"] = int(T._g2_untestable(s4, s5))
        status["G2"] = T.gate(BARS["G2"], {"look1": s4.get("G2"), "look2": s5.get("G2"),
                                           "untestable_sets_look1": s4.get("G2_untestable_sets"),
                                           "untestable_sets_look2": s5.get("G2_untestable_sets")}, gp["G2"],
                              computable=bool(s4.get("computable")) and not gp["G2_untestable"],
                              reason=s4.get("reason") or ("fewer than 8 text families with an own cell"
                                                          if gp["G2_untestable"] else None))
        status["G2_untestable"] = T.gate(BARS["G2_untestable"],
                                         {"look1": s4.get("G2_untestable_sets"), "look2": s5.get("G2_untestable_sets"),
                                          "look2_computable": bool(s5.get("computable"))}, gp["G2_untestable"])
        status["G3"] = T.gate(BARS["G3"], {"look1": s4.get("G3"), "look2": s5.get("G3")}, gp["G3"],
                              computable=bool(s4.get("computable")), reason=s4.get("reason"))
        if s2 is not None:
            status["G3b"] = T.gate(BARS["G3b"], {"look1": s4.get("G3b"), "look2": s5.get("G3b"),
                                                 "n_testable": s2["n_testable"]}, gp["G3b"],
                                   computable=bool(s4.get("computable")), reason=s4.get("reason"))
    if s5 is not None:
        gp["G_L1"] = int(bool(s5.get("G_L1")))
        status["G_L1"] = T.gate(BARS["G_L1"], s5.get("G_L1_counts"), gp["G_L1"],
                                computable=bool(s5.get("computable")), reason=s5.get("reason"))
    if s6 is not None:
        gp["G_EQ"] = int(bool(s6.get("G_EQ")) and T.GEQ_BOUND is not None)
        status["G_EQ"] = T.gate(BARS["G_EQ"], {"bound": T.GEQ_BOUND, "n_pass": (s6.get("result") or {}).get("n_pass"),
                                               "n": (s6.get("result") or {}).get("n_models")}, gp["G_EQ"],
                                computable=T.GEQ_BOUND is not None and bool(s6.get("computable")),
                                reason="G-EQ dropped before the seal" if T.GEQ_BOUND is None else s6.get("reason"))
    gp["G_EQ_dropped"] = int(T.GEQ_BOUND is None)        # reads no stage (as in the locked code)
    status["G_EQ_dropped"] = T.gate(BARS["G_EQ_dropped"], T.GEQ_BOUND, gp["G_EQ_dropped"])
    if s7 is not None:
        r7 = s7.get("result") or {}
        for g in ("GC0", "GC1", "GC2", "GC3"):
            gp[g] = int(bool(s7.get(g)))
            status[g] = T.gate(BARS[g], {"remaining": r7.get("remaining"), "gc1_models": r7.get("gc1_models"),
                                         "gc3_pairs_passing": r7.get("gc3_pairs_passing")}, gp[g],
                               computable=bool(s7.get("computable")), reason=s7.get("reason"))
    gp = {g: int(gp[g]) for g in RAW_GATES}
    status = {g: status[g] for g in RAW_GATES}
    return gp, status


def _agree_with_locked(W, st: dict, gp: dict, status: dict) -> None:
    """Contract section 5: T.gate_pass_from(W) (which re-reads the stage files) and the numbers here agree on
    every shared key; the status records agree in everything but the six bar texts that say N."""
    gpT, statusT, stT = T.gate_pass_from(W)
    if json.dumps(T._clean(stT), sort_keys=True) != json.dumps(T._clean(st), sort_keys=True):
        raise TviError("the stage files on disk differ from the stage outputs the scorer holds")
    if set(gpT) - {"G1R"} != set(gp):
        raise TviError(f"gate keys differ from T.gate_pass_from: {sorted(set(gpT) ^ set(gp))}")
    bad = [g for g in gp if int(gpT[g]) != gp[g]]
    for g in gp:
        a, b = T._clean(statusT[g]), T._clean(status[g])
        for f in ("observed", "pass", "computable", "reason"):
            if a.get(f) != b.get(f):
                bad.append(f"{g}.{f}")
        if g not in BARS_RENAMED and a.get("bar") != b.get("bar"):
            bad.append(f"{g}.bar")
    if bad:
        raise TviError(f"the scorer's gates differ from T.gate_pass_from on {bad}")


# ------------------------------------------------------------------------------------------ the receipt

def _result_block(st: dict, n_stop: int, stopped, extras) -> dict:
    if n_stop:
        try:
            gp, status = gates_from_stages(st)
        except Exception as e:                  # noqa: BLE001  (the STOP receipt is still written, gates 0)
            why = f"the stage outputs could not be read: {type(e).__name__}"
            gp = {g: int(g == "G_EQ_dropped" and T.GEQ_BOUND is None) for g in RAW_GATES}
            status = {g: T.gate(BARS[g], None, gp[g], computable=False, reason=why) for g in RAW_GATES}
            # G_EQ_dropped reads no stage: computable, as gates_from_stages writes it, so its pass reads 1
            # (ruling K4-9; a status of pass 0 beside gate_pass 1 would contradict itself)
            status["G_EQ_dropped"] = T.gate(BARS["G_EQ_dropped"], T.GEQ_BOUND, gp["G_EQ_dropped"])
        derived, verdicts = {d: 0 for d in DERIVED}, None
    else:
        gp, status = gates_from_stages(st)
        derived, verdicts = derived_gates(gp), verdict_kinds(gp)
    why = f"not run: the scoring stopped at stage {n_stop}"
    parts = {}
    for part in ("exploratory", "control"):
        if not extras:
            parts[part] = {"computable": False, "reason": why}
        elif isinstance(extras.get(part), dict):
            parts[part] = extras[part]
        else:                                   # never from _run_extras (verdict-path F2): kept, never raised
            parts[part] = {"computable": False, "reason": f"the extras record holds no {part} record"}
    res = {"not_computed_stage": int(n_stop), "stopped": stopped, "gate_pass": gp, "derived": derived,
           "gate_status": status, "verdicts": verdicts, "exploratory": parts["exploratory"],
           "control": parts["control"]}
    for n in STAGES:
        res[RESULT_PART[n]] = st.get(n)
    return res


def own_verdict(result: dict) -> str:
    """The verdict this module gives a result block: the stop string, or verdict_kinds' combined string."""
    n = result["not_computed_stage"]
    return _no_verdict(n) if n else verdict_kinds(result["gate_pass"])["combined"]


def score_receipt(plan_bytes: bytes, receipt: dict) -> tuple:
    """The lab's rescore of the receipt by the plan's fence. Returns (rescore output, problem or None): a
    problem when rescore refuses, or its verdict is not own_verdict(), or the fence is not total, has a cover
    code or an unreachable row (tvi_score._fence_mismatch)."""
    _, rescore = _prereg_core()
    sc = rescore(plan_bytes, receipt)
    if sc["code"] is not None:
        return sc, f"rescore refuses: {sc['code']} {sc['detail']}"
    return sc, T._fence_mismatch(sc, {"combined": own_verdict(receipt["result"])})


def _inputs(W, st: dict) -> dict:
    """tvi_score.stage8's inputs record (lines 1769-1784), plus the manifest and extras files' sha256."""
    inputs = {"text": {}, "layers": {}, "d2": {}, "records": {}, "prompt_hashes": {}}
    for stage in ("text", "layers", "d2"):
        root = C.stage_dir(W.out, stage)
        for k in W.keys:
            dn = root / k / C.DONE_NAME
            if dn.is_file():
                inputs[stage][k] = C.sha256_file(dn)
                if stage == "text":
                    ph = root / k / "prompt_hashes.json"
                    inputs["prompt_hashes"][k] = json.loads(ph.read_text(encoding="utf-8"))
    inputs["records"]["all"] = C.sha256_file(C.stage_dir(W.out, "records") / C.DONE_NAME)
    inputs["stage_files"] = {str(n): _stage_sha(W, n) for n in STAGES if n in st}
    gp_file = T.HERE / T.GPRE_NAME
    inputs["gpre_sha256"] = C.sha256_file(gp_file) if gp_file.is_file() else None
    mf = HERE / INPUTS_NAME
    inputs["manifest_sha256"] = C.sha256_file(mf) if mf.is_file() else None
    ef = W.score_dir / EXTRAS_FILE
    inputs["extras_sha256"] = C.sha256_file(ef) if ef.is_file() else None
    return inputs


def _stage8_checks(W, state: dict, plan_bytes: bytes, plan_info: dict, run_info: dict, test_mode: bool) -> None:
    """What tvi_score.stage8 checks (lines 1758-1779), the identities of the two plans and the seed (the earlier
    plan's seal seed, ruling K2-1; the second plan's own seed is not read); any failure raises."""
    st = state["st"]
    if sorted(st) != list(STAGES):
        raise TviError(f"stage files {sorted(st)} are not 1..7")
    if hashlib.sha256(plan_bytes).hexdigest() != plan_info["sha256"]:
        raise TviError("the plan's bytes are not the bytes of its seal record")
    if W.seed != int(run_info["seed"]):                        # ruling K2-1: the earlier plan's seal seed
        raise TviError("the world's seed is not the earlier plan's seal seed")
    if not test_mode and int(W.seed) != int(run_info["sha256"][:16], 16):
        raise TviError("the seed is not the leading 16 hex digits of the earlier plan's sha256")
    if W.prereg is None or W.prereg.get("sha256") != run_info["sha256"]:
        raise TviError("the world was not built from the earlier plan's seal record")
    moved = T._input_mismatch(st, W.input_digest(), list(W.d2))
    if moved:
        raise TviError(f"the inputs on disk are not the inputs the stages read: {moved}")
    disk = _read_chain(W, 7)
    if json.dumps(disk, sort_keys=True) != json.dumps(st, sort_keys=True):
        raise TviError("a stage file changed after it was written")
    ext = json.loads((W.score_dir / EXTRAS_FILE).read_text(encoding="ascii"))
    held = json.loads(json.dumps(T._clean(state["extras"])))
    if ext.get("stage_sha256") != {str(n): _stage_sha(W, n) for n in STAGES} or ext != held:
        raise TviError(f"{EXTRAS_FILE} does not match the stage files or the extras the scorer holds")
    bad = check_fence(plan_bytes)
    if bad:
        raise TviError(bad)


def seed_source(W, run_info: dict) -> str:
    """Ruling K3-19 d: "earlier plan" only when the world's seed is the earlier plan's seal seed as the preflight
    checks it (run_info's seed, equal to the leading 16 hex digits of run_info's sha256); any other seed (a
    rehearsal or another library caller) gives "rehearsal". main() passes the preflight's info1, whose seed the
    preflight has checked so, and can only write "earlier plan"."""
    try:
        own = int(run_info["seed"]) == int(str(run_info["sha256"])[:16], 16)
        same = int(W.seed) == int(run_info["seed"])
    except (KeyError, TypeError, ValueError):
        return SEED_SOURCE_OTHER
    return SEED_SOURCE if own and same else SEED_SOURCE_OTHER


def build_receipt(W, state: dict, plan_path: str, plan_bytes: bytes, plan_info: dict, run_info: dict,
                  test_mode: bool = False) -> tuple:
    """(receipt, exit code). A computed run that passes every stage-8 check gets the fence's verdict (0); a
    failing check (the fence cannot score it, a derived gate refuses) makes it a STOP receipt at stage 8; a stage
    stop stays a STOP receipt of its stage (6). Ruling K3-8: the verdict is never null. A STOP receipt that the
    lab's rescore cannot score raises TviError (the caller tries once more, then exits 4 with no receipt). An
    abort class raised here propagates (the caller exits 4 and writes nothing). The receipt copies the state's
    cache_dropped (ruling K3-1). Its seed_source is seed_source(W, run_info) (ruling K3-19 d)."""
    if state.get("aborted"):
        raise TviError("an aborted run has no receipt; resume it")
    st, stopped = state["st"], state["stopped"]
    head = {"prereg": plan_path, "prereg_sha256": plan_info["sha256"], "seed": int(W.seed),
            "seed_source": seed_source(W, run_info),
            "run_prereg": run_info.get("path"), "run_prereg_sha256": run_info["sha256"], "smoke": False,
            "test_mode": bool(test_mode)}
    try:
        head["locked_sha256"] = C.locked_sha256()
        head["locked_kinds_sha256"] = {f: (C.sha256_file(HERE / f) if (HERE / f).is_file() else None)
                                       for f in NEW_FILES}
    except BaseException as e:                  # noqa: BLE001  (an abort class propagates; else a stage-8 stop)
        if is_abort(e):
            raise
        why = {"computable": False, "reason": f"{type(e).__name__}: {_scrub(str(e), W)}"}
        head["locked_sha256"], head["locked_kinds_sha256"] = why, why
        if stopped is None:
            stopped = _stop_record(8, e, W)
    try:
        versions = C.env_facts(None)
    except Exception as e:                      # noqa: BLE001  (versions inform; they never stop a receipt)
        versions = {"computable": False, "reason": f"{type(e).__name__}: {_scrub(str(e), W)}"}
    tail = {"versions": versions, "resumed_after_stage": list(state["resumed_after_stage"]),
            "cache_dropped": [dict(x) for x in (state.get("cache_dropped") or [])]}
    if stopped is None:
        try:
            _stage8_checks(W, state, plan_bytes, plan_info, run_info, test_mode)
            result = _result_block(st, 0, None, state["extras"])
            _agree_with_locked(W, st, result["gate_pass"], result["gate_status"])
            receipt = dict(head, inputs=_inputs(W, st), **tail, seconds=round(time.time() - state["t0"], 1),
                           result=T._clean(result))
            sc, bad = score_receipt(plan_bytes, receipt)
            if bad:
                raise TviError(bad)
            receipt.update(verdict=sc["verdict"], gates=sc["gates"], gates_sha256=sc["gates_sha256"])
            return receipt, EXIT_COMPUTED
        except BaseException as e:              # noqa: BLE001
            if is_abort(e):
                raise
            stopped = _stop_record(8, e, W)
    result = _result_block(st, stopped["stage"], stopped, state["extras"])
    try:
        inputs = _inputs(W, st)
    except Exception as e:                      # noqa: BLE001  (a STOP receipt is written without them)
        inputs = {"computable": False, "reason": f"{type(e).__name__}: {_scrub(str(e), W)}"}
    receipt = dict(head, inputs=inputs, **tail, seconds=round(time.time() - state["t0"], 1), result=T._clean(result))
    receipt.update(_score_stop(plan_bytes, receipt, W))
    return receipt, EXIT_STOP


def _score_stop(plan_bytes: bytes, receipt: dict, W=None) -> dict:
    """Ruling K3-8: {verdict, gates, gates_sha256} of a STOP receipt as the lab's rescore gives them; raises
    TviError when the rescore refuses or gives no verdict (never a null verdict). An exception of the rescore
    propagates."""
    sc, bad = score_receipt(plan_bytes, receipt)
    if bad or not sc.get("verdict"):
        raise TviError(f"the fence could not score the STOP receipt of stage "
                       f"{receipt['result']['not_computed_stage']}: {_scrub(str(bad or 'no verdict'), W)}")
    return {"verdict": sc["verdict"], "gates": sc["gates"], "gates_sha256": sc["gates_sha256"]}


def write_receipt(W, receipt: dict) -> str:
    """DIR/receipt_tvi_kinds.json, written once through a temporary name and a rename; returns its sha256."""
    return C.write_json_atomic(W.score_dir / RECEIPT_NAME, T._clean(receipt))


# ------------------------------------------------------------------------------------------ before stage 1

def new_files_table(text: str) -> dict:
    """{name: sha256} from the plan's table under NEW_TABLE_HEADING (rows | `name` | `<64 hex>` |, up to the
    next heading). The heading must occur once and the rows must name exactly PLAN_TABLE, each once."""
    lines = text.split("\n")
    at = [i for i, ln in enumerate(lines) if ln.strip() == NEW_TABLE_HEADING]
    if len(at) != 1:
        raise Refusal(f"the plan holds the heading {NEW_TABLE_HEADING!r} {len(at)} times, not once")
    rows = {}
    for ln in lines[at[0] + 1:]:
        if ln.startswith("#"):
            break
        m = NEW_TABLE_ROW.match(ln)
        if m:
            if m.group(1) in rows:
                raise Refusal(f"the new-files table lists {m.group(1)} twice")
            rows[m.group(1)] = m.group(2)
    if sorted(rows) != sorted(PLAN_TABLE):
        raise Refusal(f"the new-files table names {sorted(rows)}, not {sorted(PLAN_TABLE)}")
    return rows


def _check_inputs(out: Path) -> str:
    """Contract 3.e: every manifest file exists under OUT with its size and sha256, and no other file exists
    under the five input folders. Returns the manifest's sha256."""
    mf = HERE / INPUTS_NAME
    man = json.loads(mf.read_text(encoding="ascii"))
    listed = {}
    for f in man["files"]:
        p = out / f["path"]
        if not p.is_file():
            raise Refusal(f"input {f['path']} is missing")
        if p.stat().st_size != f["bytes"] or C.sha256_file(p) != f["sha256"]:
            raise Refusal(f"input {f['path']} differs from the manifest")
        listed[f["path"]] = f
    for top in INPUT_FOLDERS:
        for dirpath, _dirs, files in os.walk(out / top):
            for name in files:
                rel = (Path(dirpath) / name).relative_to(out).as_posix()
                if rel not in listed:
                    raise Refusal(f"input folder holds a file the manifest does not list: {rel}")
    return C.sha256_file(mf)


def _identity_resumes(idf) -> list:
    """The "resumes" list of an identity file: ints 0..7, never decreasing (an identity file written before the
    list existed reads as [])."""
    ra = idf.get("resumes", [])
    if not isinstance(ra, list) or not all(isinstance(x, int) and not isinstance(x, bool) and 0 <= x <= 7 for x in ra) \
            or any(y < x for x, y in zip(ra, ra[1:])):
        raise Refusal(f"--resume: {IDENTITY_FILE} holds resumes {ra!r}, not a never-decreasing list of 0..7")
    return list(ra)


CACHE_ENTRY_KEYS = ("resume", "stage", "file", "why")


def _identity_cache_dropped(idf) -> list:
    """The "cache_dropped" list of an identity file (ruling K3-1): entries {"resume", "stage", "file", "why"};
    an identity file written before the key existed reads as []."""
    cd = idf.get("cache_dropped", [])
    ok = isinstance(cd, list) and all(
        isinstance(x, dict) and tuple(sorted(x)) == tuple(sorted(CACHE_ENTRY_KEYS))
        and all(isinstance(x[k], int) and not isinstance(x[k], bool) for k in ("resume", "stage"))
        and all(isinstance(x[k], str) for k in ("file", "why")) for x in cd)
    if not ok:
        raise Refusal(f"--resume: {IDENTITY_FILE} holds a cache_dropped that is not a list of "
                      f"{{resume, stage, file, why}}")
    return [dict(x) for x in cd]


def _resume_state(dir_: Path, identity: dict) -> dict:
    """Ruling K2-2 with --resume: the identity file names this run's four identity fields (the list of resumes is
    not compared); no receipt; no stage file, or stage files 1..m with an intact chain, with or without the extras
    file (an extras file with no stage file is refused: no attempt writes one). Returns {"m", "stage_sha",
    "resumes", "cache_dropped"}."""
    if not dir_.is_dir():
        raise Refusal("--resume: the score folder does not exist")
    if (dir_ / RECEIPT_NAME).exists():
        raise Refusal(f"--resume: the score folder already holds {RECEIPT_NAME}")
    idf_path = dir_ / IDENTITY_FILE
    if not idf_path.is_file():
        raise Refusal(f"--resume: the score folder holds no {IDENTITY_FILE}")
    try:
        idf = json.loads(idf_path.read_text(encoding="ascii"))
    except (ValueError, UnicodeDecodeError) as e:
        raise Refusal(f"--resume: {IDENTITY_FILE} is not readable JSON: {e}") from e
    if not isinstance(idf, dict) or {k: idf.get(k) for k in IDENTITY_KEYS} != {k: identity[k] for k in IDENTITY_KEYS} \
            or isinstance(idf.get("seed"), bool):
        raise Refusal(f"--resume: {IDENTITY_FILE} names another plan, earlier plan, seed or manifest")
    resumes = _identity_resumes(idf)
    dropped = _identity_cache_dropped(idf)
    have = [n for n in STAGES if (dir_ / T.STAGE_FILES[n]).is_file()]
    m = len(have)
    if have != list(range(1, m + 1)):
        raise Refusal(f"--resume needs no stage file or stage files 1..m; the score folder holds stages {have}")
    if m == 0 and (dir_ / EXTRAS_FILE).exists():
        raise Refusal(f"--resume: the score folder holds {EXTRAS_FILE} but no stage file")
    sha = {n: C.sha256_file(dir_ / T.STAGE_FILES[n]) for n in have}
    for n in have:
        try:
            obj = json.loads((dir_ / T.STAGE_FILES[n]).read_text(encoding="utf-8"))
        except (ValueError, UnicodeDecodeError) as e:
            raise Refusal(f"--resume: {T.STAGE_FILES[n]} is not readable JSON: {e}") from e
        if not isinstance(obj, dict) or obj.get("prior_stage_sha256") != {str(j): sha[j] for j in range(1, n)}:
            raise Refusal(f"--resume: {T.STAGE_FILES[n]} does not name the stage files before it")
    if resumes and m < resumes[-1]:
        raise Refusal(f"--resume: the folder holds stage files 1..{m}, an earlier resume came after stage "
                      f"{resumes[-1]}")
    return {"m": m, "stage_sha": sha, "resumes": resumes, "cache_dropped": dropped}


def _resume_point(dir_: Path, identity: dict) -> int:
    """The stage after which a --resume starts (m >= 0; see _resume_state)."""
    return _resume_state(dir_, identity)["m"]


def _folder_is_fresh(dir_: Path) -> bool:
    """Ruling K3-13 a: a score folder is FRESH when absent, empty, or holding only scoring_lock_kinds (left by a
    refused or killed start); the runner uses the same rule."""
    if not dir_.exists():
        return True
    return dir_.is_dir() and all(p.name == LOCK_FILE for p in dir_.iterdir())


_LOCKS = {}                                  # score folder -> file descriptor of its held lock file


def _take_lock(dir_: Path) -> None:
    """One scorer per score folder (ruling K2-2): an exclusive operating-system lock on DIR/scoring_lock_kinds,
    taken without waiting and held until _release_lock or the end of the process (the system frees it then,
    after a kill too). The file holds this process's id. Raises Refusal when another process holds the lock."""
    key = str(Path(dir_).resolve())
    if key in _LOCKS:
        return
    dir_.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(dir_ / LOCK_FILE), os.O_RDWR | os.O_CREAT, 0o644)
    try:
        if os.name == "nt":
            import msvcrt
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as e:
        os.close(fd)
        raise Refusal(f"another process holds {LOCK_FILE} of this score folder ({type(e).__name__})") from e
    os.ftruncate(fd, 0)
    os.lseek(fd, 0, os.SEEK_SET)
    os.write(fd, f"pid {os.getpid()}\n".encode("ascii"))
    _LOCKS[key] = fd


def _release_lock(dir_: Path) -> None:
    """Close the lock file of this folder (closing frees the lock); the file stays."""
    fd = _LOCKS.pop(str(Path(dir_).resolve()), None)
    if fd is not None:
        if os.name == "nt":
            import msvcrt
            try:
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
        os.close(fd)


def preflight(plan, run_plan, out, score_dir, procs: int, resume: bool) -> dict:
    """Contract section 3, a to h, in order, with rulings K2-1 (the seed is the earlier plan's seal seed; the
    second plan's own seed, info2["seed"], is used for nothing) and K2-2 (resume states). Any failure raises;
    nothing is written."""
    if T.GEQ_BOUND is not None:                                          # a
        raise Refusal(f"GEQ_BOUND is {T.GEQ_BOUND!r}; this plan drops G-EQ")
    info2 = C.seal_line(plan)                                            # b
    plan_bytes = Path(plan).read_bytes()
    if hashlib.sha256(plan_bytes).hexdigest() != info2["sha256"]:
        raise Refusal("the plan changed while it was read")
    text = plan_bytes.decode("utf-8")
    C.check_locked(text)
    run_text = Path(run_plan).read_bytes().decode("utf-8")
    if C.plan_locked_lines(text) != C.plan_locked_lines(run_text):
        raise Refusal("the plan's locked-files lines are not the earlier plan's (same files, same sha256)")
    rows = new_files_table(text)
    for name, h in rows.items():
        where = LOCKED_DIR if name == RUN_PREREG_NAME else HERE
        if not (where / name).is_file() or C.sha256_file(where / name) != h:
            raise Refusal(f"{name}: missing or its sha256 differs from the plan's new-files table")
    bad = check_fence(plan_bytes)
    if bad:
        raise Refusal(bad)
    info1 = C.assert_sealed(run_plan)                                    # c
    if info1["sha256"] != rows[RUN_PREREG_NAME] or Path(info1["path"]).name != RUN_PREREG_NAME:
        raise Refusal(f"--run-plan is not {RUN_PREREG_NAME} with the sha256 the plan names")
    seed = int(info1["seed"])                                            # d (ruling K2-1)
    if seed != int(info1["sha256"][:16], 16):
        raise Refusal("the earlier plan's seal seed is not the leading 16 hex digits of its sha256")
    C.check_seed_accepted(seed)
    out = Path(out).resolve()
    manifest_sha = _check_inputs(out)                                    # e
    dir_ = Path(score_dir).resolve()                                     # f
    if dir_ == out or out in dir_.parents:
        raise Refusal("the score folder is the run output folder or lies inside it")
    identity = {"prereg_sha256": info2["sha256"], "run_prereg_sha256": info1["sha256"], "seed": seed,
                "manifest_sha256": manifest_sha}
    if resume:
        rs = _resume_state(dir_, identity)
    else:
        if not _folder_is_fresh(dir_):
            raise Refusal("the score folder exists and is not empty (give a new one, or --resume)")
        rs = {"m": 0, "stage_sha": {}, "resumes": None, "cache_dropped": []}
    W = make_world(out, dir_, info1, seed, T.N_BOOT, procs)              # g
    T.check_gpre_bound(text_keys=W.text_keys)                            # h
    return {"info1": info1, "info2": info2, "plan_bytes": plan_bytes, "W": W, "m": rs["m"], "identity": identity,
            "resume": bool(resume), "stage_sha": rs["stage_sha"], "resumes": rs["resumes"],
            "cache_dropped": rs["cache_dropped"]}


def _claim_folder(pre: dict) -> None:
    """The end of the preflight: take the score folder's lock (one scorer per folder), then read the folder's
    state again under the lock; it must be what the preflight read. A failure raises (exit 3); the only thing
    this may have created is the folder and its lock file."""
    dir_ = pre["W"].score_dir
    _take_lock(dir_)
    if pre["resume"]:
        rs = _resume_state(dir_, pre["identity"])
        if rs["m"] != pre["m"] or rs["stage_sha"] != pre["stage_sha"] or rs["resumes"] != pre["resumes"] \
                or rs["cache_dropped"] != pre["cache_dropped"]:
            raise Refusal("the score folder changed between the preflight's read and the lock")
    elif not _folder_is_fresh(dir_):
        raise Refusal("the score folder changed between the preflight's read and the lock")


# ------------------------------------------------------------------------------------------ selftest

def _ok(cond: bool, msg: str) -> None:
    if not cond:
        raise TviError(f"selftest: {msg}")
    print(f"  ok  {msg}", flush=True)


def _assignments() -> list:
    return [{g: (b >> i) & 1 for i, g in enumerate(RAW_GATES)} for b in range(1 << len(RAW_GATES))]


def _made_up_plan(fence: dict) -> bytes:
    return ("# made-up plan (selftest of tvi_score_kinds; not a plan)\n\n## verdict\n\n```gates\n"
            + json.dumps(fence, indent=1) + "\n```\n").encode("ascii")


def _made_up_receipt(result: dict) -> dict:
    return {"prereg": "made-up.md", "smoke": False, "test_mode": True, "result": T._clean(result)}


def selftest() -> int:
    print("tvi_score_kinds selftest (no output folder, no model)", flush=True)
    t0 = time.time()
    _ok(T.GEQ_BOUND is None and len(RAW_GATES) == 15 and "G1R" not in RAW_GATES,
        "GEQ_BOUND is None; 15 raw gates, G1R not among them")
    fence = gates_fence()
    # verdict_kinds against the locked verdict on every assignment
    assign = _assignments()
    n_same, n_shared, shared_ok, tokens = 0, 0, True, set()
    reach_dom = 0
    for gp in assign:
        vk, vt = verdict_kinds(gp), T.verdict(dict(gp, G1R=0))
        ren = dict(vt)
        if ren["apparatus"] == "VALID":
            ren["join"] = JOIN_RENAME[ren["join"]]
            ren["combined"] = "__".join(x for x in (ren["join"], ren["own"], ren["causal"], ren["depth"]) if x)
        n_same += int(vk == ren and verdict_kinds(dict(gp, G1R=1)) == vk)
        tokens.add(vk["join"])
        if vt["own"] in OWN_NEEDS_GEQ:
            n_shared += 1
            shared_ok = shared_ok and gp["G_EQ"] == 1 and gp["G_EQ_dropped"] == 0
        if gp["G_EQ"] == 0 and gp["G_EQ_dropped"] == 1:
            reach_dom += 1
            shared_ok = shared_ok and vt["own"] not in OWN_NEEDS_GEQ
    _ok(n_same == len(assign) == 32768, f"verdict_kinds equals the locked verdict() with G1R at 0 and the two join "
        f"tokens renamed on all {len(assign)} assignments (and ignores a G1R key)")
    _ok(tokens == {"INVALID", "JOINS_WITHIN_KINDS", "NO_JOIN_WITHIN_KINDS"},
        f"join tokens that occur: {sorted(tokens)}")
    _ok(shared_ok and n_shared > 0, f"SHARED_AND_FAMILY_ONLY / SHARED_MAP_ONLY occur on {n_shared} assignments, all "
        f"with G_EQ 1 and G_EQ_dropped 0; on the {reach_dom} assignments with G_EQ 0 and G_EQ_dropped 1 (the only "
        f"ones gate_pass gives with GEQ_BOUND None) they never occur")
    gp_eq = gates_from_stages({})[0]
    _ok(gp_eq["G_EQ"] == 0 and gp_eq["G_EQ_dropped"] == 1, "gates_from_stages gives G_EQ 0 and G_EQ_dropped 1")
    # the fence: form, row order, one row per verdict string, row match equals verdict_kinds
    rows = fence["outcomes"]
    verdicts = [r["verdict"] for r in rows]
    _ok(len(rows) == 105 and len(set(verdicts)) == len(rows) and rows[-1] == {"when": {}, "verdict": "INVALID"}
        and verdicts[:8] == [_no_verdict(n) for n in range(1, 9)],
        "fence: 105 rows (8 stop rows ahead, 96 valid, INVALID last), each verdict string on exactly one row")
    named = {g for r in rows for g in r["when"]}
    _ok(named == set(fence["gates"]) == set(FENCE_GATES), f"fence: {len(FENCE_GATES)} gates, each named by a row")
    n_match, n_refused = 0, 0
    for gp in assign:
        try:
            der = derived_gates(gp)
        except TviError:
            n_refused += 1
            continue
        res = {"not_computed_stage": 0, "gate_pass": gp, "derived": der}
        n_match += int(fence_verdict(fence, fence_values(res)) == verdict_kinds(gp)["combined"])
    _ok(n_refused == n_shared and n_match == len(assign) - n_shared,
        f"the fence's row-order match equals verdict_kinds on all {n_match} assignments derived_gates accepts; it "
        f"refuses exactly the {n_refused} SHARED_* assignments")
    # totality and reachability over every assignment of the 21 fence gates (impossible ones included)
    ng = len(FENCE_GATES)
    idx = np.arange(1 << ng, dtype=np.int64)
    col = {g: ((idx >> i) & 1).astype(bool) for i, g in enumerate(FENCE_GATES)}
    free = np.ones(1 << ng, dtype=bool)
    unreached = []
    for i, r in enumerate(rows):
        mk = free.copy()
        for g, b in r["when"].items():
            mk &= col[g] if b else ~col[g]
        if not mk.any():
            unreached.append(i)
        free &= ~mk
    _ok(not free.any() and not unreached, f"fence total over {1 << ng} assignments of {ng} gates, every row reached")
    # stop receipts and computed receipts scored by the lab's own rescore against a made-up plan
    plan = _made_up_plan(fence)
    _ok(check_fence(plan) is None, "check_fence accepts a made-up plan holding this fence")
    wrong = json.loads(json.dumps(fence))
    wrong["outcomes"][9]["verdict"] = "SOMETHING_ELSE"
    _ok(check_fence(_made_up_plan(wrong)) is not None, "check_fence refuses a made-up plan whose fence differs")
    for n in range(1, 9):
        stop = {"stage": n, "class": "TviError", "message": "made-up", "where": "x.py:1", "tail": []}
        res = _result_block({}, n, stop, None)
        sc, bad = score_receipt(plan, _made_up_receipt(res))
        loud = dict(res, gate_pass={g: 1 for g in RAW_GATES}, derived={d: 1 for d in DERIVED})
        sc2, bad2 = score_receipt(plan, _made_up_receipt(loud))
        _ok(bad is None and bad2 is None and sc["verdict"] == sc2["verdict"] == _no_verdict(n) and sc["total"]
            and not sc["unreachable_rows"], f"rescore reads a stop record of stage {n} (gates 0, and gates all 1) "
            f"as {_no_verdict(n)}; cover total, no unreachable row")
    g = np.random.default_rng([C.SMOKE_SEED, 9, 9])
    picks = [a for a in assign if a["G_EQ"] == 0 and a["G_EQ_dropped"] == 1]
    sample = [picks[0], picks[-1]] + [picks[int(i)] for i in g.integers(0, len(picks), 30)]
    hits = 0
    for gp in sample:
        res = {"not_computed_stage": 0, "stopped": None, "gate_pass": gp, "derived": derived_gates(gp)}
        sc, bad = score_receipt(plan, _made_up_receipt(res))
        hits += int(bad is None and sc["verdict"] == verdict_kinds(gp)["combined"])
    _ok(hits == len(sample), f"rescore gives verdict_kinds on {len(sample)} computed made-up receipts")
    # bar texts and the exit-code table
    _ok(all(not re.search(r"\bR\b", BARS[gb]) and "N and R" not in BARS[gb] for gb in BARS),
        "no bar text names R")
    from concurrent.futures.process import BrokenProcessPool
    cls = [(MemoryError(), True), (OSError("x"), True), (FileNotFoundError("x"), True), (KeyboardInterrupt(), True),
           (SystemExit(1), True), (BrokenProcessPool("x"), True),
           (multiprocessing.ProcessError("x"), True), (TviError("x"), False), (T.Refused("x"), False),
           (ValueError("x"), False), (KeyError("x"), False), (np.linalg.LinAlgError("x"), False)]
    _ok(all(is_abort(e) == want for e, want in cls), "abort classes (exit 4): MemoryError, OSError, interrupt, "
        "BrokenExecutor (kept; no code path raises it); STOP (exit 6): TviError, Refused, ValueError, KeyError, "
        "LinAlgError")
    _ok((EXIT_COMPUTED, EXIT_REFUSED, EXIT_ABORTED, EXIT_STOP) == (0, 3, 4, 6), "exit codes 0, 3, 4, 6")
    # the plan's new-files table and the scrubbing of paths
    rows_txt = "\n".join(f"| `{nm}` | `{'a' * 64}` |" for nm in PLAN_TABLE)
    txt = f"# p\n\n{NEW_TABLE_HEADING}\n\n| file | sha256 |\n|---|---|\n{rows_txt}\n\n## next\n"
    _ok(sorted(new_files_table(txt)) == sorted(PLAN_TABLE) and not C.plan_locked_lines(txt),
        "new-files table read; its rows do not match the locked-files line form (tvi_common._LOCK_LINE)")
    refused = 0
    row0 = rows_txt.split("\n")[0]
    for t in (txt.replace(f"| `{EXTRAS_NAME}`", "| `other.py`"), txt.replace("\n\n## next", f"\n{row0}\n\n## next"),
              txt.replace(NEW_TABLE_HEADING, "### files")):
        try:
            new_files_table(t)
        except Refusal:
            refused += 1
    out_row = txt + row0.replace("a" * 64, "b" * 64) + "\n"
    _ok(refused == 3 and new_files_table(out_row)[SELF_NAME] == "a" * 64, "new-files table refused when a name is "
        "wrong, a row is repeated or the heading is missing; a row under a later heading is not read")
    try:
        drive = chr(81) + ":" + chr(92)                       # a made-up drive path, built at run time only
        raise TviError(f"bad file {LOCKED_DIR / 'x.json'} and {drive}made_up{chr(92)}y.npz")
    except TviError as e:
        rec = _stop_record(3, e)
    _ok("Users" not in json.dumps(rec) and ":\\" not in rec["message"] and rec["where"].startswith(SELF_NAME),
        f"stop record holds no local path: {rec['message']!r} at {rec['where']}")
    # rulings K2-1, K2-2, K2-3: the seed source, the list of resumes, the class main() maps to exit 4 itself
    good, bad_lists = ([], [0], [3, 3, 7], [0, 2, 5]), ([2, 1], [8], [True], [-1], "x", [1.0])
    n_ok = sum(1 for r in good if _identity_resumes({"resumes": r}) == list(r))
    n_ref = 0
    for r in bad_lists:
        try:
            _identity_resumes({"resumes": r})
        except Refusal:
            n_ref += 1
    _ok(n_ok == len(good) and n_ref == len(bad_lists) and _identity_resumes({}) == [],
        "identity resumes: never-decreasing ints 0..7 accepted (repeats too), others refused, absent reads []")
    _ok(SEED_SOURCE == "earlier plan" and not is_abort(StageFileChanged("x")) and isinstance(StageFileChanged("x"),
                                                                                           TviError),
        "seed_source 'earlier plan'; a changed stage file is not an abort class (main() maps it to exit 4)")
    _selftest_k3(fence, plan)
    _selftest_k4(fence, plan)
    _selftest_k5()
    print(f"tvi_score_kinds selftest PASS ({time.time() - t0:.1f} s)", flush=True)
    return 0


def _selftest_k3(fence: dict, plan: bytes) -> None:
    """The checks of the K3 fixes: power_basis, the search cache, the extras file, the receipt attempts, the never
    null verdict, the scrub of extras texts, the identity's cache_dropped."""
    import tempfile
    pb = {g: fence["gates"][g].get("power_basis") for g in fence["gates"]}
    _ok(all(isinstance(v, str) and v for v in pb.values()) and not any("unchanged (its G-PRE" in v for v in pb.values())
        and all(pb[g].startswith("apparatus check, no error rate claimed") for g in ("G0T", "G0H", "GC0"))
        and all("point bar" in pb[g] for g in ("G1", "GC1", "GC2", "GC3")) and "J and N" in pb["G0T"]
        and "easier to pass" in pb["G_L1"] and "no false-pass rate measured" in pb["G_L1"]
        and all("easier to pass" in pb[d] for d in DERIVED),
        "power_basis (ruling K3-7): G0T, G0H, GC0 claim no rate; G1, GC1 to GC3 cite their G-PRE point bars; G_L1 "
        "none, easier on N alone; derived gates say how they derive")
    with tempfile.TemporaryDirectory(prefix="kinds_selftest_") as td:
        root = Path(td)
        cd = root / CACHE_DIR
        cd.mkdir()
        np.savez(cd / "a_good.npz", tag=np.array("t"), out=np.arange(2000.0).reshape(40, 50))
        full = (cd / "a_good.npz").read_bytes()
        cut = int(np.random.default_rng([C.SMOKE_SEED, 9, 1]).integers(1, len(full)))
        (cd / "cut.npz").write_bytes(full[:cut])
        (cd / "empty.npz").write_bytes(b"")
        np.savez(cd / "notag.npz", out=np.arange(3.0))
        crc = bytearray(full)
        crc[len(full) // 2] ^= 0xFF
        (cd / "crc.npz").write_bytes(bytes(crc))
        (cd / "other.txt").write_bytes(b"x")
        said = []
        got = check_search_cache(root, 2, 3, said.append)
        left = sorted(p.name for p in cd.iterdir())
        again = check_search_cache(root, 2, 4, said.append)
        none = check_search_cache(root / "absent", 0, 1, said.append)
        why = {x["file"]: x["why"] for x in got}
        _ok(left == ["a_good.npz", "other.txt"] and sorted(why) == ["crc.npz", "cut.npz", "empty.npz", "notag.npz"]
            and why["empty.npz"] == "EOFError" and why["notag.npz"] == "KeyError" and why["crc.npz"] == "BadZipFile"
            and all(x["resume"] == 2 and x["stage"] == 3 for x in got) and again == [] and none == []
            and len(said) == 4, f"search cache (ruling K3-1): a file cut at byte {cut} of {len(full)} "
            f"({why['cut.npz']}), a 0-byte file, a file without tag and a file with a bad CRC are removed and "
            f"printed; a whole file and other names stay; a second check removes nothing")
        want = {str(n): "a" * 64 for n in STAGES}
        ef = root / EXTRAS_FILE
        ef.write_text(json.dumps({"stage_sha256": want, "exploratory": {}}), encoding="ascii")
        r1 = _reusable_extras(ef, want)
        ef.write_text(json.dumps({"stage_sha256": want, "exploratory": {}, "control": {}}), encoding="ascii")
        r2 = _reusable_extras(ef, want)
        _ok(r1 is None and isinstance(r2, dict), "an extras file without a control record is computed again "
            "(verdict-path F2); one with both records is reused")
    res = _result_block({}, 8, {"stage": 8}, {"exploratory": {"computable": True}})
    _ok(res["control"]["computable"] is False and res["exploratory"] == {"computable": True},
        "a result block with an extras record lacking control does not raise")
    seen = []

    def build(s, fail=1):
        seen.append(s.get("stopped"))
        if len(seen) <= fail:
            raise TviError("made-up build fault")
        return "receipt", EXIT_STOP
    stop3 = {"stopped": {"stage": 3, "class": "TviError"}, "aborted": None}
    _receipt_two_attempts(None, stop3, build)
    keep3 = seen[1]["stage"] == 3
    seen.clear()
    _receipt_two_attempts(None, {"stopped": None, "aborted": None}, build)
    make8 = seen[1]["stage"] == 8
    seen.clear()
    n_two = 0
    try:
        _receipt_two_attempts(None, stop3, lambda s: build(s, fail=2))
    except TviError:
        n_two += 1
    try:
        _receipt_two_attempts(None, stop3, lambda s: (_ for _ in ()).throw(MemoryError("made-up")))
    except MemoryError:
        n_two += 1
    _ok(keep3 and make8 and n_two == 2, "receipt attempts (verdict-path F4): a stop at stage 3 keeps stage 3 on the "
        "second attempt, no stop gets stage 8; a second failure and an abort class propagate (exit 4)")
    stop_res = _result_block({}, 5, {"stage": 5, "class": "TviError", "message": "m", "where": None, "tail": []}, None)
    good = _score_stop(plan, _made_up_receipt(stop_res))
    refused = 0
    empty_fence = {"receipt_pointer": "", "gates": {}, "outcomes": []}
    for bad_plan in (b"# no fence here" + bytes([10]), _made_up_plan(empty_fence)):
        try:
            _score_stop(bad_plan, _made_up_receipt(stop_res))
        except TviError:
            refused += 1
    _ok(good["verdict"] == _no_verdict(5) and refused == 2, "a STOP receipt is scored to "
        "NO_VERDICT__STAGE_5_NOT_COMPUTED; one the rescore cannot score raises (never a null verdict, ruling K3-8)")
    drive = chr(81) + ":" + chr(92)
    raw = {"computable": False, "reason": f"bad {drive}made_up{chr(92)}x.npz", "decoy_errors": [
        {"decoy": 2, "error": f"TviError: {LOCKED_DIR / 'y.json'}"}], "note": "kept as it is"}
    clean = _scrub_texts(raw)
    _ok(":" + chr(92) not in json.dumps(clean) and "Users" not in json.dumps(clean) and clean["note"] == raw["note"]
        and clean["decoy_errors"][0]["decoy"] == 2, "exception texts of the extras pass the scrub (ruling K3-14): "
        f"{clean['reason']!r}, {clean['decoy_errors'][0]['error']!r}")
    entry = {"resume": 1, "stage": 3, "file": "join_N_records.npz", "why": "BadZipFile"}
    n_bad = 0
    for cd_bad in ("x", [dict(entry, why=3)], [dict(entry, extra=1)], [dict(entry, resume=True)]):
        try:
            _identity_cache_dropped({"cache_dropped": cd_bad})
        except Refusal:
            n_bad += 1
    _ok(_identity_cache_dropped({}) == [] and _identity_cache_dropped({"cache_dropped": [entry]}) == [entry]
        and n_bad == 4, "identity cache_dropped: absent reads [], entries {resume, stage, file, why} accepted, "
        "others refused")
    with tempfile.TemporaryDirectory(prefix="kinds_selftest_") as td:
        d = Path(td)
        fresh = [_folder_is_fresh(d / "absent"), _folder_is_fresh(d)]
        (d / LOCK_FILE).write_bytes(b"pid 1\n")
        fresh.append(_folder_is_fresh(d))
        (d / IDENTITY_FILE).write_bytes(b"{}")
        fresh.append(_folder_is_fresh(d))
    _ok(fresh == [True, True, True, False], "fresh score folder (ruling K3-13 a): absent, empty or only the lock "
        "file; anything else is not fresh")


def _selftest_k4(fence: dict, plan: bytes) -> None:
    """The checks of the K4 fixes: the G0T basis names the R bar (K4-3), the fallback's G_EQ_dropped (K4-9),
    seed_source (K3-19 d), the cache check's removals (K4-10), the abort hint, no cache check after stage 7."""
    import ast
    import inspect
    import tempfile
    pb = {g: fence["gates"][g]["power_basis"] for g in fence["gates"]}
    _ok(f"{T.G0T_MIN_RECORDS} on R too" in pb["G0T"] and f"bar {T.REL_MIN['R']} there" in pb["G0T"]
        and f"bar {T.REL_MIN['J']} on J and N" in pb["G0T"] and "J, N and R" in pb["G0H"]
        and not any(w in v for v in pb.values() for w in ("G0H leaves R", "G0H reads J and N", "without R")),
        "power_basis (ruling K4-3): G0T names the R bar 0.5 of the earlier plan; G0H reads J, N and R")
    res = _result_block({1: {"no gate": 1}}, 2, {"stage": 2, "class": "TviError", "message": "m", "where": None,
                                                  "tail": []}, None)
    gs = res["gate_status"]
    sc = _score_stop(plan, _made_up_receipt(res))
    _ok(res["gate_pass"]["G_EQ_dropped"] == 1 and gs["G_EQ_dropped"]["pass"] == 1
        and gs["G_EQ_dropped"]["computable"] is True
        and all(gs[g]["pass"] == res["gate_pass"][g] for g in RAW_GATES)
        and all(gs[g]["computable"] is False for g in RAW_GATES if g != "G_EQ_dropped")
        and sc["verdict"] == _no_verdict(2), "the fallback for a stop whose gates cannot be read (ruling K4-9): "
        "G_EQ_dropped computable with pass 1 beside gate_pass 1; every status pass equals its gate_pass; scored "
        "NO_VERDICT__STAGE_2_NOT_COMPUTED")
    sha = hashlib.sha256(b"made-up earlier plan").hexdigest()
    own = int(sha[:16], 16)

    class _W:
        def __init__(self, seed):
            self.seed = seed
    ss = [seed_source(_W(own), {"seed": own, "sha256": sha}), seed_source(_W(own + 1), {"seed": own, "sha256": sha}),
          seed_source(_W(own + 1), {"seed": own + 1, "sha256": sha}), seed_source(_W(own), {"sha256": sha}),
          seed_source(_W(own), {"seed": own})]
    _ok(ss == [SEED_SOURCE] + [SEED_SOURCE_OTHER] * 4 and SEED_SOURCE_OTHER == "rehearsal",
        "seed_source (ruling K3-19 d): 'earlier plan' only for the earlier plan's seal seed as the preflight checks "
        "it; another world seed, run_info with another seed (a rehearsal), or a missing field: 'rehearsal'")
    with tempfile.TemporaryDirectory(prefix="kinds_selftest_") as td:
        root = Path(td)
        cd = root / CACHE_DIR
        cd.mkdir()
        np.savez(cd / "good.npz", tag=np.array("t"), out=np.arange(6.0))
        real_load = np.load

        def flaky(path, *a, **k):
            if Path(path).name == "good.npz":
                raise PermissionError(13, "made-up sharing violation")
            return real_load(path, *a, **k)
        said = []
        np.load = flaky
        try:
            got_r = check_search_cache(root, 0, 3, said.append)
        finally:
            np.load = real_load
        perm_ok = [x["why"] for x in got_r] == ["PermissionError"] and not (cd / "good.npz").exists() \
            and "stage 3 searches its batch again" in said[-1]
        (cd / "a_bad.npz").write_bytes(b"")
        (cd / "b_bad.npz").write_bytes(b"")
        st, written = {"cache_dropped": [{"resume": 0, "stage": 1, "file": "old.npz", "why": "EOFError"}]}, []
        check_search_cache(root, 2, 4, said.append, on_drop=lambda e: _note_drop(st, e, written.append))
        each_ok = [len(w) for w in written] == [2, 3] and [x["file"] for x in written[-1]] == \
            ["old.npz", "a_bad.npz", "b_bad.npz"] and "no later stage reads it" in said[-1]
        (cd / "c_bad.npz").write_bytes(b"")
        (cd / "d_bad.npz").write_bytes(b"")
        real_unlink = Path.unlink

        def unl(self, *a, **k):
            if self.name == "d_bad.npz":
                raise PermissionError(13, "made-up lock on removal")
            return real_unlink(self, *a, **k)
        st2, written2, raised = {"cache_dropped": []}, [], None
        Path.unlink = unl
        try:
            check_search_cache(root, 1, 3, said.append, on_drop=lambda e: _note_drop(st2, e, written2.append))
        except OSError as e:
            raised = e
        finally:
            Path.unlink = real_unlink
        unl_ok = raised is not None and is_abort(raised) and [[x["file"] for x in w] for w in written2] == \
            [["c_bad.npz"], ["c_bad.npz", "d_bad.npz"]] and (cd / "d_bad.npz").exists()
        real_unlink(cd / "d_bad.npz")
    _ok(perm_ok and each_ok and unl_ok, "search cache (rulings K4-10, K5-1): a file that cannot be read for an "
        "OSError is removed too; each entry is handed on (identity file) before its removal, so a failed removal "
        "(an abort class) leaves its own entry and the earlier ones on record; the log line names what searches "
        "the batch again")
    src = inspect.getsource(_run_claimed)
    msgs = [ln for ln in src.splitlines() if 'print(f"ABORTED' in ln]
    rs = ast.parse(inspect.getsource(run_stages))
    in_loop = sum(1 for node in ast.walk(rs) if isinstance(node, ast.For)
                  for sub in ast.walk(node) if isinstance(sub, ast.Name) and sub.id == "check_search_cache")
    all_calls = sum(1 for sub in ast.walk(rs) if isinstance(sub, ast.Name) and sub.id == "check_search_cache")
    _ok(len(msgs) == 6 and src.count("ABORT_HINT") == 6 and in_loop == all_calls == 1,
        "every exit-4 message of _run_claimed carries ABORT_HINT (ruling K4-10); the cache check sits only in the "
        "stage loop, so a resume after stage 7 checks no cache")


def _selftest_k5() -> None:
    """The checks of the K5 fixes: the cache check runs once, right before stage 3 (K5-1 a); the entry is on
    record before the removal, a vanished file counts as removed (K5-1 b); an abort inside the check carries the
    prefix and stays at stage 3 (K5-1 c); no ruling id and no barred word in any text that can reach a print, a
    log, an exception, a receipt or the identity file (K5-2, K5-11)."""
    import ast
    import inspect
    import tempfile
    _ok(CACHE_STAGES == (3,) and CACHE_ABORT_PREFIX == "search-cache check before stage 3: ",
        "the cache check is tied to stage 3 alone (ruling K5-1 a); its abort prefix as ruled (K5-1 c)")
    with tempfile.TemporaryDirectory(prefix="kinds_selftest_k5_") as td:
        root = Path(td)

        class _FW:
            score_dir, out = root, root / "out"

            def stage_path(self, n):
                return root / f"stage{n}.json"

            def write_stage(self, n, res):
                self.stage_path(n).write_text(json.dumps(res), encoding="utf-8")

            def need(self, n):
                return json.loads(self.stage_path(n).read_text(encoding="utf-8"))
        fw = _FW()

        def clear():
            for n in STAGES:
                fw.stage_path(n).unlink(missing_ok=True)
        calls = []
        real_check, real_chain = check_search_cache, _read_chain

        def spy(score_dir, resume_k, stage, log=print, on_drop=None):
            calls[-1].append(stage)
            return []

        def end4(W):
            raise OSError("made-up end of stage 4")

        def end7(W):
            raise OSError("made-up end of stage 7")
        fake = {n: (lambda W: {"made_up": 1}) for n in (1, 2, 3, 5, 6)}
        fake[4], fake[7] = end4, end7
        seen = {}
        globals()["check_search_cache"], globals()["_read_chain"] = spy, (lambda W, m, e=None: {})
        try:
            for start in (1, 2, 3, 4, 5, 6, 7):
                clear()
                calls.append([])
                stt = run_stages(fw, start_at=start, stages=fake, log=lambda t: None)
                seen[start] = (list(calls[-1]), stt["aborted"])
        finally:
            globals()["check_search_cache"], globals()["_read_chain"] = real_check, real_chain
        once_ok = all(seen[s][0] == ([3] if s <= 3 else []) for s in seen) and all(
            seen[s][1] is not None and seen[s][1]["stage"] == (4 if s <= 4 else 7)
            and not seen[s][1]["message"].startswith(CACHE_ABORT_PREFIX) for s in seen)
        _ok(once_ok, f"the cache check runs right before stage 3 (fresh or resumed after stage 0, 1, 2) and at no "
            f"other time; an abort outside the check has no prefix (ruling K5-1 a, c): {seen}")
        cd = root / CACHE_DIR
        cd.mkdir()
        (cd / "e_bad.npz").write_bytes(b"cut")
        present, said = [], []
        got = check_search_cache(root, 1, 3, said.append,
                                 on_drop=lambda e: present.append((e["file"], (cd / e["file"]).exists())))
        before_ok = present == [("e_bad.npz", True)] and not (cd / "e_bad.npz").exists() and len(got) == 1
        (cd / "f_bad.npz").write_bytes(b"cut")
        got_v = check_search_cache(root, 2, 3, said.append, on_drop=lambda e: (cd / e["file"]).unlink())
        vanish_ok = [x["file"] for x in got_v] == ["f_bad.npz"] and "removed before stage 3" in said[-1]
        _ok(before_ok and vanish_ok, "the entry is handed on while the file is still there, then the file is removed; "
            "a file that vanished between the listing and the removal counts as removed (ruling K5-1 b)")
        clear()
        (cd / "g_bad.npz").write_bytes(b"cut")
        st_w, rec = {}, []

        def bad_write(whole):
            raise PermissionError(13, "made-up identity write fault")
        real_unlink = Path.unlink

        def unl(self, *a, **k):
            if self.name == "g_bad.npz":
                raise PermissionError(13, "made-up removal fault")
            return real_unlink(self, *a, **k)
        st_w = run_stages(fw, start_at=1, stages=fake, log=rec.append, on_cache_drop=bad_write)
        clear()
        idf = []
        Path.unlink = unl
        try:
            st_u = run_stages(fw, start_at=1, stages=fake, log=rec.append, on_cache_drop=lambda w: idf.append(w))
        finally:
            Path.unlink = real_unlink
        clear()
        ab_w, ab_u = st_w["aborted"], st_u["aborted"]
        pre_ok = all(a is not None and a["stage"] == 3 and a["class"] == "PermissionError"
                     and a["message"].startswith(CACHE_ABORT_PREFIX) for a in (ab_w, ab_u)) \
            and [[x["file"] for x in w] for w in idf] == [["g_bad.npz"]] and (cd / "g_bad.npz").exists() \
            and [(x["resume"], x["stage"], x["file"]) for x in st_u["cache_dropped"]] == [(0, 3, "g_bad.npz")] \
            and any(t.startswith("[kinds] stage 3 raised PermissionError: " + CACHE_ABORT_PREFIX) for t in rec)
        real_unlink(cd / "g_bad.npz")
        _ok(pre_ok, f"a failed identity write or a failed removal inside the check is an abort of stage 3 whose "
            f"message starts with the prefix; after a failed removal the entry stands in the identity file "
            f"(ruling K5-1 b, c): {ab_w}, {ab_u}, {idf}")
    pat = re.compile(r"\bK\d+-\d+")
    words = [w[::-1] for w in ("tsrif", "levon", "hguorhtkaerb", "yranoitulover", "detnedecerpnu", "neila")]
    barred = re.compile(r"\b(" + "|".join(words) + r")\b", re.I)    # spelled backwards so this file holds none
    src = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    parents = {ch: node for node in ast.walk(tree) for ch in ast.iter_child_nodes(node)}
    docs = {node.body[0].value for node in ast.walk(tree)
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)) and node.body
            and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant)}
    leaks = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node not in docs \
                and pat.search(node.value):
            p, label = node, False
            while p in parents and not label:
                p = parents[p]
                label = isinstance(p, ast.Call) and getattr(p.func, "id", None) == "_ok"
                if isinstance(p, ast.FunctionDef) and p.name.startswith("_selftest"):
                    label = True             # a self-test's own made-up texts and labels
            if not label:
                leaks.append(node.lineno)
    ex = HERE / EXTRAS_NAME
    ex_src = ex.read_text(encoding="utf-8") if ex.is_file() else ""
    _ok(not leaks and not pat.search(ABORT_HINT) and "plan's section 7" in ABORT_HINT
        and not barred.search(src) and not barred.search(ex_src) and "not in the repository" in __doc__
        and inspect.getsource(_run_claimed).count("read the folder, then resume") == 1,
        f"no ruling id in a text that can be printed or written at run time (lines {leaks}); ABORT_HINT points to "
        f"the plan's section 7; no barred word in this file or the extras (ruling K5-2, K5-11)")


# ------------------------------------------------------------------------------------------ main

class _Parser(argparse.ArgumentParser):
    def error(self, message):            # an argument error is a refusal before stage 1 (exit 3), not argparse's 2
        self.print_usage(sys.stderr)
        print(f"REFUSED before stage 1: {message}", file=sys.stderr)
        sys.exit(EXIT_REFUSED)


def _check_fence_cli(path) -> int:
    data = Path(path).read_bytes()
    bad = check_fence(data)
    fence = gates_fence()
    res = {"not_computed_stage": 0, "stopped": None, "gate_pass": {g: 0 for g in RAW_GATES},
           "derived": {d: 0 for d in DERIVED}}
    sc, problem = score_receipt(data, _made_up_receipt(res)) if bad is None else (None, None)
    print(f"fence: {len(fence['gates'])} gates, {len(fence['outcomes'])} rows, "
          f"{len({r['verdict'] for r in fence['outcomes']})} verdict strings")
    if bad is None and problem is None:
        print(f"the plan's fence equals this scorer's fence; rescore cover: total {sc['total']}, holes "
              f"{sc['holes']}, unreachable rows {sc['unreachable_rows']}; decision gates {sc['gates_sha256']}")
        return 0
    print(f"FENCE DIFFERS: {bad or problem}", file=sys.stderr)
    return 1


def _stop_after_preflight(W, pre: dict, n: int, e: BaseException, resumes: list) -> dict:
    """A state for a STOP receipt when an exception that is not an abort class is raised after the preflight and
    outside the stage loop (ruling K2-3: it ends in a STOP receipt). The stage files present are read if they
    can be; their gates keep their numbers."""
    st = {}
    try:
        st = _read_chain(W, pre["m"]) if pre["m"] else {}
    except Exception:                           # noqa: BLE001  (the STOP receipt is written without them)
        st = {}
    return {"st": st, "stopped": _stop_record(n, e, W), "aborted": None, "extras": None,
            "resumed_after_stage": list(resumes), "cache_dropped": list(pre.get("cache_dropped") or []),
            "t0": time.time()}


def _receipt_two_attempts(W, state: dict, build) -> tuple:
    """Rulings K3-8 and verdict-path F4. build(state) -> (receipt, exit code). A non-abort exception of attempt one
    attempt is tried once more as a STOP receipt: the state's stop record is kept when there is one (a stop at
    stage n keeps n), else a stage-8 stop record is made. An abort class propagates; a second failure raises
    (the caller exits 4: no receipt)."""
    try:
        return build(state)
    except BaseException as e:                  # noqa: BLE001
        if is_abort(e):
            raise
        state = dict(state, stopped=state.get("stopped") or _stop_record(8, e, W))
    return build(state)


def main() -> int:
    """Exit codes (ruling K2-13): 0 a receipt with a verdict; 6 a STOP receipt (its verdict is never null, ruling
    K3-8); 3 refused before stage 1 (nothing written but, at most, the score folder and its lock file: the lock
    step creates them before it reads the folder again); 4 aborted, no receipt, resumable with --resume (an abort
    class, a stage file that changed between the preflight's read and the run's read, or a receipt that could not
    be built or written); 1 a selftest or fence-check failure. An interrupt during the preflight is raised again,
    so it gives no exit 3. A scorer killed from outside, or a hang ended by killing its process tree, has no exit
    code of its own (rulings K3-2, K3-3): its parent sees 1 or the killer's code; it is resumed like exit 4."""
    ap = _Parser(description="tvi_score_kinds: the second plan's scorer (J and N; N gated; no R)")
    ap.add_argument("--plan", help="the second plan, which scores")
    ap.add_argument("--run-plan", help="the earlier plan, under which the outputs were made")
    ap.add_argument("--out", help="the run output folder (read only)")
    ap.add_argument("--score-dir", help="a new folder outside OUT for the stage files and the receipt")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--print-fence", action="store_true")
    ap.add_argument("--check-fence", default=None, metavar="FINAL2")
    a = ap.parse_args()
    if a.selftest:
        try:
            return selftest()
        except Exception as e:                  # noqa: BLE001
            traceback.print_exc()
            print(f"SELFTEST FAIL: {type(e).__name__}: {e}", file=sys.stderr)
            return 1
    if a.print_fence:
        print(json.dumps(gates_fence(), indent=1, ensure_ascii=True))
        return 0
    if a.check_fence:
        return _check_fence_cli(a.check_fence)
    if not (a.plan and a.run_plan and a.out and a.score_dir) or a.procs < 1:
        ap.error("give --plan, --run-plan, --out and --score-dir (and --procs >= 1)")
    t0 = time.time()
    pre = None
    try:
        pre = preflight(a.plan, a.run_plan, a.out, a.score_dir, a.procs, a.resume)
        _claim_folder(pre)
    except BaseException as e:                  # noqa: BLE001  (contract 3: nothing written, exit 3)
        if pre is not None:
            _release_lock(pre["W"].score_dir)
        if isinstance(e, KeyboardInterrupt):
            raise
        print(f"REFUSED before stage 1: {type(e).__name__}: {e}", file=sys.stderr)
        return EXIT_REFUSED
    try:
        return _run_claimed(pre, t0)
    finally:
        _release_lock(pre["W"].score_dir)


def _run_claimed(pre: dict, t0: float) -> int:
    """main() after the preflight and the lock: the identity file, the stages, the receipt (exit 0, 6 or 4).
    The identity file is written (a resume: rewritten with this attempt appended to "resumes") before any stage
    runs, so every attempt is recorded, one that aborts included (ruling K3-15); it is rewritten again whenever
    the search-cache check removes a file (its "cache_dropped", ruling K3-1)."""
    W, m = pre["W"], pre["m"]
    resumes = (pre["resumes"] + [m]) if pre["resume"] else []
    dropped = list(pre.get("cache_dropped") or [])

    def on_cache_drop(whole: list) -> None:
        C.write_json_atomic(W.score_dir / IDENTITY_FILE, dict(pre["identity"], resumes=resumes, cache_dropped=whole),
                            overwrite=True)
    print(f"[kinds] plan {pre['info2']['path']} sha256 {pre['info2']['sha256']}; earlier plan "
          f"{pre['info1']['sha256']}; seed {W.seed} (source: {SEED_SOURCE}); "
          f"{'resume after stage ' + str(m) + ', resumes ' + str(resumes) if pre['resume'] else 'fresh score folder'}",
          flush=True)
    state = None
    try:
        # the identity file: written at a fresh start, rewritten (atomic) with this resume appended at a resume
        C.write_json_atomic(W.score_dir / IDENTITY_FILE, dict(pre["identity"], resumes=resumes, cache_dropped=dropped),
                            overwrite=bool(pre["resume"]))
        state = run_stages(W, start_at=m + 1, resumes=resumes, expect_sha=pre["stage_sha"], cache_dropped=dropped,
                           on_cache_drop=on_cache_drop)
    except StageFileChanged as e:
        print(f"ABORTED before stage {m + 1}: {_scrub(str(e), W)} (read the folder, then resume; {ABORT_HINT})",
              file=sys.stderr)
        return EXIT_ABORTED
    except BaseException as e:                  # noqa: BLE001
        if is_abort(e):
            print(f"ABORTED before stage {m + 1}: {type(e).__name__}: {_scrub(str(e), W)} ({ABORT_HINT})",
                  file=sys.stderr)
            return EXIT_ABORTED
        state = _stop_after_preflight(W, pre, m + 1, e, resumes)
    ab = state["aborted"]
    if ab is not None:
        print(f"ABORTED stage {ab['stage']}: {ab['class']}: {ab['message']} ({ABORT_HINT})", file=sys.stderr)
        return EXIT_ABORTED
    try:
        receipt, rc = _receipt_two_attempts(W, state, lambda s: build_receipt(
            W, s, pre["info2"]["path"], pre["plan_bytes"], pre["info2"], pre["info1"]))
    except BaseException as e:                  # noqa: BLE001
        if is_abort(e):
            print(f"ABORTED stage 8: {type(e).__name__}: {_scrub(str(e), W)} ({ABORT_HINT})", file=sys.stderr)
            return EXIT_ABORTED
        print(f"ABORTED: no receipt could be built: {type(e).__name__}: {_scrub(str(e), W)} ({ABORT_HINT})",
              file=sys.stderr)
        return EXIT_ABORTED
    try:
        sha = write_receipt(W, receipt)
    except BaseException as e:                  # noqa: BLE001  (a receipt that could not be written: exit 4)
        print(f"ABORTED: the receipt could not be written: {type(e).__name__}: {_scrub(str(e), W)} ({ABORT_HINT})",
              file=sys.stderr)
        return EXIT_ABORTED
    print(f"[kinds] receipt {RECEIPT_NAME} sha256 {sha}; verdict {receipt['verdict']}; exit {rc}; "
          f"{time.time() - t0:.0f} s", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
