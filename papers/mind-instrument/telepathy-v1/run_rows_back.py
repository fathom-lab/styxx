"""TELEPATHY v1, rows back: which of June's rows, put back alone, are enough to undo at least half of the
difference between June's arrays and the clean ones.

    python papers/mind-instrument/telepathy-v1/run_rows_back.py               the run
    python papers/mind-instrument/telepathy-v1/run_rows_back.py --prefreeze   the two known sets only
    python papers/mind-instrument/telepathy-v1/run_rows_back.py --smoke       made-up arrays, a code check

numpy and this checkout's styxx package (for the plan's table). No model, tokenizer, scipy or torch is loaded.

A row of June's arrays (../telepathy_reps.npz) is the mean of 8 templates' states for one word. The same
row of the clean arrays (reps_clean.npz) is the mean of 7 of them: the bare-word template is left out. Every
set of arrays scored here is a choice, row by row, between June's row and the clean row. No row is computed;
rows are copied.

  clean                        the clean row everywhere        (the arrays the clean receipt scored)
  june                         June's row everywhere           (the arrays the sealed study scored)
  position0_rows_back          June's row where the bare-word input was one token alone, so that the
                               state the clean row leaves out was read at position 0; clean elsewhere
  other_rows_back              the clean row in those rows; June's row everywhere else
  position0_anchor_rows_back   June's row in the position-0 rows among the 96 anchors; clean elsewhere
  position0_probe_rows_back    June's row in the position-0 rows among the 96 probes; clean elsewhere
  start_token_model_rows_back  June's row in every row of the three models whose tokenizer puts a start
                               token before the text; clean elsewhere
  later_position_rows_back     June's row in the rows of the seven other models that are not position-0
                               rows; clean elsewhere

The third and fourth sets are complementary: every row is June's in exactly one of them.
The fifth and sixth split the third; the seventh and eighth split the fourth.

Which rows are position-0 rows comes from one_token_masks.json, the tokenizers' own answer.

Each set is scored as run.py scores arrays: v0's label-free dictionary for every ordered pair
(run.v0_dictionaries), then telepathy_lib.read_scores, pair values rounded to four decimals and averaged
over the 80 cross-family ordered pairs. The first two sets have to give the two committed receipts back,
pair for pair; that is this run's control, and it is read before any other set is built. Where it fails,
the run stops there: no mixture is built or scored and nothing is written.

The shares the plan's table reads are counted in whole hits: the decodings that were right, out of 80
pairs times 96 probe words. Two draws with replacement say whether a share is on one side of one half:
the 96 probe words, and the 40 pairs of models (the two directions of a pair together). Both are counted
in whole hits, and the table reads the smaller of the two.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(REPO))

import run as v1                    # noqa: E402  (the sealed study's runner: lists, v0's dictionaries, rounding)
import telepathy_lib as lib         # noqa: E402

PREREG = "papers/mind-instrument/telepathy-v1/PREREG_telepathy_v1_rows_back_2026_12_22.md"
JUNE = HERE.parent / "telepathy_reps.npz"
CLEAN = HERE / "reps_clean.npz"
MASKS = HERE / "one_token_masks.json"
META = HERE / "extract_meta.json"
RECEIPT_JUNE = HERE / "receipt.json"
RECEIPT_CLEAN = HERE / "receipt_clean_reps.json"
LOCKED = ("run_rows_back.py", "telepathy_lib.py", "run.py", "one_token_masks.json",
          "build_one_token_masks.py", "reps_clean.npz", "../telepathy_reps.npz", "extract_meta.json",
          "receipt.json", "receipt_clean_reps.json")

SEED = 20261221             # the draw of the 96 probe words
SEED_PAIRS = 20261222       # the draw of the 40 pairs of models
N_BOOT = 10000
UNTOUCHED_PAIRS = 78        # ordered pairs, over the six mixed sets, whose two models both carry unmixed arrays
KNOWN = ("clean", "june")
GATED = ("position0_rows_back", "other_rows_back")
SECONDARY = ("position0_anchor_rows_back", "position0_probe_rows_back",
             "start_token_model_rows_back", "later_position_rows_back")
ARMS = KNOWN + GATED + SECONDARY
PAIR_FIELDS = ("top1", "top5", "kind", "within_kind", "dict_acc")
CLASSES = ("both_start_token", "one_start_token", "neither_start_token")
N_ROWS = lib.NB + lib.NP_


def june_rows(arm: str, p0, start_token: bool) -> list:
    """The rows that are June's in one set, for one model: its position-0 rows, and whether its tokenizer
    puts a start token before the text (it then has no position-0 row)."""
    p0 = sorted(p0)
    if start_token and p0:
        raise ValueError("a model with a start token has no position-0 row")
    if arm == "clean":
        return []
    if arm == "june":
        return list(range(N_ROWS))
    if arm == "position0_rows_back":
        return p0
    if arm == "other_rows_back":
        return sorted(set(range(N_ROWS)) - set(p0))
    if arm == "position0_anchor_rows_back":
        return [i for i in p0 if i < lib.NB]
    if arm == "position0_probe_rows_back":
        return [i for i in p0 if i >= lib.NB]
    if arm == "start_token_model_rows_back":
        return list(range(N_ROWS)) if start_token else []
    if arm == "later_position_rows_back":
        return [] if start_token else sorted(set(range(N_ROWS)) - set(p0))
    raise ValueError(arm)


def mix(june: np.ndarray, clean: np.ndarray, rows) -> np.ndarray:
    """June's rows at `rows`, the clean rows everywhere else. Rows are copied; nothing is computed."""
    if june.shape != clean.shape or june.dtype != clean.dtype:
        raise ValueError("the two arrays of one model must have one shape and one dtype")
    idx = np.asarray(sorted(rows), dtype=np.int64)
    if idx.size and (idx[0] < 0 or idx[-1] >= len(clean) or len(set(idx.tolist())) != idx.size):
        raise ValueError("rows must be distinct row numbers of the array")
    out = clean.copy()
    out[idx] = june[idx]
    return out


def build(june: dict, clean: dict, rows: dict, arm: str) -> dict:
    """One set of arrays. rows[m]: the position-0 rows of model m."""
    return {m: mix(june[m], clean[m], june_rows(arm, rows[m], m in v1.START_TOKEN)) for m in v1.MINDS}


def score(reps: dict) -> tuple:
    """One set of arrays, scored as run.py scores arrays. Returns (the 90 pair rows, hits, the pairs).

    hits[i, j]: in the i-th cross-family ordered pair, probe word j was decoded as itself."""
    pre = {m: lib.profiles(reps[m]) for m in v1.MINDS}
    pis = v1.v0_dictionaries(pre)
    ident = np.arange(lib.NB)
    rows, hits, xpairs = [], [], []
    for (x, y), pi in pis.items():
        S = lib.decode_scores(pre[x][1], pre[y][1], pi)
        got = lib.read_scores(S)
        xfam = v1.FAMILY[x] != v1.FAMILY[y]
        rows.append({"a": x, "b": y, "xfam": xfam,
                     **{k: v1._r(got[k], 4) for k in ("top1", "top5", "kind", "within_kind")},
                     "dict_acc": v1._r((pi == ident).mean(), 4)})
        if xfam:
            hits.append(S.argmax(1) == np.arange(S.shape[0]))
            xpairs.append((x, y))
    return rows, np.array(hits), xpairs


def _mean(rows: list, field: str) -> float:
    return float(np.mean([r[field] for r in rows]))


def _cls(r: dict) -> str:
    return CLASSES[2 - sum(m in v1.START_TOKEN for m in (r["a"], r["b"]))]


def summary(rows: list) -> dict:
    """The readings of one set: means over the cross-family ordered pairs, as run.py takes them."""
    X = [r for r in rows if r["xfam"]]
    same = [r for r in rows if not r["xfam"]]
    out = {"n_ordered_pairs": len(X), **{k: v1._r(_mean(X, k)) for k in PAIR_FIELDS}, "by_start_token_class": {}}
    for c in CLASSES:
        rs = [r for r in X if _cls(r) == c]
        out["by_start_token_class"][c] = {
            "n_ordered_pairs": len(rs), **{k: (v1._r(_mean(rs, k), 4) if rs else None)
                                           for k in ("top1", "within_kind", "dict_acc")}}
    out["same_family"] = {"n_ordered_pairs": len(same),
                          **{k: (v1._r(_mean(same, k)) if same else None) for k in ("top1", "within_kind")}}
    return out


def hit_totals(hits: dict) -> dict:
    """Per set: the decodings that were right, over the cross-family ordered pairs and the probe words."""
    return {a: int(hits[a].sum()) for a in hits}


def hits_per_word(hits: dict) -> dict:
    """Per set and probe word: in how many of the cross-family ordered pairs the word was decoded as itself."""
    return {a: hits[a].sum(0).astype(int).tolist() for a in hits}


def hits_per_pair(hits: dict) -> dict:
    """Per set and cross-family ordered pair: how many of the probe words were decoded as themselves."""
    return {a: hits[a].sum(1).astype(int).tolist() for a in hits}


def shares_in_hits(totals: dict, decodings: int) -> dict:
    """How much of the difference between the clean set and June's is gone in each other set, counted in
    whole hits. No share is given unless the clean set's hits are above June's."""
    c, j = int(totals["clean"]), int(totals["june"])
    rise = c - j
    out = {"decodings": int(decodings), "clean_hits": c, "june_hits": j, "rise_in_hits": rise}
    for a in GATED + SECONDARY:
        out[a] = v1._r((c - int(totals[a])) / rise) if rise > 0 else None
    out["sum_of_the_two_gated"] = (v1._r((2 * c - int(totals[GATED[0]]) - int(totals[GATED[1]])) / rise)
                                   if rise > 0 else None)
    return out


def against_clean(rows: list, clean_rows: list, field: str = "top1") -> dict:
    """Pair by pair over the cross-family ordered pairs, one set against the clean set: how many pairs read
    lower, higher and the same, and the largest moves. No test is made of the counts: the two directions of
    a pair of models are not two independent pairs."""
    base = {(r["a"], r["b"]): r[field] for r in clean_rows if r["xfam"]}
    d = [r[field] - base[(r["a"], r["b"])] for r in rows if r["xfam"]]
    fell, rose = sum(x < 0 for x in d), sum(x > 0 for x in d)

    def in_hits(x):                 # both readings are whole hits out of 96, so a move is too; never below 0
        return v1._r(max(0, round(x * lib.NP_)) / lib.NP_, 4)

    return {"fell": fell, "rose": rose, "same": len(d) - fell - rose,
            "largest_fall": in_hits(-min(d)), "largest_rise": in_hits(max(d))}


def unordered_pairs(xpairs: list) -> tuple:
    """The cross-family pairs of models without their direction, and where the two directions of each one
    sit in the list of ordered pairs."""
    pos = {tuple(p): i for i, p in enumerate(xpairs)}
    und = sorted({tuple(sorted(p)) for p in pos})
    return und, np.array([[pos[(a, b)], pos[(b, a)]] for a, b in und], dtype=np.int64)


def draw(counts: dict, decodings: int, seed: int) -> dict:
    """Units drawn again with replacement: the probe words, or the pairs of models. One draw serves every
    set, and the dictionaries stay as found. counts[X][u] is set X's hits in unit u, a whole number, so no
    rounding enters. decodings: the decodings behind one set's hits.

    at_or_below_midpoint[X]: the fraction of draws in which set X's hits are at most the mean of the clean
    set's and June's in that draw. In a draw with a rise that is to say at least half of that draw's rise
    is gone in X; draws_with_no_rise counts the draws where it does not say that."""
    cnt = {a: np.asarray(counts[a], dtype=np.int64) for a in ARMS}
    n = len(cnt["clean"])
    idx = np.random.default_rng(seed).integers(0, n, size=(N_BOOT, n))
    S = {a: cnt[a][idx].sum(1) for a in ARMS}                       # per draw: whole hits
    rise = S["clean"] - S["june"]
    out = {"units": n, "draws": N_BOOT, "seed": seed, "draws_checksum": int(idx.sum()),
           "draws_with_no_rise": int(np.sum(rise <= 0)),
           "rise": [v1._r(np.percentile(rise / decodings, q)) for q in (2.5, 50, 97.5)],
           "draws_at_or_below_midpoint": {}, "at_or_below_midpoint": {}, "share": {}, "fall": {}}
    up = rise > 0
    for a in GATED + SECONDARY:
        k = int(np.sum(2 * S[a] <= S["clean"] + S["june"]))
        out["draws_at_or_below_midpoint"][a] = k
        out["at_or_below_midpoint"][a] = v1._r(k / N_BOOT)
        fall = S["clean"] - S[a]
        out["fall"][a] = [v1._r(np.percentile(fall / decodings, q)) for q in (2.5, 50, 97.5)]
        out["share"][a] = ([v1._r(np.percentile(fall[up] / rise[up], q)) for q in (2.5, 50, 97.5)]
                           if up.any() else None)
    return out


def resample(per_word: dict, per_pair: dict, xpairs: list) -> dict:
    """The two draws: the probe words, and the cross-family pairs of models without their direction (the
    two directions of a pair are drawn together)."""
    _, both = unordered_pairs(xpairs)
    decodings = len(xpairs) * lib.NP_
    per_unordered = {a: np.asarray(per_pair[a], dtype=np.int64)[both].sum(1) for a in ARMS}
    return {"probe_words": draw(per_word, decodings, SEED),
            "pairs_of_models": draw(per_unordered, decodings, SEED_PAIRS)}


def side_of_the_share(totals: dict, resampled: dict) -> dict:
    """For each gated set, the fraction of draws that fall on the side of one half where the share itself
    is: the draws at or below the midpoint where the share is at least one half, the other draws where it
    is below. Given for each of the two draws, and the smaller of the two, which the plan's table reads."""
    c, j = int(totals["clean"]), int(totals["june"])
    out = {}
    for a in GATED:
        if c <= j:
            out[a] = {"share_is_at_least_half": None, "over_probe_words": None,
                      "over_pairs_of_models": None, "the_smaller": None}
            continue
        high = 2 * int(totals[a]) <= c + j
        on = [k if high else N_BOOT - k for k in
              (resampled[d]["draws_at_or_below_midpoint"][a] for d in ("probe_words", "pairs_of_models"))]
        out[a] = {"share_is_at_least_half": bool(high), "over_probe_words": v1._r(on[0] / N_BOOT),
                  "over_pairs_of_models": v1._r(on[1] / N_BOOT), "the_smaller": v1._r(min(on) / N_BOOT)}
    return out


def left_out(per_pair: dict, xpairs: list, group: dict) -> dict:
    """The two gated shares again, in whole hits, each time without every pair that has a model of one
    group: group[m] is model m's family, or the model itself."""
    out = {}
    for g in sorted(set(group.values())):
        keep = np.array([g not in (group[x], group[y]) for x, y in xpairs])
        t = {a: int(np.asarray(per_pair[a], dtype=np.int64)[keep].sum()) for a in KNOWN + GATED}
        rise = t["clean"] - t["june"]
        out[g] = {"n_ordered_pairs": int(keep.sum()), "clean_hits": t["clean"], "june_hits": t["june"],
                  **{a: (v1._r((t["clean"] - t[a]) / rise) if rise > 0 else None) for a in GATED}}
    return out


def by_probe_row_kind(hits: np.ndarray, xpairs: list, rows: dict) -> dict:
    """Top-1 pooled over the cross-family ordered pairs, by whether the sent word's row is a position-0 row
    in the sender and in the receiver."""
    p0 = {m: np.isin(np.arange(lib.NB, N_ROWS), rows[m]) for m in v1.MINDS}
    cells = {"neither": [0, 0], "sender_only": [0, 0], "receiver_only": [0, 0], "both": [0, 0]}
    for i, (x, y) in enumerate(xpairs):
        for name, sel in (("neither", ~p0[x] & ~p0[y]), ("sender_only", p0[x] & ~p0[y]),
                          ("receiver_only", ~p0[x] & p0[y]), ("both", p0[x] & p0[y])):
            cells[name][0] += int(sel.sum())
            cells[name][1] += int(hits[i][sel].sum())
    return {k: {"n": n, "top1": (v1._r(h / n, 4) if n else None)} for k, (n, h) in cells.items()}


def plan_locked(plan: str) -> dict:
    out = {}
    for line in plan.splitlines():
        if line.startswith("- `") and line.rstrip().endswith("`") and line.count("`") == 4:
            _, name, _, sha, _ = line.split("`")
            out[name] = sha
    return out


def rows_fit_the_extraction(rows: dict, meta: dict) -> dict:
    return {"row_counts_equal_the_extractions": all(
                len(rows[m]) == meta[m]["one_token_inputs_bare_template"] for m in v1.MINDS),
            "no_position0_row_where_a_start_token": all(
                not rows[m] for m in v1.MINDS if meta[m]["start_token_on_every_input"]),
            "start_token_models_are_run_pys": sorted(
                m for m in v1.MINDS if meta[m]["start_token_on_every_input"]) == sorted(v1.START_TOKEN)}


def untouched_pairs(pair_rows: dict, rows: dict) -> dict:
    """In every mixed set, an ordered pair whose two models both carry clean arrays has to read exactly as
    in the clean set, and one whose two models both carry June's arrays exactly as in June's set."""
    ref = {k: {(r["a"], r["b"]): r for r in pair_rows[k]} for k in KNOWN}
    checked = differ = 0
    for arm in pair_rows:
        if arm in KNOWN:
            continue
        status = {}
        for m in v1.MINDS:
            n = len(june_rows(arm, rows[m], m in v1.START_TOKEN))
            status[m] = "clean" if n == 0 else ("june" if n == N_ROWS else None)
        for r in pair_rows[arm]:
            s = status[r["a"]]
            if s is not None and s == status[r["b"]]:
                checked += 1
                differ += int(any(r[f] != ref[s][(r["a"], r["b"])][f] for f in PAIR_FIELDS))
    return {"checked": checked, "differ": differ}


def hits_agree(pair_rows: dict, hits: dict) -> bool:
    """The per-word hits the resampling uses give each cross-family pair's top-1 back, in every set."""
    return all(v1._r(hits[arm][i].mean(), 4) == r["top1"]
               for arm in pair_rows for i, r in enumerate(x for x in pair_rows[arm] if x["xfam"]))


def kept_dictionaries(pair_rows: dict):
    """A dictionary is found from the anchor rows alone, so the set that changes probe rows only has to keep
    the clean set's dictionary accuracy in every ordered pair. The count of pairs where it does; None where
    that set is not among those scored."""
    if "position0_probe_rows_back" not in pair_rows:
        return None
    base = {(r["a"], r["b"]): r["dict_acc"] for r in pair_rows["clean"]}
    return sum(r["dict_acc"] == base[(r["a"], r["b"])] for r in pair_rows["position0_probe_rows_back"])


def control(pair_rows: dict, hits: dict, sums: dict, rows: dict, locked: dict, plan: str) -> dict:
    """The two known sets through this file's own path against the two committed receipts, every set's
    hits against its own readings, the dictionaries of the set that changes probe rows only against the
    clean set's, the row lists against what the extraction recorded, and the files against the hashes the
    plan locks."""
    rj = json.loads(RECEIPT_JUNE.read_text(encoding="utf-8"))
    rc = json.loads(RECEIPT_CLEAN.read_text(encoding="utf-8"))
    meta = json.loads(META.read_text(encoding="utf-8"))["models"]

    def equal_pairs(mine, theirs):
        t = {(r["a"], r["b"]): r for r in theirs}
        return sum(all(r[k] == t[(r["a"], r["b"])][k] for k in PAIR_FIELDS) for r in mine)

    untouched = untouched_pairs(pair_rows, rows)
    c = {"pairs": len(pair_rows["june"]),
         "june_pairs_equal_to_the_sealed_studys_receipt": equal_pairs(pair_rows["june"], rj["result"]["pairs"]),
         "clean_pairs_equal_to_the_clean_receipt": equal_pairs(pair_rows["clean"], rc["result"]["pairs"]),
         "june_top1": sums["june"]["top1"], "june_top1_in_receipt": rj["result"]["T1"]["top1"],
         "clean_top1": sums["clean"]["top1"], "clean_top1_in_receipt": rc["result"]["T1"]["top1"],
         "june_within_kind": sums["june"]["within_kind"],
         "june_within_kind_in_receipt": rj["result"]["K1"]["within_kind"],
         "clean_within_kind": sums["clean"]["within_kind"],
         "clean_within_kind_in_receipt": rc["result"]["K1"]["within_kind"],
         "hits_agree_with_the_readings": hits_agree(pair_rows, hits),
         "pairs_of_untouched_models": untouched,
         "arrays_are_the_ones_the_receipts_scored": bool(
             locked["../telepathy_reps.npz"] == rj["reps"]["sha256"]
             and locked["reps_clean.npz"] == rc["reps"]["sha256"]),
         "pairs_where_the_probe_rows_set_keeps_the_clean_dictionary": kept_dictionaries(pair_rows),
         **rows_fit_the_extraction(rows, meta),
         "locked_files_are_the_plans": locked == plan_locked(plan)}
    c["ok"] = int(c["pairs"] == 90
                  and c["june_pairs_equal_to_the_sealed_studys_receipt"] == 90
                  and c["clean_pairs_equal_to_the_clean_receipt"] == 90
                  and c["june_top1"] == c["june_top1_in_receipt"]
                  and c["clean_top1"] == c["clean_top1_in_receipt"]
                  and c["june_within_kind"] == c["june_within_kind_in_receipt"]
                  and c["clean_within_kind"] == c["clean_within_kind_in_receipt"]
                  and c["hits_agree_with_the_readings"]
                  and untouched["differ"] == 0
                  and untouched["checked"] == (UNTOUCHED_PAIRS if len(pair_rows) == len(ARMS) else 0)
                  and c["pairs_where_the_probe_rows_set_keeps_the_clean_dictionary"]
                  == (90 if len(pair_rows) == len(ARMS) else None)
                  and c["arrays_are_the_ones_the_receipts_scored"]
                  and c["row_counts_equal_the_extractions"]
                  and c["no_position0_row_where_a_start_token"]
                  and c["start_token_models_are_run_pys"]
                  and c["locked_files_are_the_plans"])
    return c


def smoke_world() -> tuple:
    """Made-up arrays with a planted answer. 'clean' is run.smoke_world(). 'June' is the same with one fixed
    direction mixed into a made-up list of rows, and a little noise in every other row."""
    clean = v1.smoke_world()
    r = np.random.default_rng(11)
    june, rows = {}, {}
    for m in v1.MINDS:
        rows[m] = [] if m in v1.START_TOKEN else sorted(r.choice(N_ROWS, 80, replace=False).tolist())
        j = clean[m] + 0.05 * r.standard_normal(clean[m].shape)
        j[rows[m]] = clean[m][rows[m]] + 3.0 * r.standard_normal(clean[m].shape[1])
        june[m] = j.astype(np.float32)
    return june, clean, rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefreeze", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--prereg", default=PREREG)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t0 = time.time()
    real = not (a.smoke or a.prefreeze)
    from styxx.prereg_ci import rescore          # before anything is scored: a run must be able to end

    out = Path(a.out) if a.out else HERE / ("receipt_rows_back_smoke.json" if a.smoke
                                            else "receipt_rows_back.json")
    if real and out.exists():
        print(f"run_rows_back.py: {out} exists; a receipt is not rewritten. Nothing was scored.",
              file=sys.stderr)
        return 2
    if a.smoke and out.exists() and not out.name.endswith("_smoke.json"):
        print(f"run_rows_back.py: {out} exists and is not a smoke receipt; it is not rewritten.",
              file=sys.stderr)
        return 2
    plan_path = REPO / a.prereg
    plan = plan_path.read_text(encoding="utf-8") if plan_path.exists() else ""
    locked = {f: v1._sha(HERE / f) for f in LOCKED}
    if real and locked != plan_locked(plan):
        want = plan_locked(plan)
        differ = sorted(f for f in set(locked) | set(want) if locked.get(f) != want.get(f))
        print(f"run_rows_back.py: these files are not the bytes the plan locks: {differ}. Nothing was "
              "scored. (On Windows the checkout has to keep LF line ends: git -c core.autocrlf=false.)",
              file=sys.stderr)
        return 2
    if not a.prefreeze:
        dry = rescore(plan, {"smoke": False, "result": {
            "control": {"ok": 0}, "shares": {"top1": dict.fromkeys(GATED, 0.0)},
            "side_of_the_share": {g: {"the_smaller": 1.0} for g in GATED}}})
        if dry["code"] is not None:
            print(f"run_rows_back.py: the plan's table does not read this runner's receipt: {dry['code']} "
                  f"{dry['detail']}. Nothing was scored.", file=sys.stderr)
            return 2

    if a.smoke:
        june, clean, rows = smoke_world()
    else:
        masks = json.loads(MASKS.read_text(encoding="utf-8"))["models"]
        if any(m not in masks for m in v1.MINDS):
            print("run_rows_back.py: a model is missing from the row lists. Nothing was scored.", file=sys.stderr)
            return 2
        rows = {m: list(masks[m]["one_token_rows"]) for m in v1.MINDS}
        fit = rows_fit_the_extraction(rows, json.loads(META.read_text(encoding="utf-8"))["models"])
        if not all(fit.values()):
            print(f"run_rows_back.py: the row lists do not fit the extraction's record: {fit}. "
                  "Nothing was scored.", file=sys.stderr)
            return 2
        zj, zc = np.load(JUNE), np.load(CLEAN)
        missing = [m for m in v1.MINDS if m not in zj.files or m not in zc.files]
        if missing:
            print(f"run_rows_back.py: {missing} missing from the arrays. Nothing was scored.", file=sys.stderr)
            return 2
        june, clean = {m: zj[m] for m in v1.MINDS}, {m: zc[m] for m in v1.MINDS}
    for m in v1.MINDS:
        for arr in (june[m], clean[m]):
            if arr.shape[0] != N_ROWS or not np.all(np.isfinite(arr)):
                print(f"run_rows_back.py: {m}: expected {N_ROWS} finite rows. Nothing was scored.",
                      file=sys.stderr)
                return 2

    pair_rows, hits, xpairs = {}, {}, None
    for arm in KNOWN:
        pair_rows[arm], hits[arm], xpairs = score(build(june, clean, rows, arm))
    if not a.smoke:
        # the two known sets against the two receipts, before any mixture exists
        first = control(pair_rows, hits, {k: summary(pair_rows[k]) for k in KNOWN}, rows, locked, plan)
        if a.prefreeze:
            print(json.dumps({"control": first}, indent=1))
            print("prefreeze: the two known sets only. No other set was built or scored, and nothing was "
                  "written. Until the plan lists the locked files, locked_files_are_the_plans is false and "
                  "ok is 0.")
            return 0
        if not first["ok"]:
            print("run_rows_back.py: the two known sets do not give the two receipts back here:\n"
                  f"{json.dumps(first, indent=1)}\nNo mixed set was built or scored and nothing was written.",
                  file=sys.stderr)
            return 2
    for arm in GATED + SECONDARY:
        pair_rows[arm], hits[arm], _ = score(build(june, clean, rows, arm))
    sums = {arm: summary(pair_rows[arm]) for arm in ARMS}

    if a.smoke:
        untouched = untouched_pairs(pair_rows, rows)
        ctl = {"note": "made-up arrays: there is no receipt to give back",
               "hits_agree_with_the_readings": hits_agree(pair_rows, hits),
               "pairs_of_untouched_models": untouched,
               "pairs_where_the_probe_rows_set_keeps_the_clean_dictionary": kept_dictionaries(pair_rows)}
        ctl["ok"] = int(ctl["hits_agree_with_the_readings"] and untouched["differ"] == 0
                        and untouched["checked"] == UNTOUCHED_PAIRS
                        and ctl["pairs_where_the_probe_rows_set_keeps_the_clean_dictionary"] == 90)
    else:
        ctl = control(pair_rows, hits, sums, rows, locked, plan)

    per_word, per_pair, totals = hits_per_word(hits), hits_per_pair(hits), hit_totals(hits)
    resampled = resample(per_word, per_pair, xpairs)
    res = {"control": ctl,
           "rows": {"position0_rows": {m: len(rows[m]) for m in v1.MINDS},
                    "of_them_anchors": {m: sum(i < lib.NB for i in rows[m]) for m in v1.MINDS},
                    "rows_per_model": N_ROWS,
                    "position0_rows_in_all": sum(len(rows[m]) for m in v1.MINDS),
                    "other_rows_in_all": sum(N_ROWS - len(rows[m]) for m in v1.MINDS)},
           "sets": sums,
           "hits": totals,
           "shares": {"top1": shares_in_hits(totals, len(xpairs) * lib.NP_)},
           "side_of_the_share": side_of_the_share(totals, resampled),
           "resampled": resampled,
           "against_clean": {arm: against_clean(pair_rows[arm], pair_rows["clean"])
                             for arm in GATED + SECONDARY + ("june",)},
           "left_out": {"one_family": left_out(per_pair, xpairs, v1.FAMILY),
                        "one_model": left_out(per_pair, xpairs, {m: m for m in v1.MINDS})},
           "by_probe_row_kind": {arm: by_probe_row_kind(hits[arm], xpairs, rows) for arm in ARMS},
           "cross_family_ordered_pairs": [list(p) for p in xpairs],
           "hits_per_ordered_pair": per_pair,
           "hits_per_probe_word": per_word,
           "pairs": {arm: pair_rows[arm] for arm in ARMS}}

    receipt = {"prereg": a.prereg, "smoke": bool(a.smoke),
               "arrays": {"june": "made-up" if a.smoke else "papers/mind-instrument/telepathy_reps.npz",
                          "clean": "made-up" if a.smoke else "papers/mind-instrument/telepathy-v1/reps_clean.npz"},
               "seeds": {"probe_words": SEED, "pairs_of_models": SEED_PAIRS}, "locked_sha256": locked,
               "versions": {"python": platform.python_version(), "numpy": np.__version__},
               "seconds": round(time.time() - t0, 1), "result": res}
    sc = rescore(plan, receipt)
    if sc["code"] is not None:
        print(f"run_rows_back.py: the plan's table does not score this run: {sc['code']} {sc['detail']}. "
              "Nothing was written and no reading was printed.", file=sys.stderr)
        return 2
    receipt.update(verdict=sc["verdict"], gates=sc["gates"], gates_sha256=sc["gates_sha256"])
    text = json.dumps(receipt, indent=1) + "\n"          # the whole text first, then one write
    try:
        with open(out, "x" if real else "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
    except FileExistsError:
        print(f"run_rows_back.py: {out} exists; a receipt is not rewritten.", file=sys.stderr)
        return 2
    print(json.dumps({k: res[k] for k in ("control", "rows", "hits", "shares", "side_of_the_share",
                                          "resampled", "against_clean", "left_out",
                                          "by_probe_row_kind")}, indent=1))
    print(json.dumps({arm: {k: sums[arm][k] for k in PAIR_FIELDS} for arm in ARMS}, indent=1))
    print(f"\nverdict: {sc['verdict']}  gates {sc['gates']}  -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
