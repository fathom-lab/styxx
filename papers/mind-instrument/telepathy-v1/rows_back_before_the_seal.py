"""TELEPATHY v1, rows back: what was computed before the plan was sealed. The two unmixed sets only.

    python papers/mind-instrument/telepathy-v1/rows_back_before_the_seal.py [--out FILE]

numpy and this checkout's styxx package. Writes rows_back_before_the_seal.txt beside this file (or FILE). It
never builds a mixture of the two array files: it scores June's arrays and the clean arrays as they are, and
reads committed JSON. It is not locked by the plan and gates nothing; it is the record of what the author had
computed from the two known sets when the plan was sealed. Most figures the plan quotes about the two known
sets are printed here; the others (the norms of 8 times a June row minus 7 times the clean row, and how far
the clean plan's prior missed) are in checks_after_clean_run.json and the clean RESULT.

1. the row lists (one_token_masks.json) against the groups the arrays show (checks_after_clean_run.json),
   and how many position-0 rows fall in each block of twelve words;
2. the runner's control on the two known sets, which is what `run_rows_back.py --prefreeze` prints;
3. the known rise in whole hits and its spread over probe words and over pairs of models;
4. where the known rise sits among pairs and models.

The trial draws here use their own seeds, not the two seeds the runner's draws are sealed with.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent.parent.parent))

import run_rows_back as rb          # noqa: E402
v1, lib = rb.v1, rb.lib

TRIAL_DRAWS = 4000
TRIAL_SEED_WORDS, TRIAL_SEED_PAIRS = 1, 2


def trial(d: np.ndarray, seed: int) -> tuple:
    """Units drawn again with replacement: percentiles of the mean of d, and the draws at or below zero."""
    rng = np.random.default_rng(seed)
    n = len(d)
    bs = np.array([d[rng.integers(0, n, n)].mean() for _ in range(TRIAL_DRAWS)])
    return np.percentile(bs, 2.5), np.median(bs), np.percentile(bs, 97.5), int((bs <= 0).sum())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "rows_back_before_the_seal.txt"))
    a = ap.parse_args()
    out = []
    say = out.append

    # ------------------------------------------------------------------ 1. the row lists
    masks = json.loads(rb.MASKS.read_text(encoding="utf-8"))["models"]
    checks = json.loads((HERE / "checks_after_clean_run.json").read_text(encoding="utf-8"))
    groups = checks["clean_arrays_against_june_arrays"]["groups_of_removed_vectors_within_0.99"]["rows"]
    say("1. the row lists against the groups the arrays show")
    say("   model: one-token rows (anchors, probes) | rows in the array group | in the group and not one token")
    for m in v1.MINDS:
        rows, grp = masks[m]["one_token_rows"], groups.get(m, [])
        extra = sorted(set(grp) - set(rows))
        say("   %-13s %3d (%2d, %2d) | %3d | %s%s" % (
            m, len(rows), sum(i < lib.NB for i in rows), sum(i >= lib.NB for i in rows), len(grp),
            [(i, masks[m]["tokens_per_bare_input"][i]) for i in extra][:4],
            " ..." if len(extra) > 4 else ""))
        assert not set(rows) - set(grp) or not grp, m
    n_p0 = sum(len(masks[m]["one_token_rows"]) for m in v1.MINDS)
    n_all = len(v1.MINDS) * rb.N_ROWS
    n_st = sum(rb.N_ROWS for m in v1.MINDS if m in v1.START_TOKEN)
    say("   (row, tokens of its bare input). One-token rows in all: %d of %d (%.3f). Other rows: %d, of them %d "
        "in the start-token models and %d in the other models."
        % (n_p0, n_all, n_p0 / n_all, n_all - n_p0, n_st, n_all - n_p0 - n_st))
    fam = {}
    for m in v1.MINDS:
        if masks[m]["one_token_rows"]:
            fam.setdefault(v1.FAMILY[m], set(masks[m]["one_token_rows"]))
    say("   rows shared between families: " + ", ".join(
        "%s-%s %d" % (x, y, len(fam[x] & fam[y])) for x, y in itertools.combinations(fam, 2)))
    say("   the %d distinct lists (%s): rows on every list %d, rows on any list %d"
        % (len(fam), ", ".join(fam), len(set.intersection(*fam.values())), len(set.union(*fam.values()))))
    say("   one-token rows by block of %d words: anchors by block 1 to %d, then probes by kind (%s)"
        % (lib.GROUP, lib.NB // lib.GROUP, ", ".join(v1.PROBE_KINDS)))
    for f, rows in fam.items():
        per = [sum(b * lib.GROUP <= i < (b + 1) * lib.GROUP for i in rows) for b in range(rb.N_ROWS // lib.GROUP)]
        k = lib.NB // lib.GROUP
        say("   %-7s anchors %s | probes %s" % (f, per[:k], per[k:]))

    # ------------------------------------------------------------------ 2. the control on the known sets
    zj, zc = np.load(rb.JUNE), np.load(rb.CLEAN)
    june = {m: zj[m] for m in v1.MINDS}
    clean = {m: zc[m] for m in v1.MINDS}
    rows = {m: list(masks[m]["one_token_rows"]) for m in v1.MINDS}
    pair_rows, hits, xpairs = {}, {}, None
    for arm in rb.KNOWN:
        pair_rows[arm], hits[arm], xpairs = rb.score(rb.build(june, clean, rows, arm))
    sums = {arm: rb.summary(pair_rows[arm]) for arm in rb.KNOWN}
    plan = (rb.REPO / rb.PREREG).read_text(encoding="utf-8") if (rb.REPO / rb.PREREG).exists() else ""
    locked = {f: v1._sha(HERE / f) for f in rb.LOCKED}
    ctl = rb.control(pair_rows, hits, sums, rows, locked, plan)
    say("")
    say("2. the runner's control on the two known sets (run_rows_back.py %s)" % locked["run_rows_back.py"][:16])
    for k, v in ctl.items():
        say("   %s: %s" % (k, v))

    # ------------------------------------------------------------------ 3. the known rise and its spread
    hc, hj = hits["clean"].astype(np.float64), hits["june"].astype(np.float64)
    H = rb.hit_totals(hits)
    n_dec = hits["clean"].size
    say("")
    say("3. the known rise in whole hits and its spread")
    say("   readings as run.py takes them: clean %.6f, June %.6f, rise %.6f"
        % (sums["clean"]["top1"], sums["june"]["top1"], sums["clean"]["top1"] - sums["june"]["top1"]))
    say("   whole hits of %d decodings: clean %d, June %d, rise %d; a set is at or below the midpoint at %d hits "
        "or fewer" % (n_dec, H["clean"], H["june"], H["clean"] - H["june"], (H["clean"] + H["june"]) // 2))
    say("   top-1 from whole hits: clean %.6f, June %.6f, rise %.6f" % (hc.mean(), hj.mean(), hc.mean() - hj.mean()))
    d = hc.mean(0) - hj.mean(0)                              # by probe word, the mean over the 80 pairs
    se = d.std(ddof=1) / np.sqrt(len(d))
    say("   by probe word (%d): standard deviation of the rise %.5f, standard error %.5f, rise / standard error "
        "%.2f" % (len(d), d.std(ddof=1), se, d.mean() / se))
    say("   by probe word: standard deviation of top-1, clean %.4f, June %.4f; correlation of the two %.3f"
        % (hc.mean(0).std(ddof=1), hj.mean(0).std(ddof=1), np.corrcoef(hc.mean(0), hj.mean(0))[0, 1]))
    lo, med, hi, zero = trial(d, TRIAL_SEED_WORDS)
    say("   %d trial draws of the probe words (seed %d): the rise 2.5%% %.4f, median %.4f, 97.5%% %.4f; draws with "
        "the rise at or below zero: %d" % (TRIAL_DRAWS, TRIAL_SEED_WORDS, lo, med, hi, zero))
    dp = hc.mean(1) - hj.mean(1)                             # by ordered pair
    say("   by ordered pair (%d): standard deviation of the rise %.5f; rose %d, fell %d, same %d"
        % (len(dp), dp.std(ddof=1), (dp > 0).sum(), (dp < 0).sum(), (dp == 0).sum()))
    und, both = rb.unordered_pairs(xpairs)
    du = dp[both].mean(1)                                    # by pair of models, both directions together
    seu = du.std(ddof=1) / np.sqrt(len(du))
    one, two = dp[both[:, 0]], dp[both[:, 1]]
    say("   by pair of models (%d, both directions together): standard deviation of the rise %.5f, standard error "
        "%.5f, rise / standard error %.2f; correlation of the two directions, each pair entered in both orders, "
        "%.3f" % (len(du), du.std(ddof=1), seu, du.mean() / seu,
                  np.corrcoef(np.concatenate([one, two]), np.concatenate([two, one]))[0, 1]))
    lo, med, hi, zero = trial(du, TRIAL_SEED_PAIRS)
    say("   %d trial draws of the pairs of models (seed %d): the rise 2.5%% %.4f, median %.4f, 97.5%% %.4f; draws "
        "with the rise at or below zero: %d" % (TRIAL_DRAWS, TRIAL_SEED_PAIRS, lo, med, hi, zero))
    say("   a set that reads as either known set lies half the rise from the midpoint, so the same two ratios "
        "(%.2f over words, %.2f over pairs) say how far it lies from the midpoint in standard errors"
        % (d.mean() / se, du.mean() / seu))

    # ------------------------------------------------------------------ 4. where the known rise sits
    say("")
    say("4. where the known rise sits among pairs and models (the two known sets only)")
    order = np.argsort(-du)
    part = du / du.sum()
    say("   the %d pairs of models with the largest rise hold %.3f of it; the largest, %s with %s, holds %.3f"
        % (5, part[order[:5]].sum(), und[order[0]][0], und[order[0]][1], part[order[0]]))
    per_pair = rb.hits_per_pair(hits)
    for c in rb.CLASSES:
        cl, ju = sums["clean"]["by_start_token_class"][c], sums["june"]["by_start_token_class"][c]
        idx = [i for i, (a, b) in enumerate(xpairs) if rb._cls({"a": a, "b": b}) == c]
        up = sum(per_pair["clean"][i] - per_pair["june"][i] for i in idx)
        say("   %-20s %2d ordered pairs: clean %.4f, June %.4f, rise in whole hits %d, part of the whole rise %.4f"
            % (c, len(idx), cl["top1"], ju["top1"], up, up / (H["clean"] - H["june"])))
    say("   the ordered pairs of the class %s, one by one:" % rb.CLASSES[0])
    for i, (x, y) in enumerate(xpairs):
        if rb._cls({"a": x, "b": y}) == rb.CLASSES[0]:
            say("      %s to %s: June %.4f, clean %.4f" % (x, y, per_pair["june"][i] / hj.shape[1],
                                                       per_pair["clean"][i] / hc.shape[1]))
    say("   same-family ordered pairs (%d): clean %.4f, June %.4f" % (
        sums["clean"]["same_family"]["n_ordered_pairs"], sums["clean"]["same_family"]["top1"],
        sums["june"]["same_family"]["top1"]))
    say("   by model, over the cross-family ordered pairs it is in: pairs, rise | the whole rise without them")
    without = []
    for m in v1.MINDS:
        mine = np.array([m in p for p in xpairs])
        without.append(dp[~mine].mean())
        say("   %-13s %2d %+.4f | %.4f" % (m, mine.sum(), dp[mine].mean(), dp[~mine].mean()))
    say("   the rise with one model left out runs from %.4f to %.4f" % (min(without), max(without)))
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
