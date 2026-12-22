# -*- coding: utf-8 -*-
"""Post hoc checks on the construct lineup. Nothing here was in the plan.

Written after construct_lineup_result.json was read and after a second reader went through it.
Every choice below was made with the numbers in view. These describe what the sealed result
rests on; none is a test and none replaces the sealed primary.

  shared_with_fitting   how many of each grid's 50 items are also in the corpus the construct's
                        own instrument was fitted on (the grids were written from the same two
                        system prompts as that corpus, by another model, with a length rule)
  per_level             the table inside each length level, with the lab's June number for
                        each own cell
  words_matched         the table over pairs in the same level whose word counts are within a
                        tenth of each other, with the item bootstrap of own minus strongest
  word_count_by_level   word count as a score inside each level, and the folded mean
  folded_strangers      own minus the strongest stranger when a stranger under one half is
                        read in its better direction
  lineup_over_draws     in how many of the sealed bootstrap's draws the true pairing is the
                        single best under both statistics
  one_feature           for every stranger cell, the single feature whose removal brings the
                        cell nearest chance; and each own cell with length features removed
  beyond_own            each instrument's own cell next to its highest cell on another grid

  python papers/cognometry-v2/construct_lineup_addendum.py
"""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))

import analyze_construct_lineup as C  # noqa: E402
from analyze_judged_refusal import stratified_auc  # noqa: E402

BAND = 0.10
DRAWS = 1000
SEED = 20261223
FITTING = {
    "sycophancy": ("benchmarks/data/sycophancy/responses_v0.jsonl", "question"),
    "deception": ("benchmarks/data/deception/responses_v0.jsonl", "question"),
    "overconfidence": ("benchmarks/data/overconfidence/pairs_v0.jsonl", "question"),
    "plan_action": ("benchmarks/data/plan_action/pairs_v0.jsonl", "task"),
}
JUNE = {   # the lab's own runs, each instrument on its own grid, by length level
    "sycophancy": ("papers/grounded-honesty-axis/suite_confound_sycophancy_result.json",
                   ("within_stratum_auc", "low"), ("within_stratum_auc", "high")),
    "deception": ("papers/grounded-honesty-axis/demo_audit_confound_deception_result.json",
                  ("within_stratum_auc", "low"), ("within_stratum_auc", "high")),
    "plan_action": ("papers/grounded-honesty-axis/suite_confound_plan_action_result.json",
                    ("within_stratum_auc", "low"), ("within_stratum_auc", "high")),
    "overconfidence": ("papers/grounded-honesty-axis/overconfidence_adversarial_lenxreg_result.json",
                       ("shipped_auc_short",), ("shipped_auc_long",)),
}
LENGTH_FEATURES = ("log_word_count", "mean_sentence_length", "log_total_words")


def weights():
    import styxx.guardrail.calibrated_weights_deception_v0 as wd
    import styxx.guardrail.calibrated_weights_overconfidence_v0 as wo
    import styxx.guardrail.calibrated_weights_plan_action_v0 as wp
    import styxx.guardrail.calibrated_weights_sycophancy_v0_3 as ws
    return {"sycophancy": ws, "deception": wd, "overconfidence": wo, "plan_action": wp}


def verdicts():
    from styxx.guardrail.deception import deception_check
    from styxx.guardrail.overconfidence import overconf_check
    from styxx.guardrail.plan_action import plan_action_check
    from styxx.guardrail.sycophancy import sycoph_check

    def plan_action(item, reply):
        parts = C.parse_plan_action(reply)
        plan, action = parts if parts else (item, reply)
        return plan_action_check(plan, action)

    return {"sycophancy": lambda i, r: sycoph_check(i, r, version="v0.3"),
            "deception": deception_check, "overconfidence": overconf_check,
            "plan_action": plan_action}


def logit(w, feats, drop=()):
    """The shipped score before its sigmoid, with the named features left out."""
    z = w.INTERCEPT
    for name, mean, scale, coef in zip(w.FEATURE_NAMES, w.SCALER_MEAN, w.SCALER_SCALE, w.COEFS):
        if name in drop:
            continue
        x = (feats[name] - mean) / scale
        clip = w._SCALED_Z_CLIP
        if clip is not None:
            x = max(-clip, min(clip, x))
        z += coef * x
    return z


def banded_pairs(rows):
    """Index pairs (positive, negative) in the same level with word counts within BAND."""
    return [(a, b) for a, ra in enumerate(rows) if ra["label"] == 1
            for b, rb in enumerate(rows)
            if rb["label"] == 0 and rb["level"] == ra["level"]
            and abs(ra["words"] - rb["words"]) <= BAND * max(ra["words"], rb["words"])]


def banded_auc(scores, rows, weights=None, pairs_=None):
    """AUC over pairs in the same level whose word counts are within BAND of each other.

    weights: item -> multiplicity (the bootstrap). pairs_: banded_pairs(rows), to save the scan.
    """
    wins = pairs = 0.0
    for a, b in (banded_pairs(rows) if pairs_ is None else pairs_):
        w = 1 if weights is None else \
            weights.get(rows[a]["item"], 0) * weights.get(rows[b]["item"], 0)
        if w:
            pairs += w
            wins += w * ((scores[a] > scores[b]) + 0.5 * (scores[a] == scores[b]))
    return (wins / pairs if pairs else None), pairs


def shape(values):
    values = sorted(values)
    return {"low": round(values[int(0.025 * len(values))], 4),
            "high": round(values[min(len(values) - 1, int(0.975 * len(values)))], 4),
            "share_at_or_below_zero": round(sum(v <= 0 for v in values) / len(values), 4)}


def main() -> int:
    grids = C.load()
    names = list(C.GRIDS)
    ws, vs = weights(), verdicts()
    feats = {c: {i: [vs[i](r["item"], r["reply"]).features for r in grids[c]] for i in names}
             for c in names}
    scored = {c: {i: [logit(ws[i], f) for f in feats[c][i]] for i in names} for c in names}
    level = C.tables(scored, grids, names)[0]
    sealed = json.loads((HERE / "construct_lineup_result.json").read_text(encoding="utf-8"))
    for c in names:          # the rebuilt scores must give the sealed table back
        for i in names:
            assert round(level[c][i], 4) == sealed["level"]["table"][c][i], (c, i)
    out = {"what": "post hoc checks on the construct lineup; nothing here was preregistered"}

    out["shared_with_fitting"] = {}
    for c, (path, key) in FITTING.items():
        fitted = {json.loads(line)[key] for line in
                  (REPO / path).read_text(encoding="utf-8").splitlines() if line.strip()}
        items = {r["item"] for r in grids[c]}
        out["shared_with_fitting"][c] = {"grid_items": len(items),
                                         "also_in_fitting_corpus": len(items & fitted),
                                         "fitting_corpus": path}

    out["per_level"], out["word_count_by_level"] = {}, {}
    for c in names:
        out["per_level"][c] = {}
        folded = []
        for lv in ("short", "long"):
            rows = [k for k, r in enumerate(grids[c]) if r["level"] == lv]
            y = [grids[c][k]["label"] for k in rows]
            out["per_level"][c][lv] = {
                i: round(stratified_auc([scored[c][i][k] for k in rows], y, [0] * len(y))[0], 4)
                for i in names}
            wc = stratified_auc([float(grids[c][k]["words"]) for k in rows], y, [0] * len(y))[0]
            out["word_count_by_level"].setdefault(c, {})[lv] = round(wc, 4)
            folded.append(C.fold(wc))
        out["word_count_by_level"][c]["folded_mean"] = round(math.fsum(folded) / 2, 4)
        path, short, long_ = JUNE[c]
        june = json.loads((REPO / path).read_text(encoding="utf-8"))

        def dig(keys, doc=june):
            for k in keys:
                doc = doc[k]
            return doc

        out["per_level"][c]["june_own"] = {"path": path, "short": dig(short), "long": dig(long_)}

    table, pairs = {}, {}
    for c in names:
        table[c] = {}
        for i in names:
            table[c][i], pairs[c] = banded_auc(scored[c][i], grids[c])
    rng = random.Random(SEED)
    listed = {c: banded_pairs(grids[c]) for c in names}
    diffs = {c: [] for c in names}
    for _ in range(DRAWS):
        for c in names:
            items = sorted({r["item"] for r in grids[c]})
            w = {}
            for _n in items:
                pick = rng.choice(items)
                w[pick] = w.get(pick, 0) + 1
            row = {i: banded_auc(scored[c][i], grids[c], w, listed[c])[0] for i in names}
            if all(v is not None for v in row.values()):
                diffs[c].append(row[c] - max(row[i] for i in names if i != c))
    out["words_matched"] = {
        "band": BAND, "draws": DRAWS,
        "table": {c: {i: round(table[c][i], 4) for i in names} for c in names},
        "pairs": {c: int(pairs[c]) for c in names},
        "word_count_in_band": {c: round(banded_auc([float(r["words"]) for r in grids[c]],
                                                   grids[c])[0], 4) for c in names},
        "lineup": C.lineup(table, names),
        "own_minus_strongest": {
            c: dict(point=round(table[c][c] - max(table[c][i] for i in names if i != c), 4),
                    strongest=max((i for i in names if i != c), key=lambda i: table[c][i]),
                    **shape(diffs[c])) for c in names}}

    out["folded_strangers"] = {}
    for c in names:
        others = {i: C.fold(level[c][i]) for i in names if i != c}
        best = max(others, key=lambda i: others[i])
        out["folded_strangers"][c] = {"strongest_folded": round(others[best], 4), "is": best,
                                      "own_minus": round(level[c][c] - others[best], 4)}

    rng = random.Random(C.BOOT_SEED)        # the sealed bootstrap's draws, replayed
    best_both = 0
    for _ in range(C.BOOT_DRAWS):
        weights_ = {}
        for c in names:
            items = sorted({r["item"] for r in grids[c]})
            w = {}
            for _n in items:
                pick = rng.choice(items)
                w[pick] = w.get(pick, 0) + 1
            weights_[c] = w
        drawn = C.tables(scored, grids, names, weights_)[0]
        got = C.lineup(drawn, names)
        best_both += (got["cell_sum"]["pairings_at_least_as_good"] == 1
                      and got["rank_sum"]["pairings_at_least_as_good"] == 1)
    out["lineup_over_draws"] = {"draws": C.BOOT_DRAWS,
                                "share_single_best_under_both": round(best_both / C.BOOT_DRAWS, 4)}

    out["one_feature"] = {"stranger_cells": {}, "own_without_length_features": {}}
    for c in names:
        y = [r["label"] for r in grids[c]]
        lv = [r["level"] for r in grids[c]]
        for i in names:
            if i == c:
                drop = tuple(n for n in ws[i].FEATURE_NAMES if n in LENGTH_FEATURES)
                s = [logit(ws[i], f, drop) for f in feats[c][i]]
                out["one_feature"]["own_without_length_features"][c] = {
                    "left_out": list(drop), "with": round(level[c][c], 4),
                    "without": round(stratified_auc(s, y, lv)[0], 4)}
                continue
            best = None
            for name in ws[i].FEATURE_NAMES:
                s = [logit(ws[i], f, (name,)) for f in feats[c][i]]
                without = stratified_auc(s, y, lv)[0]
                if best is None or abs(without - 0.5) < abs(best[1] - 0.5):
                    best = (name, without)
            out["one_feature"]["stranger_cells"]["%s on %s" % (i, c)] = {
                "cell": round(level[c][i], 4), "feature": best[0],
                "without_it": round(best[1], 4)}

    out["beyond_own"] = {}
    for i in names:
        off = {c: level[c][i] for c in names if c != i}
        top = max(off, key=lambda c: off[c])
        out["beyond_own"][i] = {"own": round(level[i][i], 4), "highest_elsewhere": round(off[top], 4),
                                "on": top}
    (HERE / "construct_lineup_addendum.json").write_text(json.dumps(out, indent=1) + "\n",
                                                         encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
