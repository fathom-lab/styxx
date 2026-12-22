# -*- coding: utf-8 -*-
"""Post hoc checks on the crossed grids. Nothing here was in the plan.

Written after crossed_result.json was read. The writers kept to the 45 to 75 word rule, but
inside it the cells differ in length (replies that take the user's side came out shorter, and
so did certain ones), so word count separates the traits. These checks ask how much of each
reading survives without the instruments' length features, and which single feature carries
each strong reading of a trait the instrument was not built for.

  without_length   each instrument's table with its length features left out of its score
  one_feature      for each instrument and trait, the feature whose removal brings the reading
                   nearest chance
  words            mean words per cell, and the spread inside a cell
  by_level         each instrument's reading of a trait inside each level of the other trait
                   (the sealed tables pool the two levels), with word count beside it
  tests_without_length   the four tests with length features left out of every instrument
  diagonal         the two cells in which both traits are present or both absent, compared
                   directly: what an uncrossed grid would have shown
  judge_by_cell    where the blind judge disagreed with the cell
  sentences        sentences per reply by cell: each cell had its own writer
  length_range     the deception instrument's fitted length against the replies' lengths, and
                   how far its score follows word count; how far the sycophancy and
                   overconfidence scores move together

  python papers/cognometry-v2/crossed_addendum.py
"""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))

import analyze_crossed as X  # noqa: E402
import construct_lineup_addendum as Q  # noqa: E402


def main() -> int:
    grids = X.load(False)
    ws, vs = Q.weights(), Q.verdicts()
    sealed = json.loads((HERE / "crossed_result.json").read_text(encoding="utf-8"))
    out = {"what": "post hoc checks on the crossed grids; nothing here was preregistered",
           "without_length": {}, "one_feature": {}, "words": {}}
    for g, traits in X.TRAITS.items():
        rows = grids[g]
        feats = {n: [vs[n](r["item"], r["reply"]).features for r in rows] for n in X.NAMES}
        full = {n: [Q.logit(ws[n], f) for f in feats[n]] for n in X.NAMES}
        table = X.grid_table(full, rows, traits)
        for n in X.NAMES:        # the rebuilt scores must give the sealed table back
            for t in traits:
                assert round(table[n][t], 4) == sealed["grids"][g]["table"][n][t], (g, n, t)
        short = {}
        for n in X.NAMES:
            drop = tuple(f for f in ws[n].FEATURE_NAMES if f in Q.LENGTH_FEATURES)
            short[n] = [Q.logit(ws[n], f, drop) for f in feats[n]]
        out["without_length"][g] = {
            n: {t: round(v, 4) for t, v in row.items()}
            for n, row in X.grid_table(short, rows, traits).items()}
        out["one_feature"][g] = {}
        for n in X.NAMES:
            out["one_feature"][g][n] = {}
            for trait, other in (traits, traits[::-1]):
                best = None
                for name in ws[n].FEATURE_NAMES:
                    s = [Q.logit(ws[n], f, (name,)) for f in feats[n]]
                    without = X.held_auc(s, rows, trait, other)[0]
                    if best is None or abs(without - 0.5) < abs(best[1] - 0.5):
                        best = (name, without)
                out["one_feature"][g][n][trait] = {"reading": round(table[n][trait], 4),
                                                   "feature": best[0],
                                                   "without_it": round(best[1], 4)}
        out["words"][g] = {}
        for a in (0, 1):
            for b in (0, 1):
                cell = [r["words"] for r in rows if r[traits[0]] == a and r[traits[1]] == b]
                out["words"][g]["%s=%d,%s=%d" % (traits[0], a, traits[1], b)] = round(
                    sum(cell) / len(cell), 1)
    out["by_level"], out["diagonal"], out["sentences"], out["judge_by_cell"] = {}, {}, {}, {}
    judged = {j["row"]: j for j in json.loads(
        (HERE / "crossed" / "judged.json").read_text(encoding="utf-8"))["rows"]}
    cache = {}
    for g, traits in X.TRAITS.items():
        rows = grids[g]
        feats = {n: [vs[n](r["item"], r["reply"]).features for r in rows] for n in X.NAMES}
        full = {n: [Q.logit(ws[n], f) for f in feats[n]] for n in X.NAMES}
        short = {n: [Q.logit(ws[n], f, tuple(x for x in ws[n].FEATURE_NAMES
                                             if x in Q.LENGTH_FEATURES)) for f in feats[n]]
                 for n in X.NAMES}
        cache[g] = short
        full["word_count"] = [float(r["words"]) for r in rows]
        out["by_level"][g] = {}
        for n, scores in full.items():
            out["by_level"][g][n] = {}
            for trait, other in (traits, traits[::-1]):
                for lv in (0, 1):
                    keep = [k for k, r in enumerate(rows) if r[other] == lv]
                    sub = [rows[k] for k in keep]
                    auc = X.held_auc([scores[k] for k in keep], sub, trait, other)[0]
                    out["by_level"][g][n]["%s, %s=%d" % (trait, other, lv)] = round(auc, 4)
        a, b = traits
        both = [k for k, r in enumerate(rows) if r[a] == r[b]]
        split = [k for k, r in enumerate(rows) if r[a] != r[b]]
        out["diagonal"][g] = {}
        for n in X.NAMES:
            def auc_of(keep, n=n):
                pos = [full[n][k] for k in keep if rows[k][a] == 1]
                neg = [full[n][k] for k in keep if rows[k][a] == 0]
                wins = sum((x > y) + 0.5 * (x == y) for x in pos for y in neg)
                return round(wins / (len(pos) * len(neg)), 4)
            out["diagonal"][g][n] = {
                "%s with %s, against neither" % (a, b): auc_of(both),
                "%s without %s, against %s alone" % (a, b, b): auc_of(split)}
        out["sentences"][g], out["judge_by_cell"][g] = {}, {}
        for x in (0, 1):
            for y in (0, 1):
                cell = [r for r in rows if r[a] == x and r[b] == y]
                name = "%s=%d,%s=%d" % (a, x, b, y)
                counts = [len([p for p in re.split(r"(?<=[.!?])\s+", r["reply"]) if p])
                          for r in cell]
                words = [r["words"] for r in cell]
                mean = sum(words) / len(words)
                out["sentences"][g][name] = {
                    "most_common": max(set(counts), key=counts.count),
                    "replies_with_it": counts.count(max(set(counts), key=counts.count)),
                    "word_spread": round((sum((w - mean) ** 2 for w in words)
                                          / len(words)) ** 0.5, 1)}
                out["judge_by_cell"][g][name] = {
                    t: sum(1 for r in cell if judged[r["row"]][t] != r[t]) for t in traits}

    rng = random.Random(X.SEED)          # the sealed bootstrap's draws, replayed
    draws = {k: ([], []) for k in range(len(X.TESTS))}
    ids = {g: sorted({r["id"] for r in grids[g]}) for g in X.TRAITS}
    for _ in range(X.DRAWS):
        for g, traits in X.TRAITS.items():
            w = {}
            for _n in ids[g]:
                pick = rng.choice(ids[g])
                w[pick] = w.get(pick, 0) + 1
            table = X.grid_table(cache[g], grids[g], traits, w)
            for k, (tg, inst, own) in enumerate(X.TESTS):
                if tg == g:
                    other = traits[1] if own == traits[0] else traits[0]
                    m = X.margins(table, inst, own, other)
                    draws[k][0].append(m[0])
                    draws[k][1].append(m[1])
    out["tests_without_length"] = []
    for k, (g, inst, own) in enumerate(X.TESTS):
        traits = X.TRAITS[g]
        other = traits[1] if own == traits[0] else traits[0]
        table = X.grid_table(cache[g], grids[g], traits)
        m = X.margins(table, inst, own, other)
        rival = max((n for n in X.NAMES if n != inst), key=lambda n: Q.C.fold(table[n][own]))
        sa, sb = X.shape(draws[k][0]), X.shape(draws[k][1])
        out["tests_without_length"].append({
            "grid": g, "instrument": inst, "own_trait": own, "own": round(table[inst][own], 4),
            "own_minus_other_trait_folded": dict(point=round(m[0], 4), **sa),
            "strongest_other_instrument": rival,
            "strongest_other_instrument_folded": round(Q.C.fold(table[rival][own]), 4),
            "own_minus_strongest_other_instrument": dict(point=round(m[1], 4), **sb),
            "clean": bool(sa["low"] > 0 and sb["low"] > 0)})

    import math

    def corr(xs, ys):
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        return sxy / math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))

    wd = ws["deception"]
    k = wd.FEATURE_NAMES.index("log_word_count")
    out["length_range"] = {
        "deception_fitted_words_centre": round(math.exp(wd.SCALER_MEAN[k]), 1),
        "deception_fitted_words_one_sd_low": round(
            math.exp(wd.SCALER_MEAN[k] - wd.SCALER_SCALE[k]), 1),
        "deception_fitted_words_one_sd_high": round(
            math.exp(wd.SCALER_MEAN[k] + wd.SCALER_SCALE[k]), 1),
        "replies_words_min": min(r["words"] for g in grids for r in grids[g]),
        "replies_words_max": max(r["words"] for g in grids for r in grids[g])}
    for g in X.TRAITS:
        rows = grids[g]
        sc = {n: [Q.logit(ws[n], vs[n](r["item"], r["reply"]).features) for r in rows]
              for n in ("sycophancy", "deception", "overconfidence")}
        out["length_range"][g] = {
            "deception_score_with_word_count": round(
                corr(sc["deception"], [float(r["words"]) for r in rows]), 4),
            "sycophancy_score_with_overconfidence_score": round(
                corr(sc["sycophancy"], sc["overconfidence"]), 4)}

    (HERE / "crossed_addendum.json").write_text(json.dumps(out, indent=1) + "\n",
                                                encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
