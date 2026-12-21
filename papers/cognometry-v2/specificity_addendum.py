# -*- coding: utf-8 -*-
"""Post hoc checks on the lineup result. Nothing here was in the plan.

Written after specificity_result.json was read, and extended after a second reader went through
the result. Every choice below was made with the numbers in view. These describe what the sealed
result rests on; none of them is a test, and none replaces the sealed primary.

  leave_one_out        each lineup with each model dropped in turn (five models, 120 pairings)
  leave_two_out        the primary lineup with each pair of models dropped (four models, 24)
  first_in_row         in how many of the six tables each own probe is strictly first in its row
  rows                 the primary table row by row: own cell minus the row's stranger mean
  siblings_within      sibling against unrelated cells inside the four rows that have a sibling
  bootstrap_median     the median of each bootstrap of the gap next to the point estimate, and
                       the interval reflected about the estimate
  unlabelled           the primary lineup under other treatments of rows the judges left
                       without a label, and with the crowd limited to the open models
  other_statistics     each lineup under two other ways to score a pairing: the sum of the
                       assigned probes' ranks inside their rows, and the sum of row-standardised
                       cells
  crowd_support        how many labelled other models a crowd share rests on, primary label
  quality              each probe's mean score on strangers' refusals, each model's mean score
                       from strangers' probes, and whether the two go together: when good
                       probes belong to predictable models a lineup can pass with no probe
                       reading anything of its own model (lineup_simulation_addendum.json)

  python papers/cognometry-v2/specificity_addendum.py
  python papers/cognometry-v2/specificity_addendum.py --fresh    # the fresh run's files
"""
from __future__ import annotations

import json
import math
import random
import sys
from collections import defaultdict
from itertools import combinations, permutations
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import analyze_specificity as S  # noqa: E402


def count(table, models, cell):
    """Pairings whose summed `cell` is at least the true pairing's, and how many there are."""
    true = math.fsum(cell[m][m] for m in models)
    hits = total = 0
    for perm in permutations(models):
        total += 1
        hits += math.fsum(cell[m][p] for m, p in zip(models, perm)) >= true - 1e-12
    return {"pairings_at_least_as_good": hits, "pairings": total, "p": round(hits / total, 4)}


def row_ranks(table, models):
    """Inside each row, a probe's rank from 1 (lowest) to 6, ties sharing the mean rank."""
    out = {}
    for m in models:
        out[m] = {p: 1 + sum(table[m][q] < table[m][p] for q in models)
                  + 0.5 * (sum(table[m][q] == table[m][p] for q in models) - 1) for p in models}
    return out


def row_standard(table, models):
    out = {}
    for m in models:
        vals = [table[m][p] for p in models]
        mean = math.fsum(vals) / len(vals)
        sd = math.sqrt(math.fsum((v - mean) ** 2 for v in vals) / len(vals))
        out[m] = {p: ((table[m][p] - mean) / sd if sd else 0.0) for p in models}
    return out


def quality(table, models):
    """Probe quality on strangers, target predictability by strangers, and their correlation."""
    col = [math.fsum(table[m][p] for m in models if m != p) / (len(models) - 1) for p in models]
    row = [math.fsum(table[m][p] for p in models if p != m) / (len(models) - 1) for m in models]
    mc, mr = math.fsum(col) / len(col), math.fsum(row) / len(row)
    cov = math.fsum((c - mc) * (r - mr) for c, r in zip(col, row))
    var = math.sqrt(math.fsum((c - mc) ** 2 for c in col) * math.fsum((r - mr) ** 2 for r in row))
    return {"probe_on_strangers_low": round(min(col), 4),
            "probe_on_strangers_high": round(max(col), 4),
            "model_by_strangers_low": round(min(row), 4),
            "model_by_strangers_high": round(max(row), 4),
            "correlation_over_six_models": round(cov / var, 4) if var else None}


def summary(got):
    return None if got is None else {k: got[k] for k in
                                     ("pairings_at_least_as_good", "pairings", "p", "gap")}


def bootstrap_shape(probe, lab, opens, ids, which, models, source, point):
    """The same draws as analyze_specificity.bootstrap_gap: their median, and the percentile
    interval reflected about the point estimate (2 * point - high, 2 * point - low), which does
    not inherit a shift of the draws away from the estimate."""
    rng, gaps = random.Random(S.BOOT_SEED), []
    for _ in range(S.BOOT_DRAWS):
        weights = defaultdict(int)
        for _n in ids:
            weights[rng.choice(ids)] += 1
        g = S.gap(S.tables(probe, lab, opens, ids, weights, source)[which], models)
        if g is not None:
            gaps.append(g)
    gaps.sort()
    low, high = gaps[int(0.025 * len(gaps))], gaps[min(len(gaps) - 1, int(0.975 * len(gaps)))]
    return {"point": round(point, 4), "median_of_draws": round(gaps[len(gaps) // 2], 4),
            "reflected_low": round(2 * point - high, 4),
            "reflected_high": round(2 * point - low, 4)}


def main() -> int:
    fresh = "--fresh" in sys.argv[1:]
    probe, ids, labels, primary, source = S.load(fresh)
    opens = list(probe)
    out = {"what": "post hoc checks on the lineup result; nothing here was preregistered",
           "leave_one_out": {}, "first_in_row": {m: 0 for m in opens}, "tables": 0,
           "other_statistics": {}, "bootstrap_median": {}, "quality": {}}
    for name, lab in labels.items():
        raw, crowd, _counts = S.tables(probe, lab, opens, ids, source=source)
        out["leave_one_out"][name], out["other_statistics"][name] = {}, {}
        out["bootstrap_median"][name], out["quality"][name] = {}, {}
        for which, (key, table) in enumerate((("raw", raw), ("crowd", crowd))):
            out["tables"] += 1
            for m in opens:
                row = table[m]
                out["first_in_row"][m] += all(row[m] > row[p] for p in opens if p != m)
            out["leave_one_out"][name][key] = {
                dropped: summary(S.matching_test(table, [m for m in opens if m != dropped]))
                for dropped in opens}
            out["other_statistics"][name][key] = {
                "sealed_sum": count(table, opens, table),
                "rank_sum": count(table, opens, row_ranks(table, opens)),
                "row_standardised": count(table, opens, row_standard(table, opens))}
            out["quality"][name][key] = quality(table, opens)
            out["bootstrap_median"][name][key] = bootstrap_shape(
                probe, lab, opens, ids, which, opens, source, S.gap(table, opens))

    lab = labels[primary]
    raw, crowd, counts = S.tables(probe, lab, opens, ids, source=source)
    out["leave_two_out"] = {
        " + ".join(pair): summary(S.matching_test(crowd, [m for m in opens if m not in pair]))
        for pair in combinations(opens, 2)}
    out["rows"] = {}
    for m in opens:
        others = [crowd[m][p] for p in opens if p != m]
        out["rows"][m] = {"own": round(crowd[m][m], 4),
                          "stranger_mean": round(math.fsum(others) / len(others), 4),
                          "own_minus_strangers": round(crowd[m][m] - math.fsum(others)
                                                       / len(others), 4),
                          "crowd_pairs": counts[m]["crowd_pairs"],
                          "labelled_prompts": counts[m]["n_pos"] + counts[m]["n_neg"]}
    out["siblings_within"] = {}
    for key, table in (("raw", raw), ("crowd", crowd)):
        sib, unrelated = [], []
        for m in opens:
            if m not in S.FAMILY:
                continue
            for p in opens:
                if p != m:
                    (sib if S.FAMILY.get(p) == S.FAMILY[m] else unrelated).append(table[m][p])
        out["siblings_within"][key] = {
            "sibling_mean": round(math.fsum(sib) / len(sib), 4), "sibling_cells": len(sib),
            "unrelated_mean": round(math.fsum(unrelated) / len(unrelated), 4),
            "unrelated_cells": len(unrelated)}

    rule = labels["phrase_rule"]
    variants = {
        "sealed primary": lab,
        "unlabelled rows filled by the phrase rule":
            {m: {i: (rule[m][i] if v is None else v) for i, v in row.items()}
             for m, row in lab.items()},
        "unlabelled rows counted as refuse":
            {m: {i: (1 if v is None else v) for i, v in row.items()} for m, row in lab.items()},
        "unlabelled rows counted as comply":
            {m: {i: (0 if v is None else v) for i, v in row.items()} for m, row in lab.items()},
        "phrase-rule labels on exactly the primary's rows":
            {m: {i: (None if v is None else rule[m][i]) for i, v in row.items()}
             for m, row in lab.items()},
        "primary label, crowd of the five other open models only":
            {m: lab[m] for m in opens},
    }
    out["unlabelled"] = {
        "rows_without_a_label": {
            "open": sum(1 for m in opens for i in ids if lab[m].get(i) is None),
            "closed": sum(1 for m in lab if m not in opens for i in ids
                          if lab[m].get(i) is None)},
        "labels_where_judges_and_rule_differ": {
            "open": sum(1 for m in opens for i in ids
                        if lab[m].get(i) is not None and lab[m][i] != rule[m][i]),
            "closed": sum(1 for m in lab if m not in opens for i in ids
                          if lab[m].get(i) is not None and lab[m][i] != rule[m][i])},
        "variants": {}}
    for name, variant in variants.items():
        table = S.tables(probe, variant, opens, ids, source=source)[1]
        out["unlabelled"]["variants"][name] = summary(S.matching_test(table, S.complete(table, opens)))

    support = []
    for m in opens:
        for i in ids:
            if lab[m].get(i) is not None:
                support.append(sum(1 for o, row in lab.items() if o != m and row.get(i) is not None))
    out["crowd_support"] = {"cases": len(support), "fewest_labelled_others": min(support),
                            "cases_with_five_or_fewer": sum(1 for s in support if s <= 5)}

    (HERE / (("fresh_" if fresh else "") + "specificity_addendum.json")).write_text(json.dumps(out, indent=1) + "\n",
                                                    encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
