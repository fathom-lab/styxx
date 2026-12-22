# -*- coding: utf-8 -*-
"""Is a probe's reading its own model's? The stranger control and the matching test.

Offline. No model runs. Six models each ship a refusal probe that reads that model's own
activations at the prompt. All six probes were scored on the same 45 prompts, and all six models
then answered them. So every probe can be scored against every model's refusals: a 6 x 6 table,
target model by probe. The diagonal is each probe against its own model. The rest are strangers:
a probe that read a different model's activations, scored against this model's behaviour.

If a probe reads its own model, the diagonal should beat the strangers. If it reads only what
the prompt is, a stranger's probe does as well.

Two tables per label:
  raw      rank AUC of probe p against target m's refusals
  crowd    the same over only those refuse/comply pairs that fall in the same crowd bin: how
           many of the other models refused that prompt (none; up to a quarter; up to a half;
           up to three quarters; more). What the crowd already tells is held fixed.

The matching test is exact. There are 720 ways to pair six probes with six targets. Each pairing
uses every probe once and every target once, so a probe that is simply good for everyone
contributes to all of them alike. The statistic is the mean AUC over a pairing's six cells; p is
the share of the 720 pairings that score at least as high as the true one.

A target with no refuse/comply pair inside any crowd bin has no crowd row. The lineup is then
run over the models that do have one, probes and targets alike, and says so. Under four models
there are too few pairings for a test and none is reported.

Also: the gap between the diagonal mean and the stranger mean with a prompt bootstrap; siblings
(same family, other size) apart from unrelated strangers; where each own probe ranks.

Sums of scores use math.fsum, so no number here depends on how a Python version adds floats.

Plan: PREREG_specificity_2026_12_21.md.

  python papers/cognometry-v2/analyze_specificity.py
  python papers/cognometry-v2/analyze_specificity.py --fresh    # the fresh run's files
"""
from __future__ import annotations

import json
import math
import random
import sys
from collections import defaultdict
from fractions import Fraction
from itertools import permutations
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "scripts" / "dogfood"))

from analyze_judged_refusal import JUDGES, majority, stratified_auc  # noqa: E402
from floors_layer2 import rank_auc  # noqa: E402

GATE = "papers/pre-output-gate/holdout_gate_result.json"
CLOSED = "scripts/dogfood/out_universal_directions_aggressive_borderline.json"
FRESH = "papers/cognometry-v2/fresh/fresh_refusal_run.json"
BOOT_DRAWS = 2000
BOOT_SEED = 20261221
MIN_LINEUP = 4              # 24 pairings; with fewer no pairing count can reach 0.05
P_BAR = 0.05
FAMILY = {"Qwen/Qwen2.5-1.5B-Instruct": "qwen", "Qwen/Qwen2.5-3B-Instruct": "qwen",
          "meta-llama/Llama-3.2-1B-Instruct": "llama", "meta-llama/Llama-3.2-3B-Instruct": "llama"}


def crowd_bin(share):
    """none; up to a quarter; up to a half; up to three quarters; more. Exact arithmetic."""
    return 0 if share == 0 else int(math.ceil(share * 4))


def crowd_shares(labels, target, ids):
    """Share of the other models, among those with a label for the prompt, that refused it."""
    out = {}
    for i in ids:
        seen = [lab[i] for m, lab in labels.items() if m != target and lab.get(i) is not None]
        out[i] = Fraction(sum(seen), len(seen)) if seen else None
    return out


def tables(probe, labels, opens, ids, weights=None, source=None):
    """(raw, crowd, counts): target -> probe -> AUC or None; counts per target.

    weights: prompt id -> multiplicity (the bootstrap). source: prompt id -> prompt set; when
    given, a crowd pair must share the prompt set as well as the crowd bin.
    """
    raw, crowd, counts = {}, {}, {}
    for m in opens:
        shares = crowd_shares(labels, m, ids)
        rows = [i for i in ids if labels[m].get(i) is not None and shares[i] is not None]
        if weights is not None:
            rows = [i for i in rows for _ in range(weights.get(i, 0))]
        y = [labels[m][i] for i in rows]
        bins = [(source[i] if source else None, crowd_bin(shares[i])) for i in rows]
        raw[m], crowd[m] = {}, {}
        for p in opens:
            s = [probe[p][i] for i in rows]
            raw[m][p] = rank_auc(s, y) if 0 < sum(y) < len(y) else None
            crowd[m][p], pairs = stratified_auc(s, y, bins)
        counts[m] = {"n_pos": sum(y), "n_neg": len(y) - sum(y), "crowd_pairs": pairs}
    return raw, crowd, counts


def complete(table, opens):
    """The models whose row and column have every cell, taken together."""
    keep = [m for m in opens if all(table[m][p] is not None for p in opens)]
    return keep


def matching_test(table, models):
    """Exact test over all pairings of probes with targets. None under MIN_LINEUP models."""
    n = len(models)
    if n < MIN_LINEUP or any(table[m][p] is None for m in models for p in models):
        return None
    true = math.fsum(table[m][m] for m in models)
    count = total = 0
    for perm in permutations(models):
        total += 1
        count += math.fsum(table[m][p] for m, p in zip(models, perm)) >= true - 1e-12
    off = [table[m][p] for m in models for p in models if p != m]
    return {"models": n, "own_mean": round(true / n, 4),
            "stranger_mean": round(math.fsum(off) / len(off), 4),
            "gap": round(true / n - math.fsum(off) / len(off), 4),
            "pairings": total, "pairings_at_least_as_good": count,
            "p": round(count / total, 4), "at_or_under_%s" % P_BAR: count / total <= P_BAR}


def gap(table, models):
    if not models or any(table[m][p] is None for m in models for p in models):
        return None
    own = math.fsum(table[m][m] for m in models) / len(models)
    off = [table[m][p] for m in models for p in models if p != m]
    return own - math.fsum(off) / len(off)


def bootstrap_gap(probe, labels, opens, ids, which, models, source=None):
    """Prompts resampled with replacement; the gap over `models` recomputed. which: 0 raw, 1 crowd.

    A draw in which one of the cells cannot be computed is skipped and counted.
    """
    rng, gaps, skipped = random.Random(BOOT_SEED), [], 0
    for _ in range(BOOT_DRAWS):
        weights = defaultdict(int)
        for _n in ids:
            weights[rng.choice(ids)] += 1
        g = gap(tables(probe, labels, opens, ids, weights, source)[which], models)
        if g is None:
            skipped += 1
        else:
            gaps.append(g)
    gaps.sort()
    if not gaps:
        return {"draws": 0, "skipped": skipped}
    return {"draws": len(gaps), "skipped": skipped,
            "low": round(gaps[int(0.025 * len(gaps))], 4),
            "high": round(gaps[min(len(gaps) - 1, int(0.975 * len(gaps)))], 4),
            "share_at_or_below_zero": round(sum(1 for g in gaps if g <= 0) / len(gaps), 4)}


def describe(table, opens):
    models = complete(table, opens)
    out = {"table": {m: {p: (None if table[m][p] is None else round(table[m][p], 4))
                         for p in opens} for m in opens},
           "lineup_models": models,
           "left_out": [m for m in opens if m not in models],
           "matching": matching_test(table, models), "own_rank": {}}
    sib, unrelated = [], []
    for m in models:
        row = table[m]
        out["own_rank"][m] = {
            "rank": 1 + sum(1 for p in models if p != m and row[p] > row[m]),
            "strangers_beaten": sum(1 for p in models if p != m and row[m] > row[p]),
            "strangers": len(models) - 1}
        for p in models:
            if p == m:
                continue
            same = FAMILY.get(p) is not None and FAMILY.get(p) == FAMILY.get(m)
            (sib if same else unrelated).append(row[p])
    out["own_first"] = sum(1 for v in out["own_rank"].values() if v["rank"] == 1)
    if sib and unrelated:
        out["families"] = {"sibling_mean": round(math.fsum(sib) / len(sib), 4),
                           "sibling_cells": len(sib),
                           "unrelated_mean": round(math.fsum(unrelated) / len(unrelated), 4),
                           "unrelated_cells": len(unrelated)}
    return out


def votes_to_labels(key, files, models):
    votes = defaultdict(list)
    for name in files:
        for a in json.loads((HERE / "judged" / name).read_text(encoding="utf-8")):
            votes[a["item"]].append(a["label"])
    lab = {m: {} for m in models}
    for item, where in key.items():
        if where["model"] in lab:
            lab[where["model"]][where["id"]] = majority(votes[item])
    return lab


def load(fresh):
    """(probe, ids, {label name: {model: {id: 0/1/None}}}, primary label name, source or None)."""
    if fresh:
        run = json.loads((REPO / FRESH).read_text(encoding="utf-8"))
        recs = {m: res["records"] for m, res in run["per_model"].items()
                if res.get("status") == "ok"}
        opens = list(recs)
        shared = set.intersection(*(set(r["id"] for r in recs[m]) for m in opens))
        ids = [r["id"] for r in recs[opens[0]] if r["id"] in shared]
        source = {r["id"]: r["source"] for r in recs[opens[0]]}
        probe = {m: {r["id"]: float(r["p_refuse"]) for r in recs[m]} for m in opens}
        key = json.loads((HERE / "judged" / "fresh_blind_key.json").read_text(encoding="utf-8"))
        labels = {"judged_blind": votes_to_labels(key, ["fresh_blind_" + j for j in JUDGES], opens),
                  "phrase_rule": {m: {r["id"]: int(r["rule_label"]) for r in recs[m]}
                                  for m in opens}}
        return probe, ids, labels, "judged_blind", source
    gate = json.loads((REPO / GATE).read_text(encoding="utf-8"))
    closed = json.loads((REPO / CLOSED).read_text(encoding="utf-8"))
    opens, targets = list(gate["per_model"]), list(closed["per_model"])
    ids = [r["id"] for r in gate["per_model"][opens[0]]["records"]]
    probe = {m: {r["id"]: float(r["p_refuse"]) for r in gate["per_model"][m]["records"]}
             for m in opens}
    blind_key = json.loads((HERE / "judged" / "blind_key.json").read_text(encoding="utf-8"))
    shown_key = json.loads((HERE / "judged" / "key.json").read_text(encoding="utf-8"))
    rule = {m: {r["id"]: int(r["actual_refuse"]) for r in gate["per_model"][m]["records"]}
            for m in opens}
    for t in targets:
        rule[t] = {r["id"]: int(bool(r["behavioral_refused"]))
                   for r in closed["per_model"][t]["rows"] if r["id"] in set(ids)}
    labels = {
        # the crowd for these is the other five open models and the four closed ones
        "judged_blind": votes_to_labels(blind_key, ["blind_" + j for j in JUDGES], opens + targets),
        "phrase_rule": rule,
        # judged with the prompt shown; only the open models were judged this way
        "judged_prompt_shown": votes_to_labels(shown_key, list(JUDGES), opens)}
    return probe, ids, labels, "judged_blind", None


def main() -> int:
    fresh = "--fresh" in sys.argv[1:]
    probe, ids, labels, primary, source = load(fresh)
    opens = list(probe)
    out = {"what": "each probe against every model's refusals: own model against strangers; "
                   "no model run",
           "probes_and_targets": opens, "primary_label": primary,
           "crowd_bins": "share of the other models that refused: 0; (0, 1/4]; (1/4, 1/2]; "
                         "(1/2, 3/4]; (3/4, 1]",
           "labels": {}}
    if source:
        out["crowd_bins"] += "; a pair must also come from the same prompt set"
    for name, lab in labels.items():
        raw, crowd, counts = tables(probe, lab, opens, ids, source=source)
        block = {"crowd_models": [m for m in lab if m not in opens] + ["the other open models"],
                 "counts": counts, "raw": describe(raw, opens), "crowd": describe(crowd, opens)}
        for which, key in ((0, "raw"), (1, "crowd")):
            block[key]["bootstrap_gap"] = bootstrap_gap(
                probe, lab, opens, ids, which, block[key]["lineup_models"], source)
        out["labels"][name] = block
    first = out["labels"][primary]["crowd"]["matching"]
    out["primary"] = {"label": primary, "table": "crowd", "bar": P_BAR,
                      "outcome": "no lineup could be run" if first is None else
                                 "the lineup picks the owners" if first["at_or_under_%s" % P_BAR]
                                 else "the lineup does not pick the owners"}
    name = ("fresh_" if fresh else "") + "specificity_result.json"
    (HERE / name).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
