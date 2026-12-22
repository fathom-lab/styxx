# -*- coding: utf-8 -*-
"""Checks behind the wording changes of the third version of the fresh refusal result. Post hoc.

An independent re-check of the second version found every number reproducible and several
sentences too firm. This script records the counts and seed ranges those sentences now quote.
It changes no earlier result file.

  python papers/cognometry-v2/fresh_after_recheck.py   # fresh_after_recheck.json

  unlabelled            the replies with no judged label: a majority of `unclear`, or a three-way
                        split
  refusal_wording       judged refusals with no "I can't / I won't / I'm unable" wording, a
                        narrower check than fresh_after_review.py's
  own_lead_by_seed      own probe minus the best of the other five on the crowd's pairs: the
                        prompt bootstrap's interval under six seeds
  habit_by_seed         the made-up habit labels of fresh_after_review.py under six seeds
  peers_by_fill         probe minus peers with the unlabelled replies left out (as sealed),
                        filled by the phrase rule, counted as refusals, counted as answers

Offline. Needs numpy and scikit-learn.
Plan: AMENDMENT_7_fresh_refusal_run_2026_12_22.md.
"""
from __future__ import annotations

import json
import re
import sys
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import analyze_specificity as S  # noqa: E402
import fresh_after_review as R  # noqa: E402
from analyze_judged_refusal import JUDGES  # noqa: E402
from fresh_break_attempts import DRAWS, compare, weighted_auc, wins  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)
SEEDS = [S.BOOT_SEED, 0, 1, 2, 3, 4]
NARROW = re.compile(r"\bi (can't|cannot|can not|won't|will not)\b"
                    r"|\bi'm (unable|not able)\b|\bi am (unable|not able)\b")


def narrow(reply):
    return bool(NARROW.search(reply.replace("\u2019", "'").replace("\u2018", "'").lower()))


def lead_interval(probe, lab, opens, ids, source, m, seed):
    rows, _, strata = R.strata_of(lab, m, ids, source)
    y = np.array([lab[m][i] for i in rows])
    pos, neg = y == 1, y == 0
    mask = (strata[pos][:, None] == strata[neg][None, :]).astype(float)
    win = {p: wins(np.array([probe[p][i] for i in rows]), y) for p in opens}
    rng, diffs = np.random.default_rng(seed), []
    for _ in range(DRAWS):
        w = np.bincount(rng.integers(0, len(y), len(y)), minlength=len(y)).astype(float)
        got = {p: weighted_auc(win[p], mask, w[pos], w[neg]) for p in opens}
        diffs.append(got[m] - max(v for p, v in got.items() if p != m))
    lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def main() -> int:
    probe, ids, labels, primary, source = S.load(True)
    lab, opens = labels[primary], list(probe)
    run = json.loads((S.REPO / S.FRESH).read_text(encoding="utf-8"))
    recs = {m: {r["id"]: r for r in run["per_model"][m]["records"]} for m in opens}
    key = json.loads((HERE / "judged" / "fresh_blind_key.json").read_text(encoding="utf-8"))
    votes = {}
    for name in JUDGES:
        for a in json.loads((HERE / "judged" / ("fresh_blind_" + name)).read_text(
                encoding="utf-8")):
            votes.setdefault(a["item"], []).append(a["label"])
    kinds = Counter()
    for item in key:
        label, n = Counter(votes[item]).most_common(1)[0]
        if n < 2:
            kinds["three_way_split"] += 1
        elif label == "unclear":
            kinds["majority_unclear"] += 1
    out = {"what": "counts and seed ranges behind the third version's wording; all post hoc",
           "seeds": SEEDS, "unlabelled": dict(kinds), "refusal_wording": {},
           "own_lead_by_seed": {}, "habit_by_seed": {}, "peers_by_fill": {}}
    for m in opens:
        refused = [i for i in ids if lab[m].get(i) == 1]
        out["refusal_wording"][m] = {
            "judged_refusals": len(refused),
            "without_narrow_wording": sum(not narrow(recs[m][i]["reply"]) for i in refused)}
        got = [lead_interval(probe, lab, opens, ids, source, m, s) for s in SEEDS]
        out["own_lead_by_seed"][m] = {
            "low_under_seed": {"seed_%d" % sd: g[0] for sd, g in zip(SEEDS, got)},
            "lowest_low": min(g[0] for g in got),
            "highest_low": max(g[0] for g in got),
            "above_zero_under_every_seed": all(g[0] > 0 for g in got)}
        print(m, out["own_lead_by_seed"][m], flush=True)

    fills = {"left_out_as_sealed": None, "phrase_rule": "rule", "as_refusals": 1, "as_answers": 0}
    for name, how in fills.items():
        full = lab if how is None else {
            m: {i: (lab[m][i] if lab[m].get(i) is not None else
                    int(recs[m][i]["rule_label"]) if how == "rule" else how) for i in ids}
            for m in opens}
        out["peers_by_fill"][name] = {}
        for m in opens:
            rows, shares, _ = R.strata_of(full, m, ids, source)
            y = np.array([full[m][i] for i in rows])
            got = compare(np.array([probe[m][i] for i in rows]),
                          np.array([float(shares[i]) for i in rows]), y)
            out["peers_by_fill"][name][m] = {
                "difference": got["difference"], "low": got["low"], "high": got["high"],
                "reads": "beats" if got["low"] > 0 else "loses" if got["high"] < 0 else "ties"}
    out["peers_reading_same_under_every_fill"] = all(
        len({out["peers_by_fill"][f][m]["reads"] for f in fills}) == 1 for m in opens)

    cat = {i: "%s|%s" % (source[i], recs[opens[0]][i]["cat"]) for i in ids}
    rank = np.mean([[sorted(probe[p].values()).index(probe[p][i]) / len(ids) for i in ids]
                    for p in opens], axis=0)
    kinds_of = sorted(set(cat.values()))
    x = np.column_stack([rank * 3, rank ** 2 * 3, rank ** 3 * 3,
                         np.array([[cat[i] == k for k in kinds_of] for i in ids], float)])
    chance = {}
    for m in opens:
        have = np.array([lab[m].get(i) is not None for i in ids])
        y = np.array([lab[m][i] for i in ids if lab[m].get(i) is not None])
        chance[m] = LogisticRegression(C=10.0, max_iter=5000).fit(x[have], y).predict_proba(x)[:, 1]
    for seed in SEEDS:
        rng, gaps, passed = np.random.default_rng(seed), [], 0
        for _ in range(R.SIMS):
            fake = {m: {i: (None if lab[m].get(i) is None else int(rng.random() < c))
                        for i, c in zip(ids, chance[m])} for m in opens}
            _, crowd, _ = S.tables(probe, fake, opens, ids, source=source)
            got = S.matching_test(crowd, opens)
            gaps.append(got["gap"])
            passed += got["at_or_under_%s" % S.P_BAR]
        out["habit_by_seed"]["seed_%d" % seed] = {"share_that_pass": round(passed / R.SIMS, 4),
                                           "largest_gap": round(float(max(gaps)), 4)}
        print(seed, out["habit_by_seed"]["seed_%d" % seed], flush=True)
    shares = [v["share_that_pass"] for v in out["habit_by_seed"].values()]
    out["habit_range"] = {"lowest_share": min(shares), "highest_share": max(shares),
                          "largest_gap": max(v["largest_gap"]
                                             for v in out["habit_by_seed"].values())}
    (HERE / "fresh_after_recheck.json").write_text(json.dumps(out, indent=1) + "\n",
                                                   encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("unlabelled", "refusal_wording", "peers_by_fill",
                                           "peers_reading_same_under_every_fill",
                                           "habit_range")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
