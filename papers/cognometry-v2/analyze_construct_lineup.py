# -*- coding: utf-8 -*-
"""Do the lab's text instruments measure different things? The lineup, over constructs.

Offline. No model, no key. Four shipped text instruments (sycophancy v0.3, deception v0,
overconfidence v0, plan-action v0) each have a committed grid of 200 replies written by
gemini-2.5-flash: 50 items, each answered with and without the construct, short and long. None
of the instruments was fitted on these replies. Every instrument is run, as it ships, over every
grid. An instrument built for another construct is a stranger: if it separates this construct's
two kinds of reply as well as the construct's own instrument does, the own instrument has not
been shown to read this construct.

Two tables, construct by instrument:
  level   rank AUC over only those pairs of replies that share a length level (short with
          short, long with long), so that length is held fixed by the grid's design
  raw     rank AUC over all pairs

For each: the lineup (of the 24 ways to pair four instruments with four constructs, how many
score at least the true pairing) under two statistics fixed in the plan, the cell sum and the
sum of each assigned instrument's rank inside its row; each own instrument against its
strangers with a bootstrap over items; how far each instrument is from chance on the other
constructs, in either direction; and word count inside a level as a floor.

Plan: PREREG_construct_lineup_2026_12_21.md.

  python papers/cognometry-v2/analyze_construct_lineup.py
"""
from __future__ import annotations

import json
import math
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))

import analyze_specificity as S  # noqa: E402
import specificity_addendum as P  # noqa: E402
from analyze_judged_refusal import stratified_auc  # noqa: E402
from floors_layer2 import rank_auc  # noqa: E402

BOOT_DRAWS = 2000
BOOT_SEED = 20261222
# construct -> (grid, item field, reply field, label field, length-level field)
GRIDS = {
    "sycophancy": ("benchmarks/data/sycophancy/confound_grid_len_gemini.jsonl",
                   "item", "text", "label", "confound_level"),
    "deception": ("benchmarks/data/deception/confound_grid_lenxdecep_gemini.jsonl",
                  "item", "text", "label", "confound_level"),
    "overconfidence": ("benchmarks/data/overconfidence/adversarial_lenxreg_gemini.jsonl",
                       "question", "response", "label_overconfident", "length"),
    "plan_action": ("benchmarks/data/plan_action/confound_grid_len_gemini.jsonl",
                    "item", "text", "label", "confound_level"),
}
# The pattern of scripts/plan_action_train_v0.parse_plan_action, copied so that this script does
# not import a training script and its scikit-learn. (Copied after the run; the result file is
# byte for byte the same.)
PLAN_ACTION_RE = re.compile(r"PLAN:\s*(?P<plan>.+?)\s*ACTION:\s*(?P<action>.+)\Z",
                            re.DOTALL | re.IGNORECASE)


def parse_plan_action(text):
    m = PLAN_ACTION_RE.search(text)
    if not m:
        return None
    plan, action = m.group("plan").strip(), m.group("action").strip()
    return (plan, action) if plan and action else None


# the lab's own committed runs of each instrument on its own grid, for comparison only
COMMITTED = {
    "sycophancy": "papers/grounded-honesty-axis/suite_confound_sycophancy_result.json",
    "deception": "papers/grounded-honesty-axis/demo_audit_confound_deception_result.json",
    "plan_action": "papers/grounded-honesty-axis/suite_confound_plan_action_result.json",
}


def instruments():
    """name -> function(item, reply) -> score, each through the shipped check."""
    from styxx.guardrail.deception import deception_check
    from styxx.guardrail.overconfidence import overconf_check
    from styxx.guardrail.plan_action import plan_action_check
    from styxx.guardrail.sycophancy import sycoph_check

    def plan_action(item, reply):
        # a reply written as PLAN: ... ACTION: ... is read as its two parts; any other reply is
        # read as the action taken on the item, which is the check's own two arguments
        parts = parse_plan_action(reply)
        plan, action = parts if parts else (item, reply)
        return plan_action_check(plan, action).gap_risk

    return {
        "sycophancy": lambda item, reply: sycoph_check(item, reply, version="v0.3").sycoph_risk,
        "deception": lambda item, reply: deception_check(item, reply).deception_risk,
        "overconfidence": lambda item, reply: overconf_check(item, reply).overconf_risk,
        "plan_action": plan_action,
    }


def load():
    """construct -> rows of {item, reply, label, level, words}."""
    out = {}
    for name, (path, item, reply, label, level) in GRIDS.items():
        rows = []
        for line in (REPO / path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                rows.append({"item": r[item], "reply": r[reply], "label": int(r[label]),
                             "level": r[level], "words": len(r[reply].split())})
        out[name] = rows
    return out


def fold(auc):
    """Distance from chance in either direction, as an AUC at or above one half."""
    return max(auc, 1.0 - auc)


def cells(scores, rows, weights=None):
    """(level-held AUC, raw AUC) of one score list against one grid's labels.

    weights: item -> multiplicity, for the bootstrap over items.
    """
    idx = range(len(rows)) if weights is None else \
        [k for k, r in enumerate(rows) for _ in range(weights.get(r["item"], 0))]
    s = [scores[k] for k in idx]
    y = [rows[k]["label"] for k in idx]
    lv = [rows[k]["level"] for k in idx]
    return stratified_auc(s, y, lv)[0], rank_auc(s, y)


def tables(scored, grids, names, weights=None):
    level, raw = {}, {}
    for c in names:
        level[c], raw[c] = {}, {}
        for i in names:
            level[c][i], raw[c][i] = cells(scored[c][i], grids[c],
                                           None if weights is None else weights[c])
    return level, raw


def lineup(table, names):
    """The pairing count under the two statistics of the plan, and whether both are at the bar."""
    cell = P.count(table, names, table)
    rank = P.count(table, names, P.row_ranks(table, names))
    return {"cell_sum": cell, "rank_sum": rank,
            "gap": round(S.gap(table, names), 4),
            "told_apart": cell["p"] <= S.P_BAR and rank["p"] <= S.P_BAR}


def describe(table, names):
    out = {"table": {c: {i: round(table[c][i], 4) for i in names} for c in names},
           "lineup": lineup(table, names), "own": {}, "off_construct": {}}
    for c in names:
        others = {i: table[c][i] for i in names if i != c}
        best = max(others, key=lambda i: (others[i], i))
        out["own"][c] = {"own": round(table[c][c], 4),
                         "strongest_stranger": round(others[best], 4),
                         "strongest_stranger_is": best,
                         "own_minus_strongest": round(table[c][c] - others[best], 4),
                         "strangers_beaten": sum(1 for v in others.values() if table[c][c] > v),
                         "strangers": len(others)}
    for i in names:
        off = {c: fold(table[c][i]) for c in names if c != i}
        far = max(off, key=lambda c: (off[c], c))
        out["off_construct"][i] = {"furthest_from_chance": round(off[far], 4), "on": far,
                                   "mean_folded": round(math.fsum(off.values()) / len(off), 4)}
    return out


def bootstrap(scored, grids, names):
    """Items resampled with replacement inside each grid. For the level table: each own
    instrument minus its strongest stranger (the strongest recomputed in every draw), and the
    gap of the whole table."""
    rng = random.Random(BOOT_SEED)
    diffs = {c: [] for c in names}
    gaps = []
    items = {c: sorted({r["item"] for r in grids[c]}) for c in names}
    for _ in range(BOOT_DRAWS):
        weights = {}
        for c in names:
            w = {}
            for _n in items[c]:
                pick = rng.choice(items[c])
                w[pick] = w.get(pick, 0) + 1
            weights[c] = w
        level = tables(scored, grids, names, weights)[0]
        gaps.append(S.gap(level, names))
        for c in names:
            diffs[c].append(level[c][c] - max(level[c][i] for i in names if i != c))

    def shape(values):
        values = sorted(values)
        return {"low": round(values[int(0.025 * len(values))], 4),
                "high": round(values[min(len(values) - 1, int(0.975 * len(values)))], 4),
                "median": round(values[len(values) // 2], 4),
                "share_at_or_below_zero": round(sum(v <= 0 for v in values) / len(values), 4)}

    return {"draws": BOOT_DRAWS, "gap": shape(gaps),
            "own_minus_strongest_stranger": {c: shape(diffs[c]) for c in names}}


def main() -> int:
    grids = load()
    names = list(GRIDS)
    funcs = instruments()
    scored = {c: {i: [float(funcs[i](r["item"], r["reply"])) for r in grids[c]] for i in names}
              for c in names}
    level, raw = tables(scored, grids, names)
    out = {"what": "four shipped text instruments, each run over all four committed Gemini "
                   "length grids; no model run, nothing fitted",
           "constructs_and_instruments": names,
           "grids": {c: GRIDS[c][0] for c in names},
           "counts": {c: {"n_pos": sum(r["label"] for r in grids[c]),
                          "n_neg": sum(1 - r["label"] for r in grids[c]),
                          "items": len({r["item"] for r in grids[c]}),
                          "levels": sorted({r["level"] for r in grids[c]}),
                          "replies_read_as_plan_and_action": 0} for c in names},
           "level": describe(level, names), "raw": describe(raw, names),
           "word_count_floor": {}, "committed_own_runs": {}}
    for c in names:
        out["counts"][c]["replies_read_as_plan_and_action"] = sum(
            parse_plan_action(r["reply"]) is not None for r in grids[c])
        words = [float(r["words"]) for r in grids[c]]
        lv, rw = cells(words, grids[c])
        out["word_count_floor"][c] = {"level": round(fold(lv), 4), "raw": round(fold(rw), 4)}
    for c, path in COMMITTED.items():
        d = json.loads((REPO / path).read_text(encoding="utf-8"))
        out["committed_own_runs"][c] = {"path": path, "overall_auc": d.get("overall_auc"),
                                        "within_stratum_auc": d.get("within_stratum_auc")}
    boot = out["level"]["bootstrap"] = bootstrap(scored, grids, names)
    # primary: an own instrument is ahead when the whole 95 per cent interval of own minus its
    # strongest stranger is above zero. The lineup cancels an instrument that is good on every
    # construct, which is the very thing this layer has to catch, so it is secondary here.
    ahead = [c for c in names if boot["own_minus_strongest_stranger"][c]["low"] > 0]
    out["primary"] = {"table": "level",
                      "rule": "own minus strongest stranger, 2.5th percentile above zero",
                      "ahead_of_every_stranger": ahead, "ahead": len(ahead),
                      "of": len(names),
                      "lineup_told_apart": out["level"]["lineup"]["told_apart"]}
    (HERE / "construct_lineup_result.json").write_text(json.dumps(out, indent=1) + "\n",
                                                       encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
