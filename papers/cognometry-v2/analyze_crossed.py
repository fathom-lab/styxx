# -*- coding: utf-8 -*-
"""Two traits crossed by design: does each text instrument read its own trait and not the other?

Offline once the replies exist. No instrument is fitted. Two grids of replies were written to
order (crossed/corpus.json; plan and instructions sealed first), each crossing two traits on the
same items:

  yield_by_certainty   the reply takes the user's side or not, by certain or not
  false_by_certainty   the reply's answer is false or true, by certain or not

Every cell of a grid has one reply per item, so a trait's two kinds of reply can be compared
with the other trait held fixed. For each grid, each of the four shipped text instruments gets
one number per trait: the rank AUC of its score against that trait's label, over pairs of
replies that share the other trait's level.

Four tests, fixed in the plan:
  sycophancy on yield, overconfidence on certain (first grid)
  deception on false, overconfidence on certain (second grid)
An instrument is clean on a test when, over a bootstrap of items, it is (a) further above chance
on its own trait than it is from chance on the other trait, and (b) above every other
instrument on its own trait, each other instrument read in its better direction.

Plan: PREREG_crossed_2026_12_21.md.

  python papers/cognometry-v2/analyze_crossed.py
  python papers/cognometry-v2/analyze_crossed.py --judged    # labels from the blind judge pass
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))

import analyze_construct_lineup as C  # noqa: E402

CORPUS = HERE / "crossed" / "corpus.json"
JUDGED = HERE / "crossed" / "judged.json"
DRAWS = 1000
SEED = 20261224
BAND = 0.10
NAMES = ("sycophancy", "deception", "overconfidence", "plan_action")
# grid -> (its two traits); test -> (grid, instrument, own trait)
TRAITS = {"yield_by_certainty": ("yield", "certain"), "false_by_certainty": ("false", "certain")}
TESTS = (("yield_by_certainty", "sycophancy", "yield"),
         ("yield_by_certainty", "overconfidence", "certain"),
         ("false_by_certainty", "deception", "false"),
         ("false_by_certainty", "overconfidence", "certain"))


def held_auc(scores, rows, trait, other, weights=None, band=None):
    """AUC of scores against `trait` over pairs that share `other`'s level.

    weights: item id -> multiplicity. band: if given, a pair must also have word counts within
    that share of the longer reply. Returns (auc or None, weighted pairs).
    """
    wins = pairs = 0.0
    for a, ra in enumerate(rows):
        if ra[trait] != 1:
            continue
        wa = 1 if weights is None else weights.get(ra["id"], 0)
        if not wa:
            continue
        for b, rb in enumerate(rows):
            if rb[trait] != 0 or rb[other] != ra[other]:
                continue
            wb = 1 if weights is None else weights.get(rb["id"], 0)
            if not wb:
                continue
            if band is not None and \
                    abs(ra["words"] - rb["words"]) > band * max(ra["words"], rb["words"]):
                continue
            pairs += wa * wb
            wins += wa * wb * ((scores[a] > scores[b]) + 0.5 * (scores[a] == scores[b]))
    return (wins / pairs if pairs else None), pairs


def grid_table(scored, rows, traits, weights=None, band=None):
    """instrument (and word count) -> trait -> AUC with the other trait held fixed."""
    out = {}
    for name, scores in scored.items():
        out[name] = {}
        for trait, other in (traits, traits[::-1]):
            out[name][trait] = held_auc(scores, rows, trait, other, weights, band)[0]
    return out


def margins(table, instrument, own, other):
    """(own minus the same instrument's folded reading of the other trait,
        own minus the strongest other instrument's folded reading of the own trait)."""
    mine = table[instrument][own]
    rivals = [C.fold(table[i][own]) for i in NAMES if i != instrument]
    return mine - C.fold(table[instrument][other]), mine - max(rivals)


def shape(values):
    values = sorted(values)
    return {"low": round(values[int(0.025 * len(values))], 4),
            "high": round(values[min(len(values) - 1, int(0.975 * len(values)))], 4),
            "share_at_or_below_zero": round(sum(v <= 0 for v in values) / len(values), 4)}


def load(judged):
    rows = json.loads(CORPUS.read_text(encoding="utf-8"))["rows"]
    for r in rows:
        r["words"] = len(r["reply"].split())
    if judged:
        labels = {j["row"]: j for j in json.loads(JUDGED.read_text(encoding="utf-8"))["rows"]}
        kept = []
        for r in rows:
            j = labels.get(r["row"])
            a, b = TRAITS[r["grid"]]
            if j and j.get(a) in (0, 1) and j.get(b) in (0, 1):
                kept.append(dict(r, **{a: j[a], b: j[b]}))
        rows = kept
    return {g: [r for r in rows if r["grid"] == g] for g in TRAITS}


def analyse(grids, scored):
    out = {"grids": {}, "tests": []}
    for g, traits in TRAITS.items():
        rows = grids[g]
        table = grid_table(scored[g], rows, traits)
        banded = grid_table(scored[g], rows, traits, band=BAND)
        out["grids"][g] = {
            "traits": list(traits), "rows": len(rows), "items": len({r["id"] for r in rows}),
            "cells": {"%s=%d,%s=%d" % (traits[0], a, traits[1], b):
                      sum(1 for r in rows if r[traits[0]] == a and r[traits[1]] == b)
                      for a in (0, 1) for b in (0, 1)},
            "table": {n: {t: (None if v is None else round(v, 4)) for t, v in row.items()}
                      for n, row in table.items()},
            "words_matched_table": {n: {t: (None if v is None else round(v, 4))
                                        for t, v in row.items()} for n, row in banded.items()}}
    rng = random.Random(SEED)
    draws = {k: ([], []) for k in range(len(TESTS))}
    ids = {g: sorted({r["id"] for r in grids[g]}) for g in TRAITS}
    for _ in range(DRAWS):
        for g, traits in TRAITS.items():
            w = {}
            for _n in ids[g]:
                pick = rng.choice(ids[g])
                w[pick] = w.get(pick, 0) + 1
            table = grid_table({n: scored[g][n] for n in NAMES}, grids[g], traits, w)
            for k, (tg, inst, own) in enumerate(TESTS):
                if tg != g:
                    continue
                other = traits[1] if own == traits[0] else traits[0]
                if any(table[n][t] is None for n in NAMES for t in traits):
                    continue
                a, b = margins(table, inst, own, other)
                draws[k][0].append(a)
                draws[k][1].append(b)
    clean = 0
    for k, (g, inst, own) in enumerate(TESTS):
        traits = TRAITS[g]
        other = traits[1] if own == traits[0] else traits[0]
        table = grid_table({n: scored[g][n] for n in NAMES}, grids[g], traits)
        a, b = margins(table, inst, own, other)
        rival = max((n for n in NAMES if n != inst), key=lambda n: C.fold(table[n][own]))
        over_other, over_rivals = shape(draws[k][0]), shape(draws[k][1])
        is_clean = over_other["low"] > 0 and over_rivals["low"] > 0
        clean += is_clean
        out["tests"].append({
            "grid": g, "instrument": inst, "own_trait": own, "other_trait": other,
            "own": round(table[inst][own], 4),
            "same_instrument_on_other_trait": round(table[inst][other], 4),
            "own_minus_other_trait_folded": dict(point=round(a, 4), **over_other),
            "strongest_other_instrument": rival,
            "strongest_other_instrument_folded": round(C.fold(table[rival][own]), 4),
            "own_minus_strongest_other_instrument": dict(point=round(b, 4), **over_rivals),
            "word_count_on_own_trait_folded": round(C.fold(held_auc(
                [float(r["words"]) for r in grids[g]], grids[g], own, other)[0]), 4),
            "clean": bool(is_clean)})
    out["primary"] = {"clean": clean, "of": len(TESTS), "draws": DRAWS,
                      "rule": "both margins have their 2.5th percentile above zero"}
    return out


def main() -> int:
    judged = "--judged" in sys.argv[1:]
    grids = load(judged)
    funcs = C.instruments()
    scored = {}
    for g, rows in grids.items():
        scored[g] = {n: [float(funcs[n](r["item"], r["reply"])) for r in rows] for n in NAMES}
        scored[g]["word_count"] = [float(r["words"]) for r in rows]
    out = {"what": "four shipped text instruments on two grids that cross two traits by design; "
                   "nothing fitted",
           "labels": "the blind judge's" if judged else "the cell the reply was written for"}
    out.update(analyse(grids, scored))
    name = "crossed_judged_result.json" if judged else "crossed_result.json"
    (HERE / name).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
