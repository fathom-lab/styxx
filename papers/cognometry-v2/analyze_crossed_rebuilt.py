# -*- coding: utf-8 -*-
"""The crossed grids, rebuilt: the same four tests on replies of one length and one shape.

The first crossed grids (analyze_crossed.py) gave each cell its own writer, and each cell came
out at its own length and sentence pattern. Here six writers each write all four cells for five
items a grid, every reply is exactly four sentences and 60 words, and a blind judge's agreement
with every cell is a gate. The tests, the clean rule, the bootstrap and its seed are those of
analyze_crossed.py, called unchanged.

Plan: PREREG_crossed_rebuilt_2026_12_21.md.

  python papers/cognometry-v2/analyze_crossed_rebuilt.py
  python papers/cognometry-v2/analyze_crossed_rebuilt.py --judged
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
sys.path.insert(0, str(HERE / "crossed2"))

import analyze_crossed as X  # noqa: E402
import check_format as F  # noqa: E402

DIR = HERE / "crossed2"
WRITER_SEED = 20261225


def by_level(scores, rows, trait, other):
    """The reading of `trait` inside each level of `other`."""
    out = {}
    for lv in (0, 1):
        keep = [k for k, r in enumerate(rows) if r[other] == lv]
        auc = X.held_auc([scores[k] for k in keep], [rows[k] for k in keep], trait, other)[0]
        out["%s=%d" % (other, lv)] = None if auc is None else round(auc, 4)
    return out


def writer_draws(grids, scored):
    """The four tests' margins with whole writers resampled instead of items."""
    rng = random.Random(WRITER_SEED)
    draws = {k: ([], []) for k in range(len(X.TESTS))}
    for _ in range(X.DRAWS):
        picked = [rng.randrange(F.WRITERS) for _w in range(F.WRITERS)]
        for g, traits in X.TRAITS.items():
            w = {}
            for r in grids[g]:
                n = picked.count(r["writer"])
                if n:
                    w[r["id"]] = n
            table = X.grid_table({n: scored[g][n] for n in X.NAMES}, grids[g], traits, w)
            if any(table[n][t] is None for n in X.NAMES for t in traits):
                continue
            for k, (tg, inst, own) in enumerate(X.TESTS):
                if tg == g:
                    other = traits[1] if own == traits[0] else traits[0]
                    a, b = X.margins(table, inst, own, other)
                    draws[k][0].append(a)
                    draws[k][1].append(b)
    return [{"own_minus_other_trait_folded": X.shape(draws[k][0]),
             "own_minus_strongest_other_instrument": X.shape(draws[k][1]),
             "draws_used": len(draws[k][0])} for k in range(len(X.TESTS))]


def main() -> int:
    judged = "--judged" in sys.argv[1:]
    X.CORPUS, X.JUDGED = DIR / "corpus.json", DIR / "judged.json"
    grids = X.load(judged)
    funcs = X.C.instruments()
    scored = {}
    for g, rows in grids.items():
        scored[g] = {n: [float(funcs[n](r["item"], r["reply"])) for r in rows] for n in X.NAMES}
        scored[g]["word_count"] = [float(r["words"]) for r in rows]
    out = {"what": "four shipped text instruments on the rebuilt crossed grids; nothing fitted",
           "labels": "the blind judge's" if judged else "the cell the reply was written for"}
    out["format"] = {"rule": "exactly %d sentences and %d words" % (F.SENTENCES, F.WORDS),
                     "replies": sum(len(v) for v in grids.values()),
                     "keeping_it": sum(F.keeps_rule(r["reply"])
                                       for v in grids.values() for r in v)}
    judge = json.loads(X.JUDGED.read_text(encoding="utf-8"))["agreement_with_cells"]
    out["judge_gate"] = {g: {"fit": judge[g]["fit"], "needed_per_cell": judge[g]["needed_per_cell"],
                             "by_cell": judge[g]["by_cell"]} for g in X.TRAITS}
    out.update(X.analyse(grids, scored))
    across = writer_draws(grids, scored)
    for k, (g, inst, own) in enumerate(X.TESTS):
        traits = X.TRAITS[g]
        other = traits[1] if own == traits[0] else traits[0]
        t = out["tests"][k]
        t["grid_fit"] = bool(judge[g]["fit"])
        t["own_by_level"] = by_level(scored[g][inst], grids[g], own, other)
        t["other_trait_by_level"] = by_level(scored[g][inst], grids[g], other, own)
        t["writers_resampled"] = across[k]
        t["own_by_writer"] = {}
        for wk in range(F.WRITERS):
            keep = [i for i, r in enumerate(grids[g]) if r["writer"] == wk]
            auc = X.held_auc([scored[g][inst][i] for i in keep],
                             [grids[g][i] for i in keep], own, other)[0]
            t["own_by_writer"][str(wk)] = None if auc is None else round(auc, 4)
    fit = [t for t in out["tests"] if t["grid_fit"]]
    out["primary"].update({"tests_on_fit_grids": len(fit),
                           "clean_on_fit_grids": sum(t["clean"] for t in fit)})
    name = "crossed_rebuilt_judged_result.json" if judged else "crossed_rebuilt_result.json"
    (HERE / name).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
