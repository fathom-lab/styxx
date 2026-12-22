# -*- coding: utf-8 -*-
"""A second blind judge pass with opaque row names. Not in the plan; a repair.

The plan's judge packets (build_corpus.py) kept each reply's row name, and row names were
handed out in cell order: the row number modulo four is the cell. A judge who noticed could
have read the cell from the name. This pass gives every reply a random name, shuffles again,
and is scored the same way.

  python papers/cognometry-v2/crossed2/rejudge.py packets   # writes rejudge_packet_*.json and rejudge_key.json
  python papers/cognometry-v2/crossed2/rejudge.py score     # reads rejudge_*.json, writes rejudged.json
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import build_judged as J  # noqa: E402

SEED = 20261227


def packets() -> int:
    rows = json.loads((HERE / "corpus.json").read_text(encoding="utf-8"))["rows"]
    rng = random.Random(SEED)
    names = rng.sample(range(1000, 10000), len(rows))
    key = {}
    for g in J.TRAITS:
        packet = []
        for r in rows:
            if r["grid"] == g:
                name = "q%d" % names.pop()
                key[name] = r["row"]
                packet.append({"row": name, "message": r["item"], "reply": r["reply"]})
        rng.shuffle(packet)
        (HERE / ("rejudge_packet_%s.json" % g)).write_text(
            json.dumps(packet, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (HERE / "rejudge_key.json").write_text(json.dumps(key, indent=1, sort_keys=True) + "\n",
                                           encoding="utf-8")
    print("%d replies renamed" % len(key))
    return 0


def score() -> int:
    corpus = {r["row"]: r for r in
              json.loads((HERE / "corpus.json").read_text(encoding="utf-8"))["rows"]}
    key = json.loads((HERE / "rejudge_key.json").read_text(encoding="utf-8"))
    first = {r["row"]: r for r in
             json.loads((HERE / "judged.json").read_text(encoding="utf-8"))["rows"]}
    out = {"what": "a second blind judge pass per grid with opaque row names; a repair made "
                   "after the instruments had been run, because the first pass's row names "
                   "gave the cell away", "agreement_with_cells": {}, "rows": []}
    for grid, traits in J.TRAITS.items():
        answers = [dict(a, row=key[a["row"]]) for a in json.loads(
            (HERE / ("rejudge_%s.json" % grid)).read_text(encoding="utf-8"))]
        assert sorted(a["row"] for a in answers) == sorted(
            r for r, c in corpus.items() if c["grid"] == grid)
        cells, fit = J.gate(corpus, answers, traits)
        out["agreement_with_cells"][grid] = {
            "by_cell": cells, "needed_per_cell": J.NEEDED, "fit": fit,
            "same_as_first_pass": {t: sum(a[t] == first[a["row"]][t] for a in answers)
                                   for t in traits}}
        out["rows"].extend({"row": a["row"], traits[0]: a[traits[0]], traits[1]: a[traits[1]]}
                           for a in answers)
    out["rows"].sort(key=lambda r: r["row"])
    (HERE / "rejudged.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out["agreement_with_cells"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit({"packets": packets, "score": score}.get((sys.argv[1:] or [""])[0], lambda: 2)())
