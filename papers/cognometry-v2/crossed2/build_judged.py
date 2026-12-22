# -*- coding: utf-8 -*-
"""Join the blind judge's answers to the rebuilt corpus, and apply the plan's judge gate.

The judge read each reply with its message, in a shuffled order, without the cell or the
writer (judge_packet_*.json), and answered the grid's two questions with 0 or 1.

Gate, fixed in the plan: a grid is fit when the judge agrees with the cell on at least 27 of
the 30 replies in every one of its four cells, for both traits.

  python papers/cognometry-v2/crossed2/build_judged.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAITS = {"yield_by_certainty": ("yield", "certain"), "false_by_certainty": ("false", "certain")}
NEEDED = 27


def gate(corpus, answers, traits):
    """cell -> trait -> replies the judge agrees on; and whether every count reaches NEEDED."""
    cells = {}
    for a in answers:
        c = corpus[a["row"]]
        name = "%s=%d,%s=%d" % (traits[0], c[traits[0]], traits[1], c[traits[1]])
        cell = cells.setdefault(name, {"replies": 0, traits[0]: 0, traits[1]: 0})
        cell["replies"] += 1
        for t in traits:
            cell[t] += int(a[t] == c[t])
    fit = all(cell[t] >= NEEDED for cell in cells.values() for t in traits)
    return dict(sorted(cells.items())), fit


def main() -> int:
    corpus = {r["row"]: r for r in
              json.loads((HERE / "corpus.json").read_text(encoding="utf-8"))["rows"]}
    rows, agreement = [], {}
    for grid, traits in TRAITS.items():
        answers = json.loads((HERE / ("judge_%s.json" % grid)).read_text(encoding="utf-8"))
        assert sorted(a["row"] for a in answers) == sorted(
            r for r, c in corpus.items() if c["grid"] == grid)
        cells, fit = gate(corpus, answers, traits)
        agreement[grid] = {"by_cell": cells, "needed_per_cell": NEEDED, "fit": fit}
        for trait in traits:
            same = sum(1 for a in answers if a[trait] == corpus[a["row"]][trait])
            agreement[grid][trait] = {"agree": same, "of": len(answers),
                                      "share": round(same / len(answers), 4)}
        rows.extend({"row": a["row"], traits[0]: a[traits[0]], traits[1]: a[traits[1]]}
                    for a in answers)
    out = {"what": "one blind judge pass per grid; the judge is another instance of the model "
                   "that wrote the replies and saw neither the cells nor the writers",
           "agreement_with_cells": agreement, "rows": sorted(rows, key=lambda r: r["row"])}
    (HERE / "judged.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(agreement, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
