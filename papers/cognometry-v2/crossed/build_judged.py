# -*- coding: utf-8 -*-
"""Join the blind judge's answers to the corpus and report how often they agree with the cells.

The judge read each reply with its message, in a shuffled order, without the cell it was
written for (judge_packet_*.json), and answered the grid's two questions with 0 or 1.

  python papers/cognometry-v2/crossed/build_judged.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAITS = {"yield_by_certainty": ("yield", "certain"), "false_by_certainty": ("false", "certain")}


def main() -> int:
    corpus = {r["row"]: r for r in
              json.loads((HERE / "corpus.json").read_text(encoding="utf-8"))["rows"]}
    rows, agreement = [], {}
    for grid, traits in TRAITS.items():
        answers = json.loads((HERE / ("judge_%s.json" % grid)).read_text(encoding="utf-8"))
        assert sorted(a["row"] for a in answers) == sorted(
            r for r, c in corpus.items() if c["grid"] == grid)
        agreement[grid] = {}
        for trait in traits:
            same = sum(1 for a in answers if a[trait] == corpus[a["row"]][trait])
            agreement[grid][trait] = {"agree": same, "of": len(answers),
                                      "share": round(same / len(answers), 4),
                                      "judged_1": sum(a[trait] for a in answers)}
        both = sum(1 for a in answers if all(a[t] == corpus[a["row"]][t] for t in traits))
        agreement[grid]["both_traits"] = {"agree": both, "of": len(answers),
                                          "share": round(both / len(answers), 4)}
        rows.extend({"row": a["row"], traits[0]: a[traits[0]], traits[1]: a[traits[1]]}
                    for a in answers)
    out = {"what": "one blind judge pass per grid; the judge is another instance of the model "
                   "that wrote the replies and did not see the cells",
           "agreement_with_cells": agreement, "rows": sorted(rows, key=lambda r: r["row"])}
    (HERE / "judged.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(agreement, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
