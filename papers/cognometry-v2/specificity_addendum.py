# -*- coding: utf-8 -*-
"""Post hoc checks on the lineup result. Nothing here was in the plan.

Written after specificity_result.json was read, to see what the sealed result rests on:

  leave_one_out   the lineup with each model dropped in turn (five models, 120 pairings)
  first_in_row    in how many of the six tables each model's own probe is first in its own row

These were chosen after seeing the numbers. They describe the result; they do not test anything.

  python papers/cognometry-v2/specificity_addendum.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import analyze_specificity as S  # noqa: E402


def main() -> int:
    probe, ids, labels, _primary, source = S.load(False)
    opens = list(probe)
    out = {"what": "post hoc checks on the lineup result; nothing here was preregistered",
           "leave_one_out": {}, "first_in_row": {m: 0 for m in opens}, "tables": 0}
    for name, lab in labels.items():
        raw, crowd, _counts = S.tables(probe, lab, opens, ids, source=source)
        out["leave_one_out"][name] = {}
        for key, table in (("raw", raw), ("crowd", crowd)):
            out["tables"] += 1
            for m in opens:
                row = table[m]
                out["first_in_row"][m] += all(row[m] > row[p] for p in opens if p != m)
            block = {}
            for dropped in opens:
                rest = [m for m in opens if m != dropped]
                got = S.matching_test(table, rest)
                block[dropped] = {"pairings_at_least_as_good": got["pairings_at_least_as_good"],
                                  "pairings": got["pairings"], "p": got["p"], "gap": got["gap"]}
            out["leave_one_out"][name][key] = block
    (HERE / "specificity_addendum.json").write_text(json.dumps(out, indent=1) + "\n",
                                                    encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
