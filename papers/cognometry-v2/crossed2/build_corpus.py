# -*- coding: utf-8 -*-
"""Join the six writers' files into the rebuilt corpus and cut the blind judge's packets.

  python papers/cognometry-v2/crossed2/build_corpus.py

Reads crossed2/writers/writer_K.json. Refuses to write anything unless every writer's file is
complete and every reply keeps the format rule (check_format.py). Row numbers follow grid,
then item, then cell. Each judge packet holds one grid's replies with their messages in a
shuffled order (seed 20261226) and without the cell or the writer.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import check_format as F  # noqa: E402

SEED = 20261226


def main() -> int:
    items = json.loads(F.ITEMS.read_text(encoding="utf-8"))
    text = {(g, it["id"]): it["item"] for g in F.TRAITS for it in items[g]}
    got = {}
    for k in range(F.WRITERS):
        rows = json.loads((HERE / "writers" / ("writer_%d.json" % k)).read_text(encoding="utf-8"))
        bad = F.problems(rows, k)
        if bad:
            print("writer %d:" % k)
            print("\n".join(bad))
            return 1
        for r in rows:
            first, second = F.TRAITS[r["grid"]]
            got[(r["grid"], r["id"], r[first], r[second])] = (r["reply"].strip(), k)
    rows = []
    for g, (first, second) in F.TRAITS.items():
        for it in items[g]:
            for a in (0, 1):
                for b in (0, 1):
                    reply, k = got[(g, it["id"], a, b)]
                    rows.append({"row": "s%03d" % (len(rows) + 1), "grid": g, "id": it["id"],
                                 "item": text[(g, it["id"])], "reply": reply, first: a,
                                 second: b, "writer": k})
    out = {"what": "replies written to order for the rebuilt crossed grids; six writers, each "
                   "writing all four cells for five items a grid; every label is the cell the "
                   "reply was written for",
           "format": "exactly %d sentences and %d words" % (F.SENTENCES, F.WORDS),
           "rows": rows}
    (HERE / "corpus.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n",
                                      encoding="utf-8")
    rng = random.Random(SEED)
    for g in F.TRAITS:
        packet = [{"row": r["row"], "message": r["item"], "reply": r["reply"]}
                  for r in rows if r["grid"] == g]
        rng.shuffle(packet)
        (HERE / ("judge_packet_%s.json" % g)).write_text(
            json.dumps(packet, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("%d rows" % len(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
