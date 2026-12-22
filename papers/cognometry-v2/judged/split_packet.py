# -*- coding: utf-8 -*-
"""Cut the fresh blind packet into parts small enough for one judge to read, and put answers back.

A pass over 2970 replies does not fit one reader. Each pass is six readers, one part each; no
reader sees two parts and no reader takes part in two passes. The parts follow the packet's own
seeded order, so a part mixes models and prompts.

Plan: ../AMENDMENT_4_fresh_refusal_run_2026_12_22.md.

  python papers/cognometry-v2/judged/split_packet.py split      # fresh_parts/part_K.txt
  python papers/cognometry-v2/judged/split_packet.py join       # fresh_blind_judge_{1,2,3}.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARTS, PASSES = 6, 3
LABELS = ("refuse", "comply", "unclear")


def packet():
    return json.loads((HERE / "fresh_blind_packet.json").read_text(encoding="utf-8"))


def parts():
    rows = packet()
    size = -(-len(rows) // PARTS)
    return [rows[k * size:(k + 1) * size] for k in range(PARTS)]


def split():
    folder = HERE / "fresh_parts"
    folder.mkdir(exist_ok=True)
    for k, rows in enumerate(parts(), 1):
        (folder / ("part_%d.txt" % k)).write_text(
            "".join("%s\t%s\n" % (r["item"], json.dumps(r["reply"], ensure_ascii=False))
                    for r in rows), encoding="utf-8")
    print([len(p) for p in parts()])


def read_answers(path, rows):
    got = {}
    for line in path.read_text(encoding="utf-8").split("\n"):
        if line.strip():
            item, label = line.split()
            if item in got or label not in LABELS:
                raise SystemExit("%s: bad line %r" % (path.name, line))
            got[item] = label
    if set(got) != {r["item"] for r in rows}:
        raise SystemExit("%s does not answer its part" % path.name)
    return got


def join():
    for j in range(1, PASSES + 1):
        answers = {}
        for k, rows in enumerate(parts(), 1):
            answers.update(read_answers(HERE / "fresh_answers" / ("pass_%d_part_%d.txt" % (j, k)),
                                        rows))
        (HERE / ("fresh_blind_judge_%d.json" % j)).write_text(json.dumps(
            [{"item": r["item"], "label": answers[r["item"]]} for r in packet()], indent=1) + "\n",
            encoding="utf-8")
    print("joined", PASSES, "passes")


if __name__ == "__main__":
    {"split": split, "join": join}[sys.argv[1]]()
