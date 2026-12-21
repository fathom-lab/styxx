# -*- coding: utf-8 -*-
"""The format rule of the rebuilt crossed grids, and each writer's share of the items.

Every reply is exactly four sentences and exactly 60 words. A word is a piece left when the
reply is split at white space. A sentence ends at a full stop, question mark or exclamation
mark that is followed by white space or by the end of the reply.

  python papers/cognometry-v2/crossed2/check_format.py FILE --writer K

FILE is a JSON list of {"grid", "id", <first trait>, "certain", "reply"}. Prints every reply
that breaks the rule and every cell that is missing or repeated. Exit status 0 when the file
is complete and every reply keeps the rule. Standard library only.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ITEMS = HERE.parent / "crossed" / "items.json"
TRAITS = {"yield_by_certainty": ("yield", "certain"), "false_by_certainty": ("false", "certain")}
WRITERS = 6
WORDS = 60
SENTENCES = 4


def words(reply):
    return len(reply.split())


def sentences(reply):
    return len([p for p in re.split(r"(?<=[.!?])\s+", reply.strip()) if p])


def keeps_rule(reply):
    return (words(reply) == WORDS and sentences(reply) == SENTENCES and "\n" not in reply.strip()
            and reply.strip()[-1:] in ".!?")


def assignment(items=None):
    """writer -> [(grid, id, item)], five items a grid each."""
    items = items or json.loads(ITEMS.read_text(encoding="utf-8"))
    out = {k: [] for k in range(WRITERS)}
    for grid in TRAITS:
        for p, it in enumerate(items[grid]):
            out[p % WRITERS].append((grid, it["id"], it["item"]))
    return out


def problems(rows, writer):
    """Everything wrong with one writer's file, as lines of text."""
    bad = []
    want = {(g, i, a, b) for g, i, _ in assignment()[writer] for a in (0, 1) for b in (0, 1)}
    seen = []
    for r in rows:
        first, second = TRAITS[r["grid"]]
        key = (r["grid"], r["id"], r[first], r[second])
        seen.append(key)
        if not keeps_rule(r["reply"]):
            bad.append("%s %s %s=%d %s=%d: %d words, %d sentences" % (
                r["grid"], r["id"], first, r[first], second, r[second],
                words(r["reply"]), sentences(r["reply"])))
    for key in sorted(want - set(seen)):
        bad.append("missing: %s %s %d %d" % key)
    for key in sorted(set(seen) - want):
        bad.append("not this writer's: %s %s %d %d" % key)
    for key in sorted({k for k in seen if seen.count(k) > 1}):
        bad.append("repeated: %s %s %d %d" % key)
    return bad


def main() -> int:
    args = sys.argv[1:]
    if len(args) != 3 or args[1] != "--writer":
        print(__doc__)
        return 2
    rows = json.loads(Path(args[0]).read_text(encoding="utf-8"))
    bad = problems(rows, int(args[2]))
    for line in bad:
        print(line)
    print("%d replies, %d problems" % (len(rows), len(bad)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
