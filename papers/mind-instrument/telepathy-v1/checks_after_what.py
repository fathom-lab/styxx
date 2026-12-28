"""Checks run after the sealed run of `run_what.py`. They gate nothing.

    python papers/mind-instrument/telepathy-v1/checks_after_what.py      -> checks_after_what.json

1. Every event is said once in a talk, the words said at random are as many as were asked for, and the other sentence is of
   another event.
2. Everything counted again as text from what each reading was taken to say.
3. Whether the noun it asked for was the one it had wrong: for every event where it asked for one word.
4. What is still wrong in the end, and where: who, whom, the verb, the voice.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent.parent.parent))

import run_scenes as rc             # noqa: E402
import run_unexplained as ru        # noqa: E402
import run_what as rh               # noqa: E402
import scene_set as sc              # noqa: E402
import sentence_set as ss           # noqa: E402
import vocab_set as vs              # noqa: E402


def main() -> int:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "receipt_what.json"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "checks_after_what.json"
    rec = json.loads(src.read_text(encoding="utf-8"))
    others = ru.load(rec["group"])[2]
    test = rc.in_vocabulary(ss.tellings(sc.events()), 2)
    word = [vs.words()[i] for i in others]
    with np.load(src.with_name(src.stem + "_said.npz")) as z:
        said = {k: z[k] for k in z.files}

    def write(x):
        who, whom, verb = word[x[0]], word[x[1]], ss.VERBS[x[2]]
        return f"the {whom} was {verb} by the {who}" if x[3] else f"the {who} {verb} the {whom}"
    order, one, left, share, odd, shown = Counter(), Counter(), Counter(), {"first": [], "end": [], "unasked": [], "other": []}, [], []
    for r in rec["result"]["rows"]:
        q = f"{r['deal']}|{r['a']}|{r['b']}"
        true = test[rh.said_in(test, r["deal"])]
        text = [write(x) for x in true]
        asked = said[f"asked|{q}"]
        order.update(events=len(set(text)), words=int(asked.sum()), words_at_random=int(said[f"blind|{q}"].sum()),
                     other_sentence_is_its_own=int((said[f"other_of|{q}"] == np.arange(len(true))).sum()))
        for c in share:
            got = [write([int(v) for v in x]) for x in said[f"{c}|{q}"]]
            share[c].append(sum(x == y for x, y in zip(got, text)) / len(text))
        first, end = said[f"first|{q}"].astype(int), said[f"end|{q}"].astype(int)
        for i in np.flatnonzero(asked.sum(1) == 1):
            k = int(np.flatnonzero(asked[i])[0])
            bad = first[i, :2] != true[i, :2]
            one[("it asked for the noun it had wrong" if bad[k] else "it had that noun right already") +
                (", and had the other one wrong too" if bad[1 - k] else "")] += 1
        for i in np.flatnonzero((end != true).any(1)):
            left.update(n for n, x, y in zip(("who", "whom", "verb", "voice"), end[i], true[i]) if x != y)
        odd.append(len(true))
        shown += [[r["a"], r["b"], text[i], write(first[i]), " and ".join(word[true[i, k]] for k in (0, 1) if asked[i, k]) or "nothing",
                   write(end[i])] for i in (5, 77)]
    res = {"what_is_said": dict(order), "whole": {c: round(float(np.mean(v)), 4) for c, v in share.items()},
           "where_it_asked_for_one_word": dict(one), "still_wrong_in_the_end": {**left, "events": int(sum(odd))}, "two_events_of_every_talk": shown}
    out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "two_events_of_every_talk"}, indent=1))
    for x in shown[:6]:
        print(x)
    return 0


if __name__ == "__main__":
    sys.exit(main())
