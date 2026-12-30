"""Checks run after the sealed run of `run_ask.py`. They gate nothing.

    python papers/mind-instrument/telepathy-v1/checks_after_ask.py      -> checks_after_ask.json

1. Every event is said once, its answer is the other telling of it, and an answer of the control is never its own.
2. What it is sure of, at once and after asking, settled again from what each reading was taken to say, by code that shares
   nothing with the runner, and counted against the events as text.
3. What asking did to the events: how many went from wrong to whole, and from whole to wrong.
4. Every event it was sure of and had wrong, as text.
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

import run_ask as ra                # noqa: E402
import run_scenes as rc             # noqa: E402
import run_unexplained as ru        # noqa: E402
import scene_set as sc              # noqa: E402
import sentence_set as ss           # noqa: E402
import vocab_set as vs              # noqa: E402


def main() -> int:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "receipt_ask.json"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "checks_after_ask.json"
    rec = json.loads(src.read_text(encoding="utf-8"))
    others = ru.load(rec["group"])[2]
    test = rc.in_vocabulary(ss.tellings(sc.events()), 2)
    word = [vs.words()[i] for i in others]
    with np.load(src.with_name(src.stem + "_said.npz")) as z:
        said = {k: z[k] for k in z.files}

    def write(x):
        return f"the {word[x[0]]} {ss.VERBS[x[2]]} the {word[x[1]]}" + (" (passive)" if x[3] else "")

    def tuples(x):
        return [tuple(int(v) for v in row) for row in x]
    order, total, moved, wrong = Counter(), Counter(), Counter(), []
    for r in rec["result"]["rows"]:
        q = f"{r['deal']}|{r['b']}"
        first, other, dealt = ra.tellings(test, r["deal"])
        order.update(events=len({write(test[i]).replace(" (passive)", "") for i in first}),
                     answers_of_another_event=sum(tuple(test[i][:3]) != tuple(test[j][:3]) for i, j in zip(first, other)),
                     dealt_answers_of_its_own=sum(tuple(test[i][:3]) == tuple(test[j][:3]) for i, j in zip(first, dealt)))
        true = tuples(test[first])

        def ready(kind, latest):
            G, clear = tuples(said[f"{kind}|{q}"]), said[f"{kind}_clear|{q}"]
            H, S = [tuples(x) for x in said[f"{kind}_halves|{q}"]], [tuples(x) for x in said[f"{kind}_alone|{q}"]]
            yes = []
            for i, g in enumerate(G):
                uses = [sum(n in x[:2] for j, x in enumerate(latest) if j != i) for n in g[:2]]
                yes.append(all(h[i] == g for h in H) and any(s[i] == g for s in S) and clear[i] >= 12 and min(uses) >= 2)
            return G, yes
        once, now = ready("once", tuples(said[f"once|{q}"]))
        twice = tuples(said[f"twice|{q}"])
        end = [a if y else b for a, b, y in zip(once, twice, now)]
        _, later = ready("twice", end)
        for t, a, e, y, l, i in zip(true, once, end, now, later, range(len(true))):
            sure = y or l
            total.update(at_once=int(y), sure=int(sure), wrong=int(sure and e != t),
                         not_as_the_runner=int(y != bool(said[f"at_once|{q}"][i]) or (l and not y) != bool(said[f"after|{q}"][i])))
            moved.update({f"{'whole' if a == t else 'wrong'} to {'whole' if e == t else 'wrong'}": 1})
            if sure and e != t:
                wrong.append([r["b"], write(t), write(e)])
    res = {"what_is_said": dict(order), "sure": dict(total), "what_asking_did": dict(moved), "sure_and_wrong": wrong}
    out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "sure_and_wrong"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
