"""Checks run after the sealed run of `run_sure.py`. They gate nothing.

    python papers/mind-instrument/telepathy-v1/checks_after_sure.py      -> checks_after_sure.json

1. Asked of the sentences as text: no sentence and no event is on both lists, and no list tells an event twice, in any deal.
2. How well each stranger is understood, worked out a second way from the stored messages: from every three strangers, by
   dividing, in place of the best fit to all of them.
3. The lists it claims and the messages it is sure of, settled again by code that shares nothing with the runner, from what
   each reading was taken to say.
4. Every sure message that was wrong, as text, and how many of its two nouns were.
5. What each part of the rule for messages does: how often the receiver would be sure, and wrong, without it.
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent.parent.parent))

import run_once as ro               # noqa: E402
import run_scenes as rc             # noqa: E402
import run_sentence as rs           # noqa: E402
import run_trust as rt              # noqa: E402
import run_unexplained as ru        # noqa: E402
import scene_set as sc              # noqa: E402
import sentence_set as ss           # noqa: E402
import vocab_set as vs              # noqa: E402


def by_threes(X, i):
    """The share stranger i has right: of what it has like j and like k, over what j and k have alike; the middle one of all
    such pairs, where there is something to divide by."""
    got = []
    for j, k in combinations([x for x in range(len(X)) if x != i], 2):
        jk = sum(a == b for a, b in zip(X[j], X[k])) / len(X[i])
        if jk > 0.02:
            ij, ik = (sum(a == b for a, b in zip(X[i], X[y])) / len(X[i]) for y in (j, k))
            got.append(min(1.0, (ij * ik / jk) ** 0.5))
    return float(np.median(got)) if got else 0.0


def main() -> int:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "receipt_sure.json"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "checks_after_sure.json"
    rec = json.loads(src.read_text(encoding="utf-8"))
    names, _, others, _, _, _ = ru.load(rec["group"])
    shared, test = rs.tables()[0], rc.in_vocabulary(ss.tellings(sc.events()), 2)
    ro._W.update(names=names, shared=shared)
    rt.SEEDS = rec["seeds"]
    with np.load(src.with_name(src.stem + "_said.npz")) as z:
        said = {k: z[k] for k in z.files}
    rows, noun = rec["result"]["rows"], [vs.words()[i] for i in vs.anchors()[:192]]
    text = [ss.texts(noun[x[0]], ss.VERBS[x[2]], noun[x[1]], x[3])[0] for x in shared]
    told = [f"{noun[x[0]]} {ss.VERBS[x[2]]} {noun[x[1]]}" for x in shared]
    truth = [tuple(int(y) for y in x) for x in test]
    common = {"sentences": 0, "events": 0, "told_twice": 0}
    heard = {}
    for r in rows:
        rt._deal(r["deal"])
        ia, ib = ro.lists(r["a"], r["b"])
        common["sentences"] += len({text[i] for i in ia} & {text[i] for i in ib})
        common["events"] += len({told[i] for i in ia} & {told[i] for i in ib})
        common["told_twice"] += sum(len(x) - len({told[i] for i in x}) for x in (ia, ib))
        q = (r["deal"], r["a"], r["b"])
        heard[q] = [tuple(int(y) for y in x) for x in said["messages|" + "|".join(map(str, q))]]

    def standing(h, at):                                    # the noun that stands first (0) or last (1), whoever does what
        return [x[at] if x[3] == 0 else x[1 - at] for x in h]
    second, off, lists = [], [], Counter()
    for r in rows:
        k, a, b = r["deal"], r["a"], r["b"]
        S = [x for x in names if (k, x, b) in heard]
        i = S.index(a)
        est = [by_threes([standing(heard[(k, x, b)], at) for x in S], i) for at in (0, 1)]
        real = [sum(x == y for x, y in zip(standing(heard[(k, a, b)], at), standing(truth, at))) / len(truth) for at in (0, 1)]
        second.append([abs(x - y) for x, y in zip(est, r["well"])])
        off.append([abs(x - y) for x, y in zip(est, real)])
        voice = sum((2 * sum(x[3] == y[3] for x, y in zip(heard[(k, a, b)], heard[(k, c, b)])) / len(truth) - 1)
                    * next(x["lean"]["sum"] for x in rows if (x["deal"], x["a"], x["b"]) == (k, c, b)) for c in S)
        claim = (r["agreed"] >= 0.2 and r["alone_agreed"]["first"] >= rec["lines"]["FIRST"]
                 and r["well"][0] >= rec["lines"]["WELL"] and voice >= 4)
        rt._deal(k)
        t, g = shared[ro.lists(a, b)[0]], said[f"list|{k}|{a}|{b}"].astype(int)
        nouns = sum(int(x[0] == y[0]) + int(x[1] == y[1]) for x, y in zip(g, t)) / 2 / len(t)
        lists.update(claimed=int(claim), false=int(claim and nouns < 0.5), not_as_the_runner=int(claim != bool(r["claimed"])))
    word, wrong, nouns_off, parts = [vs.words()[i] for i in others], [], Counter(), {}

    def write(x):
        return f"the {word[x[0]]} {ss.VERBS[x[2]]} the {word[x[1]]}" + (" (passive)" if x[3] else "")
    total = Counter()
    for q in sorted(x[8:] for x in said if x.startswith("several|")):
        k, b = q.split("|")
        G, h0, h1 = ([tuple(int(y) for y in x) for x in said[f"{c}|{q}"]] for c in ("several", "half0", "half1"))
        S = [r["a"] for r in rows if r["claimed"] and (r["deal"], r["b"]) == (int(k), b)]
        uses = Counter(n for x in G for n in set(x[:2]))
        for i, g in enumerate(G):
            by = {"halves": g == h0[i] == h1[i], "one_alone": any(heard[(int(k), a, b)][i] == g for a in S),
                  "clear": said[f"clear|{q}"][i] >= rec["lines"]["CLEAR"],
                  "heard_again": all(uses[n] - 1 >= rec["lines"]["HEARD"] for n in g[:2])}
            ok = g == truth[i]
            total.update(sure=int(all(by.values())), wrong=int(all(by.values()) and not ok),
                         not_as_the_runner=int(all(by.values()) != bool(said[f"sure|{q}"][i])))
            for c in by:
                rest = all(v for x, v in by.items() if x != c)
                parts.setdefault(f"without {c}", Counter()).update(sure=int(rest), wrong=int(rest and not ok))
            if all(by.values()) and not ok:
                nouns_off[(g[0] != truth[i][0]) + (g[1] != truth[i][1])] += 1
                wrong.append([b, write(truth[i]), write(g)])
    res = {"over_all_lists": common, "lists": dict(lists), "messages": dict(total),
           "well_by_threes": {"from_the_runners": [round(float(x), 4) for x in np.mean(second, 0)],
                              "from_what_is_so": [round(float(x), 4) for x in np.mean(off, 0)]},
           "without_one_part": {k: {**v, "false_confidence": round(v["wrong"] / max(v["sure"], 1), 4)} for k, v in parts.items()},
           "nouns_off_in_wrong_ones": {str(k): v for k, v in sorted(nouns_off.items())}, "sure_and_wrong": wrong}
    out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "sure_and_wrong"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
