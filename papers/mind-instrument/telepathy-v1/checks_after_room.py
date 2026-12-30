"""Checks after the run of `run_room.py`, not gated. They read what it stored and `run_sure.py` and `run_what.py` stored.

    python papers/mind-instrument/telepathy-v1/checks_after_room.py [receipt] [out] [sure] [what]

1. Everything counted again from the stored tables, message by message, by other code.
2. The rounds worked out another way: no eigenvectors, each verb is moved to where most of the answers put it, over and over.
3. Which verbs were taken for which on the claimed lists, whether every time, and what became of them.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent.parent.parent))

import run_room as ro                # noqa: E402
import telepathy_room as tm          # noqa: E402


def by_votes(me, heard, own, names, said, back, n, turns=40):
    """The same question as `telepathy_room.work_out`, settled by moving one verb table after the other."""
    ties = {}
    for (a, b), answers in back.items():
        if all(m == me or (m, me) in heard for m in (a, b)):
            for s, x in zip(said[a], answers):
                i, j = (Counter((own if m == me else heard[(m, me)])[r].tolist()).most_common(1)[0][0] for m, r in ((a, s), (b, x)))
                ties.setdefault(a, []).append((i, b, j))
                ties.setdefault(b, []).append((j, a, i))
    to = {m: np.arange(n) for m in names if m == me or (m, me) in heard}
    for _ in range(turns):
        old = {m: x.copy() for m, x in to.items()}
        for m in to:
            if m != me:
                S = np.zeros((n, n))
                for i, other, j in ties.get(m, []):
                    S[i, to[other][j]] += 1
                S[np.arange(n), to[m]] += 0.5
                to[m] = tm.onto(S)
        if all((old[m] == to[m]).all() for m in to):
            break
    return to


def main():
    arg = sys.argv[1:] + [None] * 4
    f = Path(arg[0] or HERE / "receipt_room.json")
    out = Path(arg[1] or HERE / "checks_after_room.json")
    sure, what = Path(arg[2] or HERE / "receipt_sure.json"), Path(arg[3] or HERE / "receipt_what.json")
    rec = json.loads(f.read_text(encoding="utf-8"))
    r, z = rec["result"], np.load(f.with_name(f.stem + "_said.npz"))
    m, w = (np.load(x.with_name(x.stem + "_said.npz")) for x in (sure, what))
    test = ro.rc.in_vocabulary(ro.ss.tellings(ro.sc.events()), 2)
    own, V = test[:, 2], ro.ss.VERBS
    n, names = len(V), sorted({x["a"] for x in r["rows"]})
    count, talks, odd, words, always = Counter(), [], 0, [], []
    votes = {"claimed": [], "all": []}
    for k in sorted({x["deal"] for x in r["rows"]}):
        rows = [x for x in r["rows"] if x["deal"] == k]
        heard = {(x["a"], x["b"]): m[f"messages|{k}|{x['a']}|{x['b']}"][:, 2].astype(int) for x in rows}
        other = {q: [] for q in heard}
        for i in range(r["rounds"]):
            said, back = tm.round_of(heard, own, names, n, np.random.default_rng([ro.SEED, k, i]))
            for me in names:
                for a, to in by_votes(me, heard, own, names, said, back, n).items():
                    if a != me:
                        other[(a, me)].append(np.mean([to[u] == v for u, v in zip(heard[(a, me)], own)]))
        t = test[ro.rh.said_in(test, k)]
        for x in rows:
            q = (x["a"], x["b"])
            h, to = heard[q], z["to|" + "|".join(map(str, (k, *q)))]
            odd += any(sorted(y) != list(range(n)) for y in to.tolist())
            votes["all"].append(np.mean(other[q]))
            if not x["claimed"]:
                continue
            votes["claimed"].append(np.mean(other[q]))
            count["messages"] += len(h)
            count["right before"] += sum(int(u) == int(v) for u, v in zip(h, own))
            count["right after, over all rounds"] += sum(int(y[u]) == int(v) for y in to for u, v in zip(h, own))
            for v in range(n):
                u, c = Counter(h[own == v].tolist()).most_common(1)[0]
                if u != v:
                    good = sum(int(y[u]) == v for y in to)
                    count["misunderstood"] += 1
                    count["mended, over all rounds"] += good
                    always.append(c / int((own == v).sum()))
                    words.append([f"{q[0]}, {q[1]}, deal {k + 1}", V[v], V[u], f"{c} of {int((own == v).sum())}", f"{good} of {len(to)}"])
            e = w[f"end|{k}|{q[0]}|{q[1]}"].tolist()
            talks.append((np.mean([y == g for y, g in zip(e, t.tolist())]),
                          np.mean([[p[0], p[1], int(y[p[2]]), p[3]] == g for y in to for p, g in zip(e, t.tolist())])))
    N = count["messages"]
    res = {"counted_again": {**count, "verbs_before": round(count["right before"] / N, 4),
                             "verbs_after": round(count["right after, over all rounds"] / N / r["rounds"], 4),
                             "mended": round(count["mended, over all rounds"] / max(count["misunderstood"], 1) / r["rounds"], 4),
                             "whole_before": round(float(np.mean([x[0] for x in talks])), 4),
                             "whole_after": round(float(np.mean([x[1] for x in talks])), 4), "tables_not_one_to_one": odd},
           "by_votes": {c: round(float(np.mean(x)), 4) for c, x in votes.items()},
           "heard_as_the_same_wrong_verb": {"share_mean": round(float(np.mean(always)), 4), "every_time": sum(x == 1 for x in always)}
           if always else {}, "misunderstood": words}
    out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "misunderstood"}, indent=1))


if __name__ == "__main__":
    main()
