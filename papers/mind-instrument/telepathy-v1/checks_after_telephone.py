"""Checks after the game of `run_telephone.py`, not gated. Parts 1 to 4 written before the game had reached this machine.

    python papers/mind-instrument/telepathy-v1/checks_after_telephone.py [receipt] [folder of telephone_told.npz] [out]

1. How many are right after each step and how many come home, counted again as text, message by message.
2. Of those that came home, how many had been wrong on the way.
3. Which neighbours understand each other how often, whatever the speaker meant.
4. The way of the first ten known-noun messages that went wrong, for each way of playing, in the order of the game.
5. (Added after the game was scored.) Of the nouns that a listener did not ask for, how many it had right, and of the verbs, which it cannot
   ask for.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent.parent.parent))

import run_telephone as rp           # noqa: E402


def main():
    arg = sys.argv[1:] + [None] * 3
    rec = json.loads(Path(arg[0] or HERE / "receipt_telephone.json").read_text(encoding="utf-8"))["result"]
    words, G = rp.texts(), rp.games([f[0] for f in rp.xs.FRESH])

    def tell(t):
        return "nothing" if t[0] < 0 else f"the {words[t[0]]} {rp.ss.VERBS[t[2]]} the {words[t[1]]}"
    res = {}
    with np.load(Path(arg[1] or HERE) / rp.FILES[0]) as z:
        for w in rp.WAYS:
            said, end, asked = (z[f"{w}|{c}"].tolist() for c in ("said", "end", "asked"))
            none, verbs = [], []
            right, home, late, n, pair, wrong, first = {}, Counter(), Counter(), Counter(), {}, [], Counter()
            for i, g in enumerate(G):
                x = g["kind"]
                for j, e in enumerate(g["events"].tolist()):
                    if x == "known":
                        for h in range(len(end[i])):
                            none += [end[i][h][j][c] == said[i][h][j][c] for c in (0, 1) if not asked[i][h][j][c]]
                            verbs.append(end[i][h][j][2] == said[i][h][j][2])
                    trail = [tell(end[i][h][j]) for h in range(len(end[i]))]
                    began, so_far = tell(e), True
                    n[x] += 1
                    for h, t in enumerate(trail):
                        so_far = so_far and t == began
                        right.setdefault(x, [0] * len(trail))[h] += so_far
                        p = pair.setdefault((g["order"][h], g["order"][(h + 1) % len(trail)]), [0, 0])
                        p[0] += t == tell(said[i][h][j])
                        p[1] += 1
                    home[x] += trail[-1] == began
                    late[x] += trail[-1] == began and not so_far
                    if trail[-1] != began:
                        if x == "known" and len(wrong) < 10:
                            wrong.append({"from": g["order"], "began": began, "heard": trail})
                        k = next(h for h, t in enumerate(trail) if t != began)
                        first["+".join(c for c, a in zip(("who", "whom", "verb"), range(3)) if end[i][k][j][a] != e[a])] += x == "known"
            res[w] = {x: {"messages": n[x], "right_so_far": [round(y / n[x], 4) for y in right[x]], "home": home[x],
                          "home_but_wrong_on_the_way": late[x],
                          "words_asked": int(sum(np.sum(a) for a, g in zip(asked, G) if g["kind"] == x))} for x in n}
            res[w]["as_the_receipt"] = all(abs(res[w][x]["home"] - rec[w][x]["home_n"]) == 0 and
                                           max(abs(a - b) for a, b in zip(res[w][x]["right_so_far"], rec[w][x]["right_so_far"])) < 1e-4
                                           for x in n)
            res[w]["what_is_wrong_at_the_first_mistake"] = dict(first)
            res[w]["heard_without_asking"] = {"nouns": len(none), "of_nouns": 2 * len(verbs), "right": round(sum(none) / len(none), 4),
                                              "verbs_right": round(sum(verbs) / len(verbs), 4)}
            res[w]["neighbours"] = {f"{a}, {b}": round(p[0] / p[1], 4) for (a, b), p in sorted(pair.items(), key=lambda q: q[1][0] / q[1][1])}
            res[w]["ten_that_went_wrong"] = wrong
    Path(arg[2] or HERE / "checks_after_telephone.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
