"""Checks run after the sealed run of the receiver that says whether it has understood. They gate nothing.

    python papers/mind-instrument/telepathy-v1/checks_after_retry.py      -> checks_after_retry.json

1. From the labels as the run stored them: how right they are on scenes the receiver had read and on those it had not, and
   for each cell whether the receiver was right about itself, judged by the labels and not by the match: it has understood if
   at least half of the common scenes are labelled right.
2. Every twelfth message read again from those labels by the reader written a second time for the scenes study
   (`checks_after_scenes.py`), which works from states and looks at every three of the 300 nearest words a place.
3. A few messages as sent and as said, at even steps through the list, for the pair of models in the middle.
"""
from __future__ import annotations

import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent.parent.parent))

import checks_after_scenes as ca    # noqa: E402
import run_retry as rt              # noqa: E402
import run_scenes as rc             # noqa: E402
import scene_set as sc              # noqa: E402
import sentence_set as ss           # noqa: E402
import vocab_set as vs              # noqa: E402

STEP = 12
_G = {}


def again(arg):
    a, b, kind = arg
    g = _G
    N, rows = g["near"][a], rt.lists(kind, a, b)[0]
    G, W = 1.0 - N[vs.anchors()][:192, :192] ** 2 / 2.0, 1.0 - N[g["others"]][:, :192] ** 2 / 2.0
    return ca.read_scenes(g["state"][a]["scenes"][rows], g["state"][a]["test"][::STEP], G, W,
                          g["said"][f"list|{a}|{b}|{kind}"].astype(int))


def main() -> int:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "receipt_retry.json"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "checks_after_retry.json"
    rec = json.loads(src.read_text(encoding="utf-8"))
    names, near, others, state, _, _ = rt.load(rec["group"])
    shared, test = sc.scenes()
    test = rc.in_vocabulary(test, 3)
    rt._W.update(names=names, shared=shared)
    with np.load(src.with_name(src.stem + "_said.npz")) as z:
        said = {k: z[k] for k in z.files}
    _G.update(near=near, others=others, state=state, said=said)
    rows = rec["result"]["rows"]
    res, right = {}, []
    for kind in rt.LISTS:
        q = {"read_too": [], "never_read": []}
        for r in (r for r in rows if r["lists"] == kind):
            key = f"list|{r['a']}|{r['b']}|{kind}"
            known = 0.0
            if key in said:
                ia, ib = rt.lists(kind, r["a"], r["b"])
                ok, common = (said[key][:, :4].astype(int) == shared[ia][:, :4]).all(1), np.isin(ia, ib)
                known = ok[common].mean() if common.any() else 0.0
                q["read_too"].append(known)
                if (~common).any():
                    q["never_read"].append(ok[~common].mean())
            right.append((key in said) == bool(r["understood"]) and (known >= 0.5 if key in said else r["found"] < 0.5))
        res[kind] = {"labels_right": {k: round(float(np.mean(v)), 4) for k, v in q.items() if v}, "cells_read": len(q["read_too"])}
    res["right_about_itself_by_labels"] = round(float(np.mean(right)), 4)
    todo = [(r["a"], r["b"], r["lists"]) for r in rows if f"messages|{r['a']}|{r['b']}|{r['lists']}" in said]
    got = []
    with Pool(4) as pool:
        for g in pool.imap(again, todo, chunksize=1):
            got.append(g)
            print(len(got), "of", len(todo), *todo[len(got) - 1], flush=True)
    t = test[::STEP, :4]
    for kind in rt.READ:
        z = [((said[f"messages|{a}|{b}|{k}"].astype(int)[::STEP] == t).all(1), (g == t).all(1))
             for (a, b, k), g in zip(todo, got) if k == kind]
        if z:
            x, y = (np.concatenate(v) for v in zip(*z))
            res[kind]["every_twelfth_message"] = {"cells": len(z), "run": round(float(x.mean()), 4), "again": round(float(y.mean()), 4),
                                                  "same_verdict": round(float((x == y).mean()), 4)}
    word = [vs.words()[i] for i in others]
    R = sorted((r for r in rows if r["lists"] == "same"), key=lambda r: r["read"]["whole"])
    r = R[len(R) // 2]
    h = said[f"messages|{r['a']}|{r['b']}|same"].astype(int)

    def write(x):
        return f"the {word[x[0]]} {ss.VERBS[x[3]]} the {word[x[1]]} near the {word[x[2]]}"
    res["middle_pair"] = {"a": r["a"], "b": r["b"], "whole": r["read"]["whole"]}
    res["middle_pair_sent_and_said"] = [[write(test[i]), write(h[i])] for i in range(0, len(test), 8)]
    out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
