"""Checks run after the sealed run with nothing explained. They gate nothing.

    python papers/mind-instrument/telepathy-v1/checks_after_unexplained.py      -> checks_after_unexplained.json

1. The labels the receivers gave the senders' lists, as the run stored them, counted again: which are right, on sentences
   the receiver had read and on those it had not, and what the wrong ones get wrong.
2. The messages read again from those labels by the reader written a second time (`checks_after_swap.py`), which works from
   states and looks at all 26.8 million pairs of words: every eighth message of the lists `same` and `half`, compared with
   what the run says each was read as.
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

import checks_after_swap as cw      # noqa: E402
import run_scenes as rc             # noqa: E402
import run_sentence as rs           # noqa: E402
import run_unexplained as ru        # noqa: E402
import run_vocab as rv              # noqa: E402
import scene_set as sc              # noqa: E402
import sentence_set as ss           # noqa: E402

STEP = 8
_G = {}


def again(arg):
    a, b, kind = arg
    g = _G
    rows = ru.lists(kind, a, b)[0]
    cw._G.update(near=g["near"], others=g["others"], S={a: g["state"][a]["shared"][rows]},
                 T={a: g["state"][a]["new"][::STEP]}, shared=g["said"][f"list|{a}|{b}|{kind}"].astype(int))
    return cw.read_again(a)[1]


def main() -> int:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "receipt_unexplained.json"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "checks_after_unexplained.json"
    rec = json.loads(src.read_text(encoding="utf-8"))
    names, near, others, state, _, _ = ru.load(rec["group"])
    ru._W.update(names=names)
    with np.load(src.with_name(src.stem + "_said.npz")) as z:
        said = {k: z[k] for k in z.files}
    shared, test = rs.tables()[0], rc.in_vocabulary(ss.tellings(sc.events()), 2)
    _G.update(near=near, others=others, state=state, said=said)
    res = {}
    for kind in ru.READ:
        q = {"right": [], "read_too": [], "never_read": [], "one_noun_wrong": [], "voice_wrong": [], "verb_wrong": []}
        for r in rec["result"][kind]["rows"]:
            ia, ib = ru.lists(kind, r["a"], r["b"])
            g, t = said[f"list|{r['a']}|{r['b']}|{kind}"].astype(int), shared[ia]
            ok, known = (g == t).all(1), np.isin(ia, ib)
            q["right"].append(ok.mean())
            q["read_too"].append(ok[known].mean())
            if (~known).any():
                q["never_read"].append(ok[~known].mean())
            q["one_noun_wrong"].append(((g[:, :2] != t[:, :2]).sum(1) == 1).mean())
            q["voice_wrong"].append((g[:, 3] != t[:, 3]).mean())
            q["verb_wrong"].append((g[:, 2] != t[:, 2]).mean())
        res[kind] = {"labels": {k: round(float(np.mean(v)), 4) for k, v in q.items() if v}}
        h = [(said[f"messages|{r['a']}|{r['b']}|{kind}"].astype(int) == test).all(1).mean() for r in rec["result"][kind]["rows"]]
        res[kind]["messages_whole"] = round(float(np.mean(h)), 6)
        res[kind]["sealed"] = rec["result"][kind]["read"]["whole"]
    todo = [(r["a"], r["b"], k) for k in ("same", "half") for r in rec["result"][k]["rows"]]
    with Pool(4) as pool:
        got = pool.map(again, todo, chunksize=1)
    for kind in ("same", "half"):
        agree, one, two = [], [], []
        for (a, b, k), g in zip(todo, got):
            if k != kind:
                continue
            h = said[f"messages|{a}|{b}|{k}"].astype(int)[::STEP]
            # the run names the words it heard, this one gives entries of the sender's list: they agree if every entry
            # always gets the same name, so compare which messages come out right under the true names of the entries
            q = np.random.default_rng([ru.SEED, 1, names.index(a)]).permutation(len(others))
            mine = g.copy()
            mine[:, :2] = q[g[:, :2]]
            t = test[::STEP]
            one.append((h == t).all(1).mean())
            two.append((mine == t).all(1).mean())
            agree.append(((h == t).all(1) == (mine == t).all(1)).mean())
        res[kind]["every_eighth_message"] = {"run": round(float(np.mean(one)), 4), "again": round(float(np.mean(two)), 4),
                                             "same_verdict": round(float(np.mean(agree)), 4)}
    from vocab_set import words
    word = [words()[i] for i in others]
    for kind in ("same", "half"):
        R = sorted(rec["result"][kind]["rows"], key=lambda r: r["read"]["whole"])
        r = R[len(R) // 2]
        h = said[f"messages|{r['a']}|{r['b']}|{kind}"].astype(int)

        def write(x):
            s = f"the {word[x[0]]} {ss.VERBS[x[2]][0] if isinstance(ss.VERBS[x[2]], tuple) else ss.VERBS[x[2]]} the {word[x[1]]}"
            return s if x[3] == 0 else s + " (passive)"
        res[kind]["middle_pair"] = {"a": r["a"], "b": r["b"], "whole": r["read"]["whole"]}
        res[kind]["middle_pair_sent_and_said"] = [[write(test[i]), write(h[i])] for i in range(0, 384, 16)]
    out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
