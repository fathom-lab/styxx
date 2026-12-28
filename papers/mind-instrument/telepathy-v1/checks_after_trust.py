"""Checks run after the sealed run on trust. They gate nothing.

    python papers/mind-instrument/telepathy-v1/checks_after_trust.py      -> checks_after_trust.json

1. Asked of the sentences as text: no sentence and no event is on both lists, and no list tells an event twice, in any deal.
2. Every claim counted again from what the run stored: the lists, the sentences it vouches for, the new messages.
3. The sign that settles the voice, looked at directly in every sender by a plain regression that is told every label: how
   strongly a sentence carries its verb in the active and in the passive.
4. How the claims fall: for every list, how alike the two that read alone name the first nouns, beside how many are right.
5. New messages that a receiver vouched for, at even steps, and every one of those that it had wrong.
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

import run_once as ro               # noqa: E402
import run_scenes as rc             # noqa: E402
import run_sentence as rs           # noqa: E402
import run_trust as rt              # noqa: E402
import run_unexplained as ru        # noqa: E402
import scene_set as sc              # noqa: E402
import sentence_set as ss           # noqa: E402
import vocab_set as vs              # noqa: E402

_G = {}


def carried(a):
    """The mean place of a sentence along its own verb's mark, in the active less in the passive, over their mean, and the t of
    it. Every sentence is looked at with marks learned from the sentences of the other three quarters of the events."""
    t, X = rs.tables()[0], _G["state"][a]["shared"]
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    first, last = np.where(t[:, 3] == 0, t[:, 0], t[:, 1]), np.where(t[:, 3] == 0, t[:, 1], t[:, 0])
    D = np.concatenate([np.eye(192)[first], np.eye(192)[last], np.eye(16)[t[:, 2]], np.eye(2)[t[:, 3]]], 1)
    part, z = np.unique(t[:, :3], axis=0, return_inverse=True)[1].ravel() % 4, np.zeros(len(t))
    for g in range(4):
        k = part != g
        mu, m = X[k].mean(0), D[k].mean(0)
        B = np.linalg.solve((D[k] - m).T @ (D[k] - m) + np.eye(D.shape[1]), (D[k] - m).T @ (X[k] - mu))
        V = B[384:400] - B[384:400].mean(0)
        rest = X[~k] - mu - (D[~k] - m) @ np.concatenate([B[:384], 0 * B[384:400], B[400:]])
        z[~k] = np.einsum("ij,ij->i", rest, V[t[~k, 2]]) / (V[t[~k, 2]] ** 2).sum(1)
    x, y = z[t[:, 3] == 0], z[t[:, 3] == 1]
    return {"active": round(float(x.mean()), 3), "passive": round(float(y.mean()), 3),
            "t": round(float((x.mean() - y.mean()) / np.sqrt(x.var() / len(x) + y.var() / len(y))), 1)}


def main() -> int:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "receipt_trust.json"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "checks_after_trust.json"
    rec = json.loads(src.read_text(encoding="utf-8"))
    names, _, others, state, _, _ = ru.load(rec["group"])
    shared, test = rs.tables()[0], rc.in_vocabulary(ss.tellings(sc.events()), 2)
    ro._W.update(names=names, shared=shared)
    _G.update(state=state)
    with np.load(src.with_name(src.stem + "_said.npz")) as z:
        said = {k: z[k] for k in z.files}
    rows, noun = rec["result"]["rows"], [vs.words()[i] for i in vs.anchors()[:192]]
    text = [ss.texts(noun[x[0]], ss.VERBS[x[2]], noun[x[1]], x[3])[0] for x in shared]
    told = [f"{noun[x[0]]} {ss.VERBS[x[2]]} {noun[x[1]]}" for x in shared]
    common = {"sentences": 0, "events": 0, "told_twice": 0}
    lists, vouched, falls = [0, 0, 0], [0, 0], []
    for r in rows:
        rt._deal(r["deal"])
        ia, ib = ro.lists(r["a"], r["b"])
        common["sentences"] += len({text[i] for i in ia} & {text[i] for i in ib})
        common["events"] += len({told[i] for i in ia} & {told[i] for i in ib})
        common["told_twice"] += sum(len(x) - len({told[i] for i in x}) for x in (ia, ib))
        key = f"{r['deal']}|{r['a']}|{r['b']}"
        g, t, v = said[f"list|{key}"].astype(int), shared[ia], said[f"alike|{key}"]
        nouns, back = float((g[:, :2] == t[:, :2]).mean()), float((g[:, 3] != t[:, 3]).mean()) > 0.5
        falls.append([r["alone_agreed"]["first"], round(nouns, 3), r["claimed"]])
        if f"messages|{key}" in said:
            lists = [lists[0] + 1, lists[1] + (nouns < 0.5), lists[2] + back]
            vouched = [vouched[0] + int(v.sum()), vouched[1] + int((v & (g != t).any(1)).sum())]
    word, sure, wrong = [vs.words()[i] for i in others], [], []

    def write(x):
        return f"the {word[x[0]]} {ss.VERBS[x[2]]} the {word[x[1]]}" + (" (passive)" if x[3] else "")
    for k in sorted(x for x in said if x.startswith("several|")):
        h, s = said[k].astype(int), said[k.replace("several|", "sure|")]
        for i in np.flatnonzero(s):
            sure.append([k.split("|")[2], write(test[i]), write(h[i])])
            if (h[i] != test[i]).any():
                wrong.append(sure[-1])
    f = np.array(falls)
    res = {"over_all_lists": common, "lists": {"claimed": lists[0], "false": lists[1], "backwards": lists[2]},
           "sentences": {"vouched": vouched[0], "wrong": vouched[1]}, "messages": {"vouched": len(sure), "wrong": len(wrong)},
           "first_alike_and_nouns_right": {"correlation": round(float(np.corrcoef(f[:, 0], f[:, 1])[0, 1]), 3),
                                           "nouns_right_if_claimed": sorted(f[f[:, 2] == 1, 1].tolist()),
                                           "nouns_right_if_not": sorted(f[f[:, 2] == 0, 1].tolist())}}
    with Pool(4) as pool:
        res["verb_carried"] = dict(zip(names, pool.map(carried, names)))
    res["vouched_messages"] = sure[::max(1, len(sure) // 24)][:24]
    res["vouched_and_wrong"] = wrong
    out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if not k.startswith("vouched_")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
