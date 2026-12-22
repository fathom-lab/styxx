"""After the blend study's sealed run: is the two-word reading on the set-aside models real?

    python papers/mind-instrument/telepathy-v1/checks_after_blend.py     -> checks_after_blend.json

Not sealed and not gated. Written and run after `receipt_blend.json` existed, so nothing here can move a
pass line. numpy only, from the committed arrays and the committed receipt. Every reading is on the 28
cross-family ordered pairs among the six set-aside models, two-word messages, 200 per pair, drawn with a
seed of this file's own.

  recount     the two-word recall counted again with arithmetic written out here (no `run_blend` function):
              the point is rebuilt by an explicit solve and peeled by explicit projection. It uses new
              messages, so it should land near the receipt's reading, not on it.
  scrambled   the same messages read through a random dictionary. The parts should not come back.
  first_pick  how often the first word peeled is one of the two sent, and how often the second pick adds
              the other one.
  misses      when a sent word is missed, is the word picked in its place of the same kind?
  by_kind     pairs of one kind, pairs of two kinds, and pairs with a drawn word, apart.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent.parent.parent))

import run_forward as rf            # noqa: E402
import run_interpreter as ri        # noqa: E402
import run_nolist as nl             # noqa: E402

SEED = 20270104
T = 200


def r(x, nd=4):
    return round(float(x), nd)


def frame(Rm, anchors, words):
    Rm = np.asarray(Rm, dtype=np.float64)
    c = Rm[anchors].mean(axis=0)
    A = Rm[anchors] - c
    W = Rm[words] - c
    return A / np.sqrt((A ** 2).sum(1))[:, None], W / np.sqrt((W ** 2).sum(1))[:, None]


def main() -> int:
    receipt = json.loads((HERE / "receipt_blend.json").read_text(encoding="utf-8"))
    held = receipt["result"]["held_out_models"]
    names, R, anchors, words, kinds, dict_of, _ = nl.fresh_world(False)
    pairs = [(a, b) for a in held for b in held if rf.FAMILY[a] != rf.FAMILY[b]]
    rng = np.random.default_rng(SEED)
    fr = {m: frame(R[m], anchors, words) for m in held}
    rec, scr, first, second = [], [], [], []
    miss_same, miss_n = 0, 0
    cells = {"one_kind": [], "two_kinds": [], "with_a_drawn_word": []}
    for a, b in pairs:
        Aa, Wa = fr[a]
        Ab, Wb = fr[b]
        pi = dict_of(0, a, b)
        sets = np.stack([rng.permutation(288)[:2] for _ in range(T)])
        Z = Wa[sets[:, 0]] + Wa[sets[:, 1]]
        Z /= np.sqrt((Z ** 2).sum(1))[:, None]
        cosM = Z @ Aa.T                                  # the message, as cosines to the sender's anchors
        G = Aa @ Aa.T
        for which, perm in (("real", pi), ("scrambled", rng.permutation(288))):
            own = Ab[perm]
            lam = ri.pick_ridge(G, own)                  # the receiver's one setting, picked as the runner does
            mix = np.linalg.solve(G + lam * np.eye(288), cosM.T).T
            P = mix @ own
            P /= np.sqrt((P ** 2).sum(1))[:, None]
            hits = []
            for t in range(T):
                p = P[t]
                i1 = int((Wb @ p).argmax())
                res = p - (Wb[i1] @ p) * Wb[i1]          # one unit word: the fit is its projection
                sc = Wb @ res
                sc[i1] = -np.inf
                i2 = int(sc.argmax())
                got = {i1, i2} & set(sets[t])
                hits.append(len(got) / 2.0)
                if which == "real":
                    first.append(i1 in sets[t])
                    second.append(i2 in sets[t])
                    kd = kinds[sets[t]]
                    cell = "with_a_drawn_word" if (kd < 0).any() else ("one_kind" if kd[0] == kd[1] else "two_kinds")
                    cells[cell].append(len(got) / 2.0)
                    for w in set(sets[t]) - {i1, i2}:
                        wrong = [i for i in (i1, i2) if i not in sets[t]]
                        if kinds[w] >= 0 and wrong:
                            miss_n += 1
                            miss_same += int(any(kinds[i] == kinds[w] for i in wrong))
            (rec if which == "real" else scr).append(np.mean(hits))
    ref = receipt["result"]["F"]["held_out"]["k2"]
    out = {"note": "run after the sealed receipt existed; nothing here is a pass line", "seed": SEED,
           "pairs": len(pairs), "messages_per_pair": T,
           "recount": {"two_word_recall": r(np.mean(rec)), "receipt": ref["recall"], "lowest_pair": r(min(rec)),
                       "receipt_lowest_pair": ref["recall_min"]},
           "scrambled": {"two_word_recall_through_a_random_dictionary": r(np.mean(scr)), "chance": r(2 / 288)},
           "first_pick": {"first_peeled_word_is_one_of_the_two": r(np.mean(first)),
                          "second_peeled_word_is_one_of_the_two": r(np.mean(second))},
           "misses": {"missed_words_with_a_kind": miss_n,
                      "a_wrong_pick_of_the_same_kind_stands_in": r(miss_same / max(1, miss_n))},
           "by_kind": {k: {"messages": len(v), "recall": r(np.mean(v))} for k, v in cells.items()}}
    (HERE / "checks_after_blend.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
