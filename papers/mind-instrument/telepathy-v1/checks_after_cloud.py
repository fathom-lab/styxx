"""After the cloud-fit study's sealed run: what the bank pass rests on, and where the fresh arrays fail.

    python papers/mind-instrument/telepathy-v1/checks_after_cloud.py     -> checks_after_cloud.json

Not sealed and not gated. Written and run after `receipt_cloud.json` existed, so nothing here can move a
pass line. numpy only, from the committed arrays and the committed receipt.

  order     on 12 seeded bank rows the receiver's anchors are put in a new random order before the
            handshake. The fit reads two tables and no position, so the reading should stay where it was.
  rerun     the same 12 rows run again as the runner ran them: the receipt's numbers come back.
  bank      the 16 ordered pairs apart (three splits each), old handshake beside new.
  fresh     the 200 rows by how high they read, old and new models apart, and the three word sets apart
            on 24 seeded rows (which of June's words, the new kinds and the drawn words are picked right).
  frame     on the fresh arrays, how much of the sighted rotation the fit reaches, and the same model on
            both sides: is it the fit or the frame that fails there?
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent.parent.parent))

import run_cloud as rc              # noqa: E402
import run_forward as rf            # noqa: E402
import run_landmarks as rl          # noqa: E402
import telepathy_cloud as tc        # noqa: E402

SEED = 20270101
NB = 96


def r(x, nd=4):
    return round(float(x), nd)


def split(w, arena, idx, rep):
    rng = np.random.default_rng([rc.SEED, rc.CODE[arena], idx, rep])
    p = rng.permutation(len(w["anchors"]))
    h = w["held"]
    return w["anchors"][p[:h]], w["anchors"][p[h:2 * h]]


def main() -> int:
    receipt = json.loads((HERE / "receipt_cloud.json").read_text(encoding="utf-8"))
    rows = receipt["result"]["rows"]
    W, _ = rc.worlds(False)
    out = {"note": "run after the sealed receipt existed; nothing here is a pass line", "seed": SEED}
    rng = np.random.default_rng(SEED)

    # order and rerun, on 12 seeded cross-family bank rows
    names = W["A"]["names"]
    pairs = [(x, y) for x in names for y in names]
    XA = [x for x in rows if x["arena"] == "A" and x["xfam"]]
    pick = rng.permutation(len(XA))[:12]
    same, moved, was = [], [], []
    for j in pick:
        row = XA[j]
        idx = pairs.index((row["a"], row["b"]))
        A_idx, B_idx = split(W["A"], "A", idx, row["rep"])
        DA, MA = rl.profiles_split(W["A"]["reps"][row["a"]], A_idx, W["A"]["probes"])
        DB, MB = rl.profiles_split(W["A"]["reps"][row["b"]], B_idx, W["A"]["probes"])
        fit = tc.align(DA, DB, [rc.SEED, rc.CODE["A"], idx, row["rep"], 1])
        same.append(rc._top(tc.scores(MA, MB, fit["ca"], fit["cb"], fit["Q"]))[0])
        q = rng.permutation(len(B_idx))
        DB2, MB2 = rl.profiles_split(W["A"]["reps"][row["b"]], B_idx[q], W["A"]["probes"])
        fit2 = tc.align(DA, DB2, [SEED, int(j)])
        moved.append(rc._top(tc.scores(MA, MB2, fit2["ca"], fit2["cb"], fit2["Q"]))[0])
        was.append(row["top1"])
    out["rerun"] = {"rows": len(pick), "receipt_mean": r(np.mean(was)), "rerun_mean": r(np.mean(same)),
                    "largest_difference": r(max(abs(a - b) for a, b in zip(was, same)))}
    out["order"] = {"rows": len(pick), "receipt_mean": r(np.mean(was)),
                    "receiver_anchors_reordered_and_a_new_seed_mean": r(np.mean(moved)),
                    "lowest_reordered_row": r(min(moved))}

    # bank, pair by pair
    by = {}
    for x in XA:
        by.setdefault((x["a"], x["b"]), []).append(x)
    out["bank"] = {"by_pair_columns": ["sender", "receiver", "new mean of 3", "new lowest", "old mean of 3",
                                       "sighted rotation mean"],
                   "by_pair": sorted([[a, b, r(np.mean([x["top1"] for x in v])), r(min(x["top1"] for x in v)),
                                       r(np.mean([x["old_search_top1"] for x in v])),
                                       r(np.mean([x["sighted_rotation_top1"] for x in v]))] for (a, b), v in by.items()],
                                     key=lambda t: t[2]),
                   "old_rows_under_ten_times_chance": sum(x["old_search_top1"] < 10 / 70 for x in XA),
                   "new_rows_under_half": sum(x["top1"] < 0.5 for x in XA),
                   "new_over_sighted_rotation": r(np.mean([x["top1"] for x in XA]) /
                                                  np.mean([x["sighted_rotation_top1"] for x in XA]))}

    # fresh arrays
    XF = [x for x in rows if x["arena"] == "F" and x["xfam"]]
    new = set(rf.NEW_ALL)

    def cell(sel):
        v = [x for x in XF if sel(x)]
        return {"rows": len(v), "top1": r(np.mean([x["top1"] for x in v])),
                "sighted_rotation": r(np.mean([x["sighted_rotation_top1"] for x in v]))}
    t = np.array([x["top1"] for x in XF])
    out["fresh"] = {"rows": len(XF), "at_or_over_0.25": int((t >= 0.25).sum()), "at_or_over_0.1": int((t >= 0.1).sum()),
                    "under_ten_times_chance": int((t < 10 / 288).sum()), "highest_row": r(t.max()),
                    "median_row": r(np.median(t)),
                    "old_to_old": cell(lambda x: x["a"] not in new and x["b"] not in new),
                    "with_a_new_model": cell(lambda x: x["a"] in new or x["b"] in new),
                    "highest_rows": [[x["a"], x["b"], x["top1"]] for x in sorted(XF, key=lambda x: -x["top1"])[:5]]}
    namesF = W["F"]["names"]
    pairsF = [(x, y) for x in namesF for y in namesF]
    pickF = rng.permutation(len(XF))[:24]
    hit = np.zeros(3)
    tot = np.zeros(3)
    anch = np.zeros(3)
    for j in pickF:
        row = XF[j]
        idx = pairsF.index((row["a"], row["b"]))
        A_idx, B_idx = split(W["F"], "F", idx, row["rep"])
        probes = W["F"]["probes"]
        DA, MA = rl.profiles_split(W["F"]["reps"][row["a"]], A_idx, probes)
        DB, MB = rl.profiles_split(W["F"]["reps"][row["b"]], B_idx, probes)
        fit = tc.align(DA, DB, [rc.SEED, rc.CODE["F"], idx, row["rep"], 1])
        ok = tc.scores(MA, MB, fit["ca"], fit["cb"], fit["Q"]).argmax(1) == np.arange(len(probes))
        for s in range(3):
            m = np.arange(len(probes)) // NB == s
            hit[s] += ok[m].sum()
            tot[s] += m.sum()
            anch[s] += (A_idx // (2 * NB) == s).sum()
    out["fresh"]["by_word_set_on_24_rows"] = {nm: r(hit[s] / tot[s]) for s, nm in enumerate(("J", "N", "R"))}
    out["fresh"]["sender_anchors_per_set_mean_on_24_rows"] = {nm: r(anch[s] / len(pickF), 1)
                                                              for s, nm in enumerate(("J", "N", "R"))}

    # is it the fit or the frame?
    SF = [x for x in rows if x["arena"] == "F" and x["self"]]
    SA = [x for x in rows if x["arena"] == "A" and x["self"]]
    out["frame"] = {"fresh_cross_family": {"fit": r(np.mean([x["top1"] for x in XF])),
                                           "sighted_rotation": r(np.mean([x["sighted_rotation_top1"] for x in XF])),
                                           "sighted_pairing_june": r(np.mean([x["sighted_pairing_june_top1"] for x in XF]))},
                    "fresh_same_model": {"rows": len(SF), "fit": r(np.mean([x["top1"] for x in SF])),
                                         "sighted_rotation": r(np.mean([x["sighted_rotation_top1"] for x in SF])),
                                         "fit_lowest": r(min(x["top1"] for x in SF)), "fit_highest": r(max(x["top1"] for x in SF))},
                    "bank_same_model": {"rows": len(SA), "fit": r(np.mean([x["top1"] for x in SA])),
                                        "sighted_rotation": r(np.mean([x["sighted_rotation_top1"] for x in SA])),
                                        "fit_lowest": r(min(x["top1"] for x in SA))}}

    (HERE / "checks_after_cloud.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
