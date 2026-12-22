"""Checks made after the rows-back run, outside its plan. They gate nothing.

    python papers/mind-instrument/telepathy-v1/checks_after_rows_back_run.py

1. The gated numbers again from the receipt's own hit tables, by code that shares nothing with the runner
   but numpy's generator call: whole hits, the two shares, both draws, the side of each share.
2. The two gated sets built again from the two array files by another route (one row mask per model and
   numpy.where, where the runner copies rows by index), read with the sealed study's own functions, and
   compared pair by pair with the receipt.
3. The verdict again from the plan's table, and the hashes the receipt names.
4. Added after the run's receipt had been read, as a description and not a check: each gated set beside the
   known set it reads nearest to, ordered pair by ordered pair and probe word by probe word, from the
   receipt's hit tables. A share is a net over pairs; this says how much lies under the net.

Writes checks_after_rows_back_run.json beside this file. --receipt and --out point it elsewhere;
--no-arrays leaves check 2 out (for a receipt made from made-up arrays).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(REPO))

GATED = ("position0_rows_back", "other_rows_back")
DRAWS = (("probe_words", "hits_per_probe_word"), ("pairs_of_models", "hits_per_ordered_pair"))


def r6(x) -> float:
    return float(round(float(x), 6))


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def by_unordered_pair(per_ordered: list, ordered_pairs: list) -> list:
    """The hits of the two directions of each pair of models added up; the pairs in sorted order."""
    total = {}
    for (a, b), h in zip(ordered_pairs, per_ordered):
        key = tuple(sorted((a, b)))
        total[key] = total.get(key, 0) + int(h)
    return [total[k] for k in sorted(total)]


def draw_again(clean: list, june: list, x: list, seed: int, n_draws: int) -> tuple:
    """Units drawn with replacement, one draw at a time. Returns (draws in which x's hits are at most the
    mean of the clean set's and June's, draws in which June's hits are not below the clean set's, a
    checksum of the draws)."""
    c, j, v = (np.asarray(u, dtype=np.int64) for u in (clean, june, x))
    idx = np.random.default_rng(seed).integers(0, len(c), size=(n_draws, len(c)))
    at_or_below = no_rise = 0
    for row in idx:
        sc, sj, sv = int(c[row].sum()), int(j[row].sum()), int(v[row].sum())
        at_or_below += 2 * sv <= sc + sj
        no_rise += sj >= sc
    return at_or_below, no_rise, int(idx.sum())


def from_the_hit_tables(rec: dict) -> dict:
    res = rec["result"]
    pairs = [tuple(p) for p in res["cross_family_ordered_pairs"]]
    out = {"differences": []}

    def same(name, mine, theirs):
        if mine != theirs:
            out["differences"].append({"what": name, "here": mine, "receipt": theirs})

    H = {s: sum(res["hits_per_probe_word"][s]) for s in res["hits_per_probe_word"]}
    for s, h in H.items():
        same("hits of " + s, h, res["hits"][s])
        same("hits of %s by pair" % s, sum(res["hits_per_ordered_pair"][s]), h)
        same("hits of %s by pair, from the pair rows" % s, res["hits_per_ordered_pair"][s],
             [round(row["top1"] * 96) for row in res["pairs"][s] if row["xfam"]])
    rise = H["clean"] - H["june"]
    out["whole_hits"] = {"clean": H["clean"], "june": H["june"], "rise": rise,
                         "decodings": len(pairs) * len(res["hits_per_probe_word"]["clean"])}
    same("decodings", out["whole_hits"]["decodings"], res["shares"]["top1"]["decodings"])
    out["sets"] = {}
    for g in GATED:
        share = (H["clean"] - H[g]) / rise if rise > 0 else None
        high = 2 * H[g] <= H["clean"] + H["june"]
        got = {"hits": H[g], "share": None if share is None else r6(share), "share_is_at_least_half": bool(high)}
        same("share of " + g, got["share"], res["shares"]["top1"][g])
        sides = []
        for draw, table in DRAWS:
            counts = {s: res[table][s] for s in ("clean", "june", g)}
            if draw == "pairs_of_models":
                counts = {s: by_unordered_pair(v, pairs) for s, v in counts.items()}
            theirs = res["resampled"][draw]
            k, no_rise, checksum = draw_again(counts["clean"], counts["june"], counts[g], theirs["seed"],
                                              theirs["draws"])
            side = (k if high else theirs["draws"] - k) / theirs["draws"]
            sides.append(side)
            got[draw] = {"units": len(counts["clean"]), "draws_at_or_below_midpoint": k,
                         "draws_with_no_rise": no_rise, "side": r6(side)}
            same("%s, %s: units" % (g, draw), len(counts["clean"]), theirs["units"])
            same("%s, %s: the draws themselves" % (g, draw), checksum, theirs["draws_checksum"])
            same("%s, %s: draws at or below the midpoint" % (g, draw), k, theirs["draws_at_or_below_midpoint"][g])
            same("%s, %s: draws with no rise" % (g, draw), no_rise, theirs["draws_with_no_rise"])
            same("%s, %s: side" % (g, draw), r6(side),
                 res["side_of_the_share"][g]["over_" + draw])
        got["the_smaller_side"] = r6(min(sides))
        same("%s: the smaller side" % g, got["the_smaller_side"], res["side_of_the_share"][g]["the_smaller"])
        same("%s: share is at least half" % g, bool(high), res["side_of_the_share"][g]["share_is_at_least_half"])
        out["sets"][g] = got
    out["agrees_with_the_receipt"] = not out["differences"]
    return out


def from_the_arrays(rec: dict) -> dict:
    import run as v1
    import telepathy_lib as lib

    masks = json.loads((HERE / "one_token_masks.json").read_text(encoding="utf-8"))["models"]
    zj, zc = np.load(HERE.parent / "telepathy_reps.npz"), np.load(HERE / "reps_clean.npz")
    out = {"route": "one row mask per model and numpy.where; scored with run.v0_dictionaries and "
                    "telepathy_lib.decode_scores", "sets": {}}
    for g in GATED:
        reps, june_rows = {}, 0
        for m in v1.MINDS:
            one_token = np.zeros(zc[m].shape[0], dtype=bool)
            one_token[np.asarray(masks[m]["one_token_rows"], dtype=np.int64)] = True
            take_june = one_token if g == "position0_rows_back" else ~one_token
            june_rows += int(take_june.sum())
            reps[m] = np.where(take_june[:, None], zj[m], zc[m])
        pre = {m: lib.profiles(reps[m]) for m in v1.MINDS}
        hits, differ, n = 0, [], 0
        theirs = {(row["a"], row["b"]): row for row in rec["result"]["pairs"][g]}
        for (x, y), pi in v1.v0_dictionaries(pre).items():
            S = lib.decode_scores(pre[x][1], pre[y][1], pi)
            right = int((S.argmax(1) == np.arange(S.shape[0])).sum())
            n += 1
            if round(theirs[(x, y)]["top1"] * S.shape[0]) != right:
                differ.append([x, y, right, theirs[(x, y)]["top1"]])
            if v1.FAMILY[x] != v1.FAMILY[y]:
                hits += right
        out["sets"][g] = {"rows_that_are_junes": june_rows, "ordered_pairs": n, "cross_family_hits": hits,
                          "receipt_hits": rec["result"]["hits"][g], "pairs_that_differ": differ}
    out["agrees_with_the_receipt"] = all(
        v["cross_family_hits"] == v["receipt_hits"] and not v["pairs_that_differ"] for v in out["sets"].values())
    return out


def the_table_again(rec: dict) -> dict:
    from styxx.prereg_ci import rescore

    plan_path = REPO / rec["prereg"]
    sc = rescore(plan_path.read_text(encoding="utf-8"), rec)
    files = {f: sha(HERE / f) for f in rec["locked_sha256"]}
    return {"verdict_by_the_table": sc["verdict"], "verdict_in_the_receipt": rec["verdict"],
            "gates_by_the_table": sc["gates"], "gates_in_the_receipt": rec["gates"],
            "gates_sha256_equal": sc["gates_sha256"] == rec["gates_sha256"], "refused": sc["code"],
            "plan_sha256": sha(plan_path),
            "locked_files_that_differ_now": sorted(f for f in files if files[f] != rec["locked_sha256"][f]),
            "agrees_with_the_receipt": bool(sc["code"] is None and sc["verdict"] == rec["verdict"]
                                            and sc["gates"] == rec["gates"]
                                            and sc["gates_sha256"] == rec["gates_sha256"])}


def beside_the_nearest_known_set(rec: dict) -> dict:
    """Each gated set against the known set it reads nearest to, in whole hits per unit."""
    res = rec["result"]
    hits = res["hits"]
    out = {}
    for a in GATED:
        near = min(("clean", "june"), key=lambda k: abs(hits[a] - hits[k]))
        row = {"nearest_known_set": near, "hits": hits[a], "hits_of_that_known_set": hits[near]}
        for name, table in (("ordered_pairs", "hits_per_ordered_pair"), ("probe_words", "hits_per_probe_word")):
            d = [int(x) - int(y) for x, y in zip(res[table][a], res[table][near])]
            row[name] = {"units": len(d), "same": sum(1 for x in d if x == 0),
                         "fewer_right": sum(1 for x in d if x < 0), "more_right": sum(1 for x in d if x > 0),
                         "net": sum(d), "sum_of_absolute_differences": sum(abs(x) for x in d),
                         "largest_difference": max(abs(x) for x in d)}
        out[a] = row
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--receipt", default=str(HERE / "receipt_rows_back.json"))
    ap.add_argument("--out", default=str(HERE / "checks_after_rows_back_run.json"))
    ap.add_argument("--no-arrays", action="store_true")
    a = ap.parse_args()
    receipt = Path(a.receipt)
    rec = json.loads(receipt.read_text(encoding="utf-8"))
    out = {"receipt_sha256": sha(receipt), "smoke": rec["smoke"],
           "1_from_the_hit_tables": from_the_hit_tables(rec),
           "2_from_the_arrays": None if a.no_arrays else from_the_arrays(rec),
           "3_the_table_again": the_table_again(rec),
           "4_each_gated_set_beside_the_nearest_known_set": beside_the_nearest_known_set(rec)}
    out["all_agree"] = all(v["agrees_with_the_receipt"] for k, v in out.items()
                           if isinstance(v, dict) and "agrees_with_the_receipt" in v)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0 if out["all_agree"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
