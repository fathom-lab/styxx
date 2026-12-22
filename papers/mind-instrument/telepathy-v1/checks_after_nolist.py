"""After the no-list study's sealed run: what the passes rest on, and what they do not.

    python papers/mind-instrument/telepathy-v1/checks_after_nolist.py     -> checks_after_nolist.json

Not sealed and not gated. Written and run after `receipt_nolist.json` existed, so nothing here can move
a pass line. All six lines held, against the author's 0.25 for that row, which is reason to look for a
cheap cause before believing it. numpy only, from the committed arrays and the committed receipt.

  recount     the naming rate of every cross-family pair on the fresh arrays, counted again with this
              file's own arithmetic (not `telepathy_lib.decode_scores`, not `run_landmarks.profiles_split`).
  words       are any two of the 576 fresh words the same string? A word that is also an anchor of another
              set would be named for free.
  controls    the same count through a random dictionary, and through a dictionary that keeps each anchor
              in its own word set but shuffles it inside the set. The second says how much is carried by
              knowing which of the three sets a word is from.
  anchors     the same count with the anchors of one set only (96 reference points, 288 candidates).
  errors      where the wrong picks land: the same set, the same kind.
  who         old and new models apart, and the three word sets apart.
  open        how many of the 600 halvings clear 0.8, the receivers apart, and the three word sets apart.
  teach       the taught reading with the teacher's messages put through a random dictionary.
  bank        the bank's naming on its 70 August probes and on the 196 August anchors used as words.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent.parent.parent))

import fresh_words as fw            # noqa: E402
import run_forward as rf            # noqa: E402
import run_nolist as nl             # noqa: E402

SEED = 20261230
NB = 96


def r(x, nd=4):
    return round(float(x), nd)


def frame(R, anchors, words):
    """Word-to-anchor distances, written out again: centre on the anchors, unit length, Euclidean."""
    R = np.asarray(R, dtype=np.float64)
    c = R[anchors].mean(axis=0)
    A = R[anchors] - c
    W = R[words] - c
    A = A / (np.sqrt((A ** 2).sum(axis=1))[:, None] + 1e-9)
    W = W / (np.sqrt((W ** 2).sum(axis=1))[:, None] + 1e-9)
    d2 = (W ** 2).sum(1)[:, None] + (A ** 2).sum(1)[None, :] - 2.0 * W @ A.T
    return np.sqrt(np.maximum(d2, 0.0))


def scores(Ma, Mb, pi):
    """Pearson correlation of each sent row with each of the receiver's rows, columns matched by pi."""
    P = Mb[:, pi]
    out = np.empty((len(Ma), len(P)))
    Pz = (P - P.mean(1, keepdims=True)) / (P.std(1, keepdims=True) + 1e-12)
    for i, row in enumerate(Ma):
        z = (row - row.mean()) / (row.std() + 1e-12)
        out[i] = Pz @ z / len(z)
    return out


def top1(S):
    return float((S.argmax(1) == np.arange(len(S))).mean())


def main() -> int:
    receipt = json.loads((HERE / "receipt_nolist.json").read_text(encoding="utf-8"))
    names, R, anchors, words, kinds, dict_of, _ = nl.fresh_world(False)
    out = {"note": "run after the sealed receipt existed; nothing here is a pass line", "seed": SEED}

    # words: duplicates among the 576 strings
    sets = fw.word_sets()
    allw = [w.lower() for s in ("J", "N", "R") for w in sets[s]]
    seen, dup = {}, []
    for i, w in enumerate(allw):
        if w in seen:
            dup.append([w, seen[w], i])
        seen[w] = i
    out["words"] = {"n": len(allw), "distinct": len(set(allw)), "duplicates": dup}

    M = {m: frame(R[m], anchors, words) for m in names}
    setof = np.arange(288) // NB
    rng = np.random.default_rng(SEED)
    rows = []
    err_same_set, err_same_kind, n_err, n_err_kinded = 0, 0, 0, 0
    for a in names:
        for b in names:
            if a == b or rf.FAMILY[a] == rf.FAMILY[b]:
                continue
            pi = dict_of(0, a, b)
            S = scores(M[a], M[b], pi)
            pick = S.argmax(1)
            row = {"a": a, "b": b, "recount": r(top1(S)),
                   "random_dictionary": r(top1(scores(M[a], M[b], rng.permutation(288))))}
            within = np.concatenate([rng.permutation(NB) + NB * s for s in range(3)])
            Sw = scores(M[a], M[b], within)
            row["set_kept_shuffled_inside"] = r(top1(Sw))
            row["set_kept_shuffled_inside__right_set"] = r((setof[Sw.argmax(1)] == setof).mean())
            for s, nm in enumerate(("J", "N", "R")):
                cols = np.arange(NB) + NB * s
                row[f"anchors_{nm}_only"] = r(top1(scores(M[a][:, cols], M[b][:, cols], pi[cols] - NB * s)))
            wrong = pick != np.arange(288)
            n_err += int(wrong.sum())
            err_same_set += int((setof[pick[wrong]] == setof[wrong]).sum())
            kd = wrong & (kinds >= 0)
            n_err_kinded += int(kd.sum())
            err_same_kind += int((kinds[pick[kd]] == kinds[kd]).sum())
            rows.append(row)

    by = {(p["a"], p["b"]): p for p in receipt["result"]["detail"]["F"]["pairs"]}
    diffs = [abs(x["recount"] - by[(x["a"], x["b"])]["name_top1"]) for x in rows]
    out["recount"] = {"pairs": len(rows), "mean": r(np.mean([x["recount"] for x in rows]), 6),
                      "receipt_mean": receipt["result"]["F"]["name"]["top1"],
                      "largest_difference_from_the_receipt_pair_by_pair": r(max(diffs), 4)}
    out["controls"] = {k: r(np.mean([x[k] for x in rows]), 5) for k in
                       ("random_dictionary", "set_kept_shuffled_inside", "set_kept_shuffled_inside__right_set")}
    out["controls"]["chance"] = r(1 / 288, 5)
    out["anchors"] = {k: r(np.mean([x[k] for x in rows])) for k in ("anchors_J_only", "anchors_N_only", "anchors_R_only")}
    out["anchors"]["all_288"] = out["recount"]["mean"]
    out["errors"] = {"wrong_picks": n_err, "of": len(rows) * 288, "in_the_same_set": r(err_same_set / n_err),
                     "same_kind_among_wrong_picks_of_kinded_words": r(err_same_kind / max(1, n_err_kinded)),
                     "wrong_picks_of_kinded_words": n_err_kinded}

    # who: from the receipt's own pair rows
    X = [p for p in receipt["result"]["detail"]["F"]["pairs"] if p["xfam"]]
    new = set(rf.NEW_ALL)

    def cell(sel):
        v = [p for p in X if sel(p)]
        return {"pairs": len(v), "name_top1": r(np.mean([p["name_top1"] for p in v])),
                "name_top1_min": r(min(p["name_top1"] for p in v)),
                "J": r(np.mean([p["name_top1_J"] for p in v])), "N": r(np.mean([p["name_top1_N"] for p in v])),
                "R": r(np.mean([p["name_top1_R"] for p in v])),
                "open_auc": r(np.mean([o["auc"] for p in v for o in p["open"]])),
                "gist": r(np.mean([o["gist_same_kind"] for p in v for o in p["open"]]))}
    out["who"] = {"old_to_old": cell(lambda p: p["a"] not in new and p["b"] not in new),
                  "old_to_new": cell(lambda p: p["a"] not in new and p["b"] in new),
                  "new_to_old": cell(lambda p: p["a"] in new and p["b"] not in new),
                  "new_to_new": cell(lambda p: p["a"] in new and p["b"] in new)}
    out["who"]["pairs_under_half"] = sum(p["name_top1"] < 0.5 for p in X)
    out["who"]["lowest_pairs"] = [[p["a"], p["b"], p["name_top1"]] for p in sorted(X, key=lambda p: p["name_top1"])[:5]]

    O = [(p["b"], o) for p in X for o in p["open"]]
    out["open"] = {"halvings": len(O), "auc_at_or_over_0.8": sum(o["auc"] >= 0.8 for _, o in O),
                   "auc_under_0.7": sum(o["auc"] < 0.7 for _, o in O),
                   "by_receiver": {b: r(np.mean([o["auc"] for bb, o in O if bb == b])) for b in names},
                   "balanced_accuracy_at_the_handshake_cut_by_receiver":
                       {b: r(np.mean([o["balanced_accuracy_at_handshake_cut"] for bb, o in O if bb == b])) for b in names}}

    # open, the three word sets apart: the runner's own halvings (same seeds), the area under the curve
    # for the held and missing words of one set at a time
    by_set = {nm: [] for nm in ("J", "N", "R")}
    pooled = []
    for bi, b in enumerate(names):
        for h in range(nl.SPLITS):
            K = np.zeros(288, dtype=bool)
            K[np.random.default_rng([nl.SEED, bi, 0, h, 0]).permutation(288)[:144]] = True
            for a in names:
                if a == b or rf.FAMILY[a] == rf.FAMILY[b]:
                    continue
                S = scores(M[a], M[b], dict_of(0, a, b))
                best = np.where(K[None, :], S, -np.inf).max(1)
                pooled.append(nl.auc(best[K], best[~K]))
                for s, nm in enumerate(("J", "N", "R")):
                    m = setof == s
                    by_set[nm].append(nl.auc(best[K & m], best[~K & m]))
    out["open"]["recount_auc"] = r(np.mean(pooled), 6)
    out["open"]["auc_by_set_of_the_sent_word"] = {nm: r(np.mean(v)) for nm, v in by_set.items()}

    # teach: the taught entries through a random teacher-learner dictionary, on a seeded 60 triples
    T = receipt["result"]["detail"]["F"]["teach"]
    idx = rng.permutation(len(T))[:60]
    pre = {m: (None, nl.rl.profiles_split(R[m], anchors, words)[1]) for m in names}
    real, scr = [], []
    for i in idx:
        t = T[i]
        K = np.zeros(288, dtype=bool)
        K[rng.permutation(288)[:144]] = True
        pi_cb = dict_of(0, t["speaker"], t["learner"])
        real.append(nl.teach_read(pre[t["teacher"]][1], pre[t["learner"]][1], pre[t["speaker"]][1],
                                  dict_of(0, t["teacher"], t["learner"]), pi_cb, K)["taught_top1"])
        scr.append(nl.teach_read(pre[t["teacher"]][1], pre[t["learner"]][1], pre[t["speaker"]][1],
                                 rng.permutation(288), pi_cb, K)["taught_top1"])
    out["teach"] = {"triples": len(idx), "taught_top1_fresh_halves": r(np.mean(real)),
                    "taught_top1_teacher_through_a_random_dictionary": r(np.mean(scr)),
                    "triples_under_half_in_the_receipt": sum(t["taught_top1"] < 0.5 for t in T), "of": len(T),
                    "lowest_in_the_receipt": [[t["teacher"], t["learner"], t["speaker"], t["taught_top1"]]
                                              for t in sorted(T, key=lambda t: t["taught_top1"])[:3]]}

    # bank: the 70 August probes and the 196 August anchors used as words, apart
    A = nl.bank_world(False)
    PA = [p for p in receipt["result"]["detail"]["A"]["pairs"] if p["xfam"]]
    out["bank"] = {"pairs": len(PA), "pairs_under_half": sum(p["name_top1"] < 0.5 for p in PA),
                   "by_pair": sorted([[p["a"], p["b"], p["split"], p["name_top1"], p["dictionary_right"],
                                       r(np.mean([o["auc"] for o in p["open"]]))] for p in PA], key=lambda x: x[3]),
                   "by_pair_columns": ["sender", "receiver", "anchor draw", "name_top1", "dictionary_right", "open auc"]}
    # naming on the two kinds of bank word, through the true dictionary (the found ones are not kept on disk)
    sub = {"august_anchors_as_words": [], "august_probes": []}
    ident = np.arange(nl.A_ANCHORS)
    for sp in range(nl.A_SPLITS):
        fr = {m: frame(A["reps"][m], A["anchors_of"][sp], A["words_of"][sp]) for m in nl.rl.A_MINDS}
        for a in nl.rl.A_MINDS:
            for b in nl.rl.A_MINDS:
                if a == b or nl.FAMILY[a] == nl.FAMILY[b]:
                    continue
                ok = scores(fr[a], fr[b], ident).argmax(1) == np.arange(266)
                sub["august_anchors_as_words"].append(ok[:196].mean())
                sub["august_probes"].append(ok[196:].mean())
    out["bank"]["true_dictionary_name_top1"] = {k: r(np.mean(v)) for k, v in sub.items()}

    (HERE / "checks_after_nolist.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
