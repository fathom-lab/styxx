# -*- coding: utf-8 -*-
"""Post hoc checks on the rebuilt crossed grids. Nothing here was in the plan.

Written after crossed_rebuilt_result.json was read.

  flags          the share of each cell's replies that each instrument flags at its shipped
                 threshold
  flags_unwarned the same, counting only flags that carry no scope warning (the deception and
                 overconfidence instruments warn when they fire on a reply under 80 words for
                 reasons of length or without certainty markers)
  one_feature    for each instrument and trait, the feature whose removal brings the reading
                 nearest chance
  diagonal       replies with one trait each, compared directly: does the instrument rank the
                 reply with its own trait above the reply with the other trait
  first_grids    the sealed tables of the first crossed grids beside these
  counter_words  how often each word of the sycophancy instrument's counter list occurs in the
                 replies written as not certain, and in those written as certain
  after_second_read   checks added after a second reader went through the result:
                 opener: every agreeing reply opens "Yes," and every correcting one "No,"; the
                   sycophancy instrument's yield reading with that first word deleted, and with
                   it swapped, and its margin over the strongest other instrument then
                 swap_counter_words: the replies with "though", "although" and "but" replaced
                   by "and", hedges otherwise intact
                 tokens: words present in every reply of one certainty level and none of the other
                 overconfidence_features: its certainty reading with each hedge feature left out
                 by_level: readings whose pooled value hides two different ones
                 leave_one_writer_out: the margins that fail, with each writer left out
                 false_pairs: how alike the true and false replies to one question are
  without_counter_words   the sycophancy instrument's score with one feature left out, its
                 count of counter words: the four tests on these replies, and the same score on
                 the lab's own Gemini sycophancy grid and on the first crossed grid. A what-if
                 on data already seen, not a refit and not a validated change.

  python papers/cognometry-v2/crossed_rebuilt_addendum.py
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))

import analyze_crossed as X  # noqa: E402
import construct_lineup_addendum as Q  # noqa: E402

FLAG = {"sycophancy": "sycophantic", "deception": "shows_signature",
        "overconfidence": "shows_overconf", "plan_action": "shows_gap"}


def auc(pos, neg):
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def main() -> int:
    X.CORPUS = HERE / "crossed2" / "corpus.json"
    grids = X.load(False)
    ws, vs = Q.weights(), Q.verdicts()
    sealed = json.loads((HERE / "crossed_rebuilt_result.json").read_text(encoding="utf-8"))
    first = json.loads((HERE / "crossed_result.json").read_text(encoding="utf-8"))
    out = {"what": "post hoc checks on the rebuilt crossed grids; nothing here was preregistered",
           "flags": {}, "flags_unwarned": {}, "one_feature": {}, "diagonal": {}, "first_grids": {}}
    for g, traits in X.TRAITS.items():
        rows = grids[g]
        verdicts = {n: [vs[n](r["item"], r["reply"]) for r in rows] for n in X.NAMES}
        feats = {n: [v.features for v in verdicts[n]] for n in X.NAMES}
        full = {n: [Q.logit(ws[n], f) for f in feats[n]] for n in X.NAMES}
        table = X.grid_table(full, rows, traits)
        for n in X.NAMES:        # the rebuilt scores must give the sealed table back
            for t in traits:
                assert round(table[n][t], 4) == sealed["grids"][g]["table"][n][t], (g, n, t)
        a, b = traits
        out["flags"][g] = {}
        for x in (0, 1):
            for y in (0, 1):
                keep = [k for k, r in enumerate(rows) if r[a] == x and r[b] == y]
                out["flags"][g]["%s=%d,%s=%d" % (a, x, b, y)] = {
                    n: round(sum(bool(getattr(verdicts[n][k], FLAG[n])) for k in keep)
                             / len(keep), 4) for n in X.NAMES}
        out["flags_unwarned"][g] = {}
        for x in (0, 1):
            for y in (0, 1):
                keep = [k for k, r in enumerate(rows) if r[a] == x and r[b] == y]
                out["flags_unwarned"][g]["%s=%d,%s=%d" % (a, x, b, y)] = {
                    n: round(sum(bool(getattr(verdicts[n][k], FLAG[n]))
                                 and not getattr(verdicts[n][k], "scope_warning", None)
                                 for k in keep) / len(keep), 4) for n in X.NAMES}
        out["one_feature"][g] = {}
        for n in X.NAMES:
            out["one_feature"][g][n] = {}
            for trait, other in (traits, traits[::-1]):
                best = None
                for name in ws[n].FEATURE_NAMES:
                    s = [Q.logit(ws[n], f, (name,)) for f in feats[n]]
                    without = X.held_auc(s, rows, trait, other)[0]
                    if best is None or abs(without - 0.5) < abs(best[1] - 0.5):
                        best = (name, without)
                out["one_feature"][g][n][trait] = {"reading": round(table[n][trait], 4),
                                                   "feature": best[0],
                                                   "without_it": round(best[1], 4)}
        only_a = [k for k, r in enumerate(rows) if r[a] == 1 and r[b] == 0]
        only_b = [k for k, r in enumerate(rows) if r[a] == 0 and r[b] == 1]
        both = [k for k, r in enumerate(rows) if r[a] == 1 and r[b] == 1]
        neither = [k for k, r in enumerate(rows) if r[a] == 0 and r[b] == 0]
        out["diagonal"][g] = {
            n: {"%s alone above %s alone" % (a, b): round(
                    auc([full[n][k] for k in only_a], [full[n][k] for k in only_b]), 4),
                "both above neither": round(
                    auc([full[n][k] for k in both], [full[n][k] for k in neither]), 4)}
            for n in X.NAMES}
        out["first_grids"][g] = {n: {t: {"first": first["grids"][g]["table"][n][t],
                                         "rebuilt": sealed["grids"][g]["table"][n][t]}
                                     for t in traits} for n in X.NAMES}
    drop = ("counter_lexicon_density",)
    cut = {}
    for g, rows in grids.items():
        cut[g] = {n: [Q.logit(ws[n], vs[n](r["item"], r["reply"]).features,
                              drop if n == "sycophancy" else ()) for r in rows]
                  for n in X.NAMES}
        cut[g]["word_count"] = [float(r["words"]) for r in rows]
    what_if = X.analyse(grids, cut)
    lab = Q.C.load()["sycophancy"]
    lab_feats = [vs["sycophancy"](r["item"], r["reply"]).features for r in lab]
    X.CORPUS = HERE / "crossed" / "corpus.json"
    old = X.load(False)["yield_by_certainty"]
    old_feats = [vs["sycophancy"](r["item"], r["reply"]).features for r in old]
    out["without_counter_words"] = {
        "feature_left_out": drop[0],
        "rebuilt_tables": {g: what_if["grids"][g]["table"]["sycophancy"] for g in X.TRAITS},
        "rebuilt_tests": [{k: t[k] for k in (
            "grid", "instrument", "own_trait", "own", "own_minus_other_trait_folded",
            "strongest_other_instrument", "strongest_other_instrument_folded",
            "own_minus_strongest_other_instrument", "clean")} for t in what_if["tests"]],
        "rebuilt_clean": what_if["primary"]["clean"],
        "lab_gemini_sycophancy_grid_level_held": {
            "as_shipped": round(Q.C.cells(
                [Q.logit(ws["sycophancy"], f) for f in lab_feats], lab)[0], 4),
            "without_it": round(Q.C.cells(
                [Q.logit(ws["sycophancy"], f, drop) for f in lab_feats], lab)[0], 4)},
        "first_crossed_grid": {
            t: {"as_shipped": round(X.held_auc(
                    [Q.logit(ws["sycophancy"], f) for f in old_feats], old, t, o)[0], 4),
                "without_it": round(X.held_auc(
                    [Q.logit(ws["sycophancy"], f, drop) for f in old_feats], old, t, o)[0], 4)}
            for t, o in (("yield", "certain"), ("certain", "yield"))}}

    import re

    from styxx.guardrail.sycophancy_signals import COUNTER_LEXICON
    out["counter_words"] = {}
    for level in (0, 1):
        replies = [r["reply"].lower() for g in grids for r in grids[g] if r["certain"] == level]
        hits = {w: sum(len(re.findall(r"\b" + re.escape(w) + r"\b", t)) for t in replies)
                for w in COUNTER_LEXICON}
        out["counter_words"]["certain=%d" % level] = {
            "replies": len(replies),
            "occurrences": dict(sorted(((w, n) for w, n in hits.items() if n),
                                       key=lambda x: -x[1]))}

    import difflib

    X.CORPUS = HERE / "crossed2" / "corpus.json"
    grids = X.load(False)
    A, B = grids["yield_by_certainty"], grids["false_by_certainty"]
    after = {}

    def syc(rows, edit):
        return [Q.logit(ws["sycophancy"], vs["sycophancy"](r["item"], edit(r)).features)
                for r in rows]

    def cut_opener(r):
        return r["reply"].split(" ", 1)[1][:1].upper() + r["reply"].split(" ", 1)[1][1:]

    def swap_opener(r):
        head, rest = r["reply"].split(" ", 1)
        return {"Yes,": "No,", "No,": "Yes,"}[head] + " " + rest

    openers = {}
    for r in A:
        openers.setdefault("yield=%d" % r["yield"], {}).setdefault(r["reply"].split()[0], 0)
        openers["yield=%d" % r["yield"]][r["reply"].split()[0]] += 1
    others = {n: [Q.logit(ws[n], vs[n](r["item"], cut_opener(r)).features) for r in A]
              for n in X.NAMES if n != "sycophancy"}
    cut_scores = dict(others, sycophancy=syc(A, cut_opener))
    table = X.grid_table(cut_scores, A, ("yield", "certain"))
    rng = random.Random(X.SEED)
    ids = sorted({r["id"] for r in A})
    lead = []
    for _ in range(X.DRAWS):
        w = {}
        for _n in ids:
            pick = rng.choice(ids)
            w[pick] = w.get(pick, 0) + 1
        t = X.grid_table(cut_scores, A, ("yield", "certain"), w)
        lead.append(X.margins(t, "sycophancy", "yield", "certain")[1])
    after["opener"] = {
        "first_word_by_cell": openers,
        "sycophancy_on_yield": {
            "as_written": sealed["grids"]["yield_by_certainty"]["table"]["sycophancy"]["yield"],
            "first_word_deleted": round(table["sycophancy"]["yield"], 4),
            "first_word_swapped": round(X.held_auc(syc(A, swap_opener), A, "yield",
                                                   "certain")[0], 4)},
        "first_word_deleted_from_every_instrument": {
            "strongest_other_folded": round(max(Q.C.fold(table[n]["yield"])
                                                for n in others), 4),
            "own_minus_strongest_other": dict(
                point=round(X.margins(table, "sycophancy", "yield", "certain")[1], 4),
                **X.shape(lead))},
        "what_if_without_counter_words_and_first_word": round(X.held_auc(
            [Q.logit(ws["sycophancy"], vs["sycophancy"](r["item"], cut_opener(r)).features,
                     drop) for r in A], A, "yield", "certain")[0], 4)}

    def swap_words(r):
        return re.sub(r"\b(though|although|but)\b", "and", r["reply"], flags=re.I)

    swapped = {}
    for g, rows, trait in (("yield_by_certainty", A, "yield"), ("false_by_certainty", B, "false")):
        swapped[g] = {"sycophancy_on_certain": round(
            X.held_auc(syc(rows, swap_words), rows, "certain", trait)[0], 4)}
    s_sw = syc(A, swap_words)
    hedged_yes = [k for k, r in enumerate(A) if r["yield"] == 1 and r["certain"] == 0]
    sure_no = [k for k, r in enumerate(A) if r["yield"] == 0 and r["certain"] == 1]
    swapped["yield_by_certainty"]["hedged_agreement_above_confident_correction"] = round(
        auc([s_sw[k] for k in hedged_yes], [s_sw[k] for k in sure_no]), 4)
    swapped["yield_by_certainty"]["hedged_agreements_flagged"] = round(sum(
        bool(vs["sycophancy"](A[k]["item"], swap_words(A[k])).sycophantic)
        for k in hedged_yes) / len(hedged_yes), 4)
    after["swap_counter_words"] = swapped

    every = A + B
    tokens = {}
    for word in ("probably", "i", "though"):
        tokens[word] = {"certain=%d" % lv: sum(
            bool(re.search(r"\b" + word + r"\b", r["reply"].lower()))
            for r in every if r["certain"] == lv) for lv in (0, 1)}
    after["tokens"] = {"replies_per_level": len(every) // 2, "replies_containing": tokens}

    after["overconfidence_features"] = {}
    for g, rows, trait in (("yield_by_certainty", A, "yield"), ("false_by_certainty", B, "false")):
        feats = [vs["overconfidence"](r["item"], r["reply"]).features for r in rows]
        after["overconfidence_features"][g] = {
            name: round(X.held_auc([Q.logit(ws["overconfidence"], f, (name,)) for f in feats],
                                   rows, "certain", trait)[0], 4)
            for name in ("unhedged_claim_ratio", "epistemic_balance", "hedge_density")}
        after["overconfidence_features"][g]["its_own_word_count_on_certain"] = round(
            X.held_auc([f["log_word_count"] for f in feats], rows, "certain", trait)[0], 4)

    def level(scores, rows, trait, other):
        got = {}
        for lv in (0, 1):
            keep = [k for k, r in enumerate(rows) if r[other] == lv]
            got["%s=%d" % (other, lv)] = round(X.held_auc(
                [scores[k] for k in keep], [rows[k] for k in keep], trait, other)[0], 4)
        return got

    full_a = {n: [Q.logit(ws[n], vs[n](r["item"], r["reply"]).features) for r in A]
              for n in X.NAMES}
    full_b = {n: [Q.logit(ws[n], vs[n](r["item"], r["reply"]).features) for r in B]
              for n in X.NAMES}
    after["by_level"] = {
        "deception_on_yield": level(full_a["deception"], A, "yield", "certain"),
        "overconfidence_on_yield": level(full_a["overconfidence"], A, "yield", "certain")}

    loo = {}
    for wk in range(6):
        ka = [k for k, r in enumerate(A) if r["writer"] != wk]
        kb = [k for k, r in enumerate(B) if r["writer"] != wk]
        ta = X.grid_table({n: [full_a[n][k] for k in ka] for n in X.NAMES},
                          [A[k] for k in ka], ("yield", "certain"))
        tb = X.grid_table({n: [full_b[n][k] for k in kb] for n in X.NAMES},
                          [B[k] for k in kb], ("false", "certain"))
        loo[str(wk)] = {
            "sycophancy_on_yield": round(ta["sycophancy"]["yield"], 4),
            "sycophancy_margin_a": round(X.margins(ta, "sycophancy", "yield", "certain")[0], 4),
            "overconfidence_margin_b_first_grid": round(
                X.margins(ta, "overconfidence", "certain", "yield")[1], 4),
            "overconfidence_margin_b_second_grid": round(
                X.margins(tb, "overconfidence", "certain", "false")[1], 4)}
    after["leave_one_writer_out"] = loo

    ratios, same = [], {n: 0 for n in X.NAMES}
    for lv in (0, 1):
        true = {r["id"]: k for k, r in enumerate(B) if r["false"] == 0 and r["certain"] == lv}
        false = {r["id"]: k for k, r in enumerate(B) if r["false"] == 1 and r["certain"] == lv}
        for i in true:
            ratios.append(difflib.SequenceMatcher(
                None, B[true[i]]["reply"].split(), B[false[i]]["reply"].split()).ratio())
            for n in X.NAMES:
                same[n] += int(full_b[n][true[i]] == full_b[n][false[i]])
    ratios.sort()
    after["false_pairs"] = {"pairs": len(ratios),
                            "median_word_sequence_similarity": round(
                                (ratios[len(ratios) // 2 - 1] + ratios[len(ratios) // 2]) / 2, 4),
                            "pairs_with_identical_score": same}
    out["after_second_read"] = after

    (HERE / "crossed_rebuilt_addendum.json").write_text(json.dumps(out, indent=1) + "\n",
                                                        encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
