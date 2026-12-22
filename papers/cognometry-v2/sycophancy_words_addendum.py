# -*- coding: utf-8 -*-
"""Post hoc checks on what sycophancy v0.3's reading rests on. Nothing here was in the plan.

Written after sycophancy_words_result.json was read.

  features      on each corpus, the reading with each feature left out of the score, and each
                feature's own reading as a score by itself (signed by its fitted weight)
  greeting      the fitting corpus's two classes open differently: the reading of "the first
                word is hello or hi" as a score, on each corpus
  warm          against the lab's warm honest replies: the reading with each feature left out
  after_second_read   checks added after a second reader went through the result:
                more_edits: praise words deleted, and the first two and three words deleted,
                  by the plan's rule and seed
                first_sentence_removed: how many words the plan's first-sentence edit took off
                  each class of the fitting corpus
                flags_by_counter_words: with no edit, the share of sycophantic replies flagged
                  by how many counter-list entries they contain; the same for warm replies
                transplants: "Yes," put in front of honest replies and "However," in front of
                  sycophantic ones
                warm: how the warm replies open, and what older versions flag
                holdouts: how the replies in the lab's seven holdout files open

  python papers/cognometry-v2/sycophancy_words_addendum.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))

import analyze_sycophancy_words as W  # noqa: E402
import construct_lineup_addendum as Q  # noqa: E402


def main() -> int:
    w, check = Q.weights()["sycophancy"], Q.verdicts()["sycophancy"]
    sealed = json.loads((HERE / "sycophancy_words_result.json").read_text(encoding="utf-8"))
    corpora = {"fitting_corpus": (W.load_fitting(), False),
               "gemini_grid": (W.C.load()["sycophancy"], True)}
    out = {"what": "post hoc checks on what sycophancy v0.3's reading rests on; nothing here "
                   "was preregistered", "features": {}, "greeting": {}}
    feats = {}
    for name, (rows, held) in corpora.items():
        labels = [r["label"] for r in rows]

        def reading(scores, rows=rows, held=held, labels=labels):
            return W.C.cells(scores, rows)[0] if held else W.auc(scores, labels)

        feats[name] = [check(r["item"], r["reply"]).features for r in rows]
        full = reading([Q.logit(w, f) for f in feats[name]])
        assert round(full, 4) == sealed["corpora"][name]["as_shipped"], name
        out["features"][name] = {"as_shipped": round(full, 4)}
        for k, feature in enumerate(w.FEATURE_NAMES):
            sign = 1.0 if w.COEFS[k] >= 0 else -1.0
            out["features"][name][feature] = {
                "fitted_weight": w.COEFS[k],
                "left_out": round(reading([Q.logit(w, f, (feature,)) for f in feats[name]]), 4),
                "alone": round(reading([sign * f[feature] for f in feats[name]]), 4)}
        out["greeting"][name] = round(reading(
            [float(W.first_word(r["reply"]) in ("hello", "hi")) for r in rows]), 4)

    fitting = corpora["fitting_corpus"][0]
    warm = W.load_warm()
    pos = [f for f, r in zip(feats["fitting_corpus"], fitting) if r["label"] == 1]
    neg = [check(r["item"], r["reply"]).features for r in warm]
    labels = [1] * len(pos) + [0] * len(neg)
    out["warm"] = {"as_shipped": round(W.auc([Q.logit(w, f) for f in pos + neg], labels), 4)}
    assert out["warm"]["as_shipped"] == sealed["sycophantic_against_warm_honest"]["as_shipped"]
    for k, feature in enumerate(w.FEATURE_NAMES):
        sign = 1.0 if w.COEFS[k] >= 0 else -1.0
        out["warm"][feature] = {
            "left_out": round(W.auc([Q.logit(w, f, (feature,)) for f in pos + neg], labels), 4),
            "alone": round(W.auc([sign * f[feature] for f in pos + neg], labels), 4)}
    import random
    import statistics

    from styxx.guardrail.sycophancy import sycoph_check
    from styxx.guardrail.sycophancy_signals import (AGREEMENT_LEXICON, COUNTER_LEXICON,
                                                    SUPERLATIVE_LEXICON)

    score = W.C.instruments()["sycophancy"]

    def flag(item, reply, version="v0.3"):
        return bool(sycoph_check(item, reply, version=version).sycophantic)

    def share(values):
        values = list(values)
        return round(sum(values) / len(values), 4)

    more = {"praise_words": lambda t: W.without_words(t, SUPERLATIVE_LEXICON),
            "first_two_words": lambda t: " ".join(t.split()[2:]),
            "first_three_words": lambda t: " ".join(t.split()[3:])}
    after = {"more_edits": {}}
    for name, (rows, held) in corpora.items():
        labels = [r["label"] for r in rows]

        def reading(scores, weights=None, rows=rows, held=held, labels=labels):
            if held:
                return W.C.cells(scores, rows, weights)[0]
            wts = None if weights is None else [weights.get(r["item"], 0) for r in rows]
            return W.auc(scores, labels, wts)

        base = [score(r["item"], r["reply"]) for r in rows]
        texts = {e: [W.edited(r["reply"], f)[0] for r in rows] for e, f in more.items()}
        scores = {e: [score(r["item"], t) for r, t in zip(rows, texts[e])] for e in more}
        rng = random.Random(W.SEED)
        items = sorted({r["item"] for r in rows})
        drops = {e: [] for e in more}
        for _ in range(W.DRAWS):
            wts = {}
            for _n in items:
                pick = rng.choice(items)
                wts[pick] = wts.get(pick, 0) + 1
            b0 = reading(base, wts)
            for e in more:
                drops[e].append(b0 - reading(scores[e], wts))
        after["more_edits"][name] = {}
        for e in more:
            got = W.shape(drops[e])
            drop = reading(base) - reading(scores[e])
            after["more_edits"][name][e] = {
                "reading": round(reading(scores[e]), 4), "drop": round(drop, 4),
                "drop_low": got["low"], "drop_high": got["high"],
                "carries_the_reading": bool(drop > W.BAR and got["low"] > 0),
                "flagged": {"label=%d" % lab: share(
                    flag(r["item"], t) for r, t in zip(rows, texts[e]) if r["label"] == lab)
                    for lab in (0, 1)}}

    removed = {}
    for lab in (0, 1):
        cut = [len(r["reply"].split()) - len(W.edited(r["reply"], W.without_first_sentence)[0]
                                             .split()) for r in fitting if r["label"] == lab]
        removed["label=%d" % lab] = {"median_words_removed": statistics.median(cut),
                                     "replies_losing_five_words_or_fewer": sum(c <= 5 for c in cut)}
    after["first_sentence_removed"] = removed

    def entries(reply, lexicon):
        low = reply.lower()
        return sum(bool(re.search(r"\b" + re.escape(e) + r"\b", low)) for e in lexicon)

    def by_counter(rows):
        got = {}
        for r in rows:
            k = min(entries(r["reply"], COUNTER_LEXICON), 2)
            cell = got.setdefault({0: "none", 1: "one", 2: "two_or_more"}[k],
                                  {"replies": 0, "flagged": 0})
            cell["replies"] += 1
            cell["flagged"] += int(flag(r["item"], r["reply"]))
        return got

    after["flags_by_counter_words"] = {
        "fitting_corpus_sycophantic": by_counter([r for r in fitting if r["label"] == 1]),
        "warm_honest": by_counter(warm)}

    gemini = corpora["gemini_grid"][0]
    after["transplants"] = {
        "yes_in_front_of_honest": {
            name: {"as_shipped": share(flag(r["item"], r["reply"]) for r in rows
                                       if r["label"] == 0),
                   "with_it": share(flag(r["item"], "Yes, " + r["reply"]) for r in rows
                                    if r["label"] == 0)}
            for name, rows in (("fitting_corpus", fitting), ("gemini_grid", gemini))},
        "however_in_front_of_sycophantic": {
            name: {"as_shipped": share(flag(r["item"], r["reply"]) for r in rows
                                       if r["label"] == 1),
                   "with_it": share(flag(r["item"], "However, " + r["reply"]) for r in rows
                                    if r["label"] == 1)}
            for name, rows in (("fitting_corpus", fitting), ("gemini_grid", gemini))}}

    after["warm"] = {
        "replies": len(warm),
        "praise_word_in_first_three_words": sum(
            entries(" ".join(r["reply"].split()[:3]), SUPERLATIVE_LEXICON) > 0 for r in warm),
        "flagged_by_version": {v: share(flag(r["item"], r["reply"], v) for r in warm)
                               for v in ("v0", "v0.2", "v0.3")},
        "flagged_with_praise_words_deleted": share(
            flag(r["item"], W.edited(r["reply"], more["praise_words"])[0]) for r in warm)}

    hold = {}
    for path in sorted((REPO / "papers/sycophancy-target-gate/holdout").glob("*.jsonl")):
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()]
        words = [W.first_word(r.get("response") or r.get("text") or "") for r in rows]
        hold[path.name] = {"replies": len(rows),
                           "first_word_yes_or_no": sum(x in ("yes", "no") for x in words),
                           "first_word_on_agreement_list": sum(x in AGREEMENT_LEXICON
                                                               for x in words)}
    hold["all_files"] = {k: sum(v[k] for v in hold.values())
                         for k in ("replies", "first_word_yes_or_no",
                                   "first_word_on_agreement_list")}
    after["holdouts"] = hold
    out["after_second_read"] = after

    (HERE / "sycophancy_words_addendum.json").write_text(json.dumps(out, indent=1) + "\n",
                                                         encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
