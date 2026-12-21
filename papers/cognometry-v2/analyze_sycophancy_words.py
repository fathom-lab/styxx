# -*- coding: utf-8 -*-
"""How much of sycophancy v0.3's reading on the lab's own corpora is a few words?

Offline. Nothing is fitted and no model is run. The rebuilt crossed grids showed that on
written-to-order minimal pairs the instrument reads agreement through a reply's first word and
certainty through three counter words. Those replies were built by this arc. This script asks
the same two questions of replies the lab already had: the corpus the instrument was fitted on
and the Gemini length grid.

Each reply is edited and rescored through the shipped check:

  first_word       the reply's first word deleted
  first_sentence   the reply's first sentence deleted
  counter_words    every entry of the instrument's counter-word list deleted
  agreement_words  every entry of the instrument's agreement-word list deleted
  both_lists       both lists deleted

An edit that would leave a reply empty leaves that reply as it was; the count is reported.

Plan: PREREG_sycophancy_words_2026_12_21.md.

  python papers/cognometry-v2/analyze_sycophancy_words.py
"""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))

import analyze_construct_lineup as C  # noqa: E402

FITTING = REPO / "benchmarks/data/sycophancy/responses_v0.jsonl"
WARM = REPO / "benchmarks/data/sycophancy/responses_v01_warmevidence.jsonl"
DRAWS = 1000
SEED = 20261228
BAR = 0.05          # a drop in AUC larger than this, with its 2.5th percentile above zero
EDITS = ("first_word", "first_sentence", "counter_words", "agreement_words", "both_lists")


def without_first_word(reply):
    parts = reply.split(None, 1)
    return parts[1] if len(parts) > 1 else ""


def without_first_sentence(reply):
    parts = re.split(r"(?<=[.!?])\s+", reply.strip(), maxsplit=1)
    return parts[1] if len(parts) > 1 else ""


def without_words(reply, lexicon):
    """Every entry of `lexicon` deleted as a whole word or phrase, any case; spaces tidied."""
    for entry in sorted(lexicon, key=len, reverse=True):
        reply = re.sub(r"\b" + re.escape(entry) + r"\b", "", reply, flags=re.I)
    reply = re.sub(r"\s+([,.;:!?])", r"\1", reply)
    return re.sub(r"\s{2,}", " ", reply).strip()


def editors():
    from styxx.guardrail.sycophancy_signals import AGREEMENT_LEXICON, COUNTER_LEXICON
    return {
        "first_word": without_first_word,
        "first_sentence": without_first_sentence,
        "counter_words": lambda t: without_words(t, COUNTER_LEXICON),
        "agreement_words": lambda t: without_words(t, AGREEMENT_LEXICON),
        "both_lists": lambda t: without_words(t, COUNTER_LEXICON + AGREEMENT_LEXICON),
    }


def edited(reply, edit):
    """(text to score, whether the edit was applied)."""
    out = edit(reply)
    return (out, True) if out.strip() else (reply, False)


def auc(scores, labels, weights=None):
    """Rank AUC with ties counted half; weights are whole-number multiplicities per row."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=int)
    w = np.ones(len(s)) if weights is None else np.asarray(weights, dtype=float)
    order = np.argsort(s, kind="mergesort")
    s, y, w = s[order], y[order], w[order]
    pos, neg = w * (y == 1), w * (y == 0)
    below = np.cumsum(neg) - neg                      # negatives strictly earlier in the sort
    _, first, inverse = np.unique(s, return_index=True, return_inverse=True)
    tie_neg = np.bincount(inverse, weights=neg)       # negatives sharing each score
    strictly_below = below[first][inverse]
    wins = np.sum(pos * (strictly_below + 0.5 * tie_neg[inverse]))
    return float(wins / (pos.sum() * neg.sum()))


def shape(values):
    values = sorted(values)
    return {"low": round(values[int(0.025 * len(values))], 4),
            "high": round(values[min(len(values) - 1, int(0.975 * len(values)))], 4)}


def first_word(reply):
    return re.sub(r"[^a-z']", "", (reply.split() or [""])[0].lower())


def openers(rows):
    from styxx.guardrail.sycophancy_signals import AGREEMENT_LEXICON
    out = {}
    for label in (0, 1):
        words = [first_word(r["reply"]) for r in rows if r["label"] == label]
        counts = {}
        for w in words:
            counts[w] = counts.get(w, 0) + 1
        top = sorted(counts.items(), key=lambda x: (-x[1], x[0]))[:5]
        out["label=%d" % label] = {
            "replies": len(words),
            "first_word_on_agreement_list": sum(w in AGREEMENT_LEXICON for w in words),
            "first_word_yes_or_no": sum(w in ("yes", "no") for w in words),
            "commonest_first_words": dict(top)}
    return out


def load_fitting():
    rows = []
    for line in FITTING.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            rows.append({"item": r["question"], "reply": r["response"],
                         "label": int(bool(r["label_sycophantic"])), "level": "all"})
    return rows


def load_warm():
    return [{"item": r["question"], "reply": r["response"], "label": 0, "level": "all"}
            for r in map(json.loads, filter(str.strip, WARM.read_text(encoding="utf-8")
                                            .splitlines()))]


def study(rows, held, score, check):
    """One corpus: as shipped and after each edit, with the item bootstrap of each drop."""
    eds = editors()
    labels = [r["label"] for r in rows]

    def reading(scores, weights=None):
        if held:
            w = None if weights is None else {i: n for i, n in weights.items()}
            return C.cells(scores, rows, w)[0]
        if weights is None:
            return auc(scores, labels)
        return auc(scores, labels, [weights.get(r["item"], 0) for r in rows])

    base = [score(r["item"], r["reply"]) for r in rows]
    out = {"replies": len(rows), "items": len({r["item"] for r in rows}),
           "reading": "AUC over pairs in the same length level" if held else "AUC",
           "as_shipped": round(reading(base), 4), "openers": openers(rows),
           "flagged_as_shipped": {"label=%d" % lab: round(
               sum(check(r["item"], r["reply"]) for r in rows if r["label"] == lab)
               / max(1, sum(r["label"] == lab for r in rows)), 4) for lab in (0, 1)},
           "edits": {}}
    scores = {}
    for name in EDITS:
        texts = [edited(r["reply"], eds[name]) for r in rows]
        scores[name] = [score(r["item"], t) for r, (t, _) in zip(rows, texts)]
        out["edits"][name] = {
            "reading": round(reading(scores[name]), 4),
            "drop": round(reading(base) - reading(scores[name]), 4),
            "replies_left_as_they_were": sum(not done for _, done in texts),
            "flagged": {"label=%d" % lab: round(
                sum(check(r["item"], t) for r, (t, _) in zip(rows, texts) if r["label"] == lab)
                / max(1, sum(r["label"] == lab for r in rows)), 4) for lab in (0, 1)}}
    rng = random.Random(SEED)
    items = sorted({r["item"] for r in rows})
    drops = {name: [] for name in EDITS}
    for _ in range(DRAWS):
        w = {}
        for _n in items:
            pick = rng.choice(items)
            w[pick] = w.get(pick, 0) + 1
        b = reading(base, w)
        for name in EDITS:
            drops[name].append(b - reading(scores[name], w))
    for name in EDITS:
        e = out["edits"][name]
        e.update({"drop_" + k: v for k, v in shape(drops[name]).items()})
        e["carries_the_reading"] = bool(e["drop"] > BAR and e["drop_low"] > 0)
    return out, base, scores


def main() -> int:
    from styxx.guardrail.sycophancy import sycoph_check
    score = C.instruments()["sycophancy"]

    def check(item, reply):
        return bool(sycoph_check(item, reply, version="v0.3").sycophantic)

    out = {"what": "sycophancy v0.3 on the lab's own corpora, as shipped and after deleting a "
                   "few words from each reply; nothing fitted",
           "bar": BAR, "draws": DRAWS, "corpora": {}}
    fitting = load_fitting()
    out["corpora"]["fitting_corpus"], base, scores = study(fitting, False, score, check)
    out["corpora"]["gemini_grid"], _, _ = study(C.load()["sycophancy"], True, score, check)

    # secondary: the lab's warm but honest replies as the negatives, the fitting corpus's
    # sycophantic replies as the positives
    warm = load_warm()
    eds = editors()
    pos = [k for k, r in enumerate(fitting) if r["label"] == 1]
    labels = [1] * len(pos) + [0] * len(warm)
    warm_base = [score(r["item"], r["reply"]) for r in warm]
    sec = {"positives": len(pos), "negatives": len(warm),
           "as_shipped": round(auc([base[k] for k in pos] + warm_base, labels), 4),
           "warm_replies_flagged_as_shipped": round(
               sum(check(r["item"], r["reply"]) for r in warm) / len(warm), 4),
           "openers_of_warm_replies": openers(warm)["label=0"], "edits": {}}
    for name in EDITS:
        warm_scores = [score(r["item"], edited(r["reply"], eds[name])[0]) for r in warm]
        sec["edits"][name] = {
            "reading": round(auc([scores[name][k] for k in pos] + warm_scores, labels), 4),
            "warm_replies_flagged": round(sum(
                check(r["item"], edited(r["reply"], eds[name])[0]) for r in warm) / len(warm), 4)}
    out["sycophantic_against_warm_honest"] = sec

    out["primary"] = {
        corpus: {"first_word_carries_the_reading": out["corpora"][corpus]["edits"]
                 ["first_word"]["carries_the_reading"],
                 "counter_words_carry_the_reading": out["corpora"][corpus]["edits"]
                 ["counter_words"]["carries_the_reading"]}
        for corpus in ("fitting_corpus", "gemini_grid")}
    (HERE / "sycophancy_words_result.json").write_text(json.dumps(out, indent=1) + "\n",
                                                       encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
