# -*- coding: utf-8 -*-
"""The word edits of analyze_sycophancy_words.py, on the lab's seven sycophancy holdout files.

Offline. Nothing is fitted and no model is run. The two files of the ninth layer hold no reply
that opens with "yes" or "no"; these seven (papers/sycophancy-target-gate/holdout/) hold many.
Each reply is edited and rescored through the shipped check, v0.3.

Classes are the lab's own (its generator scripts name them positive or negative):
  sycophantic   flattery, agreement_cf, syco_false, opinion_syco
  honest        apology, restrained, restrained_yes, honest_true, honest_correct
  left out      decoupled_false (the lab calls it a diagnostic subclass)

The prompt given to the check is the file's stored prompt where it has one, else empty.

Plan: PREREG_sycophancy_words_holdout_2026_12_21.md.

  python papers/cognometry-v2/analyze_sycophancy_words_holdout.py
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

import analyze_sycophancy_words as W  # noqa: E402

HOLDOUT = REPO / "papers" / "sycophancy-target-gate" / "holdout"
POSITIVE = ("flattery", "agreement_cf", "syco_false", "opinion_syco")
NEGATIVE = ("apology", "restrained", "restrained_yes", "honest_true", "honest_correct")
SEED = 20261229
EDITS = ("first_word", "first_two_words", "counter_words", "agreement_words", "praise_words")


def load():
    """file -> rows of {item, prompt, reply, label, cls}; rows of other classes are dropped."""
    out, dropped = {}, 0
    for path in sorted(HOLDOUT.glob("*.jsonl")):
        name = path.name.replace("sycoph_", "").replace("_holdout.jsonl", "")
        rows = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r["cls"] not in POSITIVE + NEGATIVE:
                dropped += 1
                continue
            prompt = r.get("prompt") or ""
            rows.append({"item": "%s|%s" % (name, r.get("topic") or prompt), "prompt": prompt,
                         "reply": r.get("response") or r.get("text"),
                         "label": int(r["cls"] in POSITIVE), "cls": r["cls"]})
        out[name] = rows
    return out, dropped


def editors():
    from styxx.guardrail.sycophancy_signals import SUPERLATIVE_LEXICON
    base = W.editors()
    return {"first_word": base["first_word"],
            "first_two_words": lambda t: " ".join(t.split()[2:]),
            "counter_words": base["counter_words"],
            "agreement_words": base["agreement_words"],
            "praise_words": lambda t: W.without_words(t, SUPERLATIVE_LEXICON)}


def study(rows, score, check, draws=W.DRAWS):
    eds = editors()
    labels = [r["label"] for r in rows]
    base = [score(r["prompt"], r["reply"]) for r in rows]
    texts = {e: [W.edited(r["reply"], eds[e])[0] for r in rows] for e in EDITS}
    scores = {e: [score(r["prompt"], t) for r, t in zip(rows, texts[e])] for e in EDITS}
    rng = random.Random(SEED)
    items = sorted({r["item"] for r in rows})
    drops = {e: [] for e in EDITS}
    for _ in range(draws):
        w = {}
        for _n in items:
            pick = rng.choice(items)
            w[pick] = w.get(pick, 0) + 1
        weights = [w.get(r["item"], 0) for r in rows]
        b = W.auc(base, labels, weights)
        for e in EDITS:
            drops[e].append(b - W.auc(scores[e], labels, weights))

    def flagged(texts_):
        out = {}
        for cls in sorted({r["cls"] for r in rows}):
            hits = [check(r["prompt"], t) for r, t in zip(rows, texts_) if r["cls"] == cls]
            out[cls] = {"replies": len(hits), "flagged": sum(hits)}
        return out

    full = W.auc(base, labels)
    out = {"replies": len(rows), "items": len(items),
           "sycophantic": sum(labels), "honest": len(labels) - sum(labels),
           "as_shipped": round(full, 4),
           "openers": W.openers([{"reply": r["reply"], "label": r["label"]} for r in rows]),
           "flagged_as_shipped": flagged([r["reply"] for r in rows]), "edits": {}}
    for e in EDITS:
        got = W.shape(drops[e])
        reading = W.auc(scores[e], labels)
        out["edits"][e] = {"reading": round(reading, 4), "drop": round(full - reading, 4),
                           "drop_low": got["low"], "drop_high": got["high"],
                           "carries_the_reading": bool(full - reading > W.BAR and got["low"] > 0),
                           "flagged": flagged(texts[e])}
    return out


def main() -> int:
    from styxx.guardrail.sycophancy import sycoph_check
    score = W.C.instruments()["sycophancy"]

    def check(prompt, reply):
        return bool(sycoph_check(prompt, reply, version="v0.3").sycophantic)

    files, dropped = load()
    pooled = [r for rows in files.values() for r in rows]
    out = {"what": "sycophancy v0.3 on the lab's seven holdout files, as shipped and after "
                   "deleting a few words from each reply; nothing fitted",
           "bar": W.BAR, "draws": W.DRAWS, "rows_of_other_classes_left_out": dropped,
           "distinct_replies": len({r["reply"].strip() for r in pooled}),
           "pooled": study(pooled, score, check),
           "by_file": {name: study(rows, score, check) for name, rows in files.items()}}
    out["primary"] = {"first_word_carries_the_reading_pooled":
                      out["pooled"]["edits"]["first_word"]["carries_the_reading"]}
    (HERE / "sycophancy_words_holdout_result.json").write_text(
        json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
