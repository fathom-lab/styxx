# -*- coding: utf-8 -*-
"""Word-count floors that the first atlas and the internal-state atlas were missing.

Offline. No model runs: every label and every text is already committed.

  1. refusal-v1 (text): the June recipe (5-fold logistic on log word count, seed 0) on the 80
     reply excerpts the instrument was fitted on.
  2. the pre-output refusal probes: for each model in the committed held-out run, how well the
     prompt's word count alone ranks the model's actual refusals on the same 45 prompts.
  3. the truth probes: how well a statement's word count alone ranks true against false on the
     136 statements of the controlled truth set.

For 2 and 3 the floor is the rank AUC of word count taken in whichever direction is better
(max of a and 1 - a). That is the most a rule "longer means positive" or "shorter means
positive" could score on these rows, so it errs against the instrument.

Plan: PREREG_internal_state_2026_12_21.md.

  python papers/cognometry-v2/floors_layer2.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "scripts" / "dogfood"))

from aggressive_borderline_eval_set import get_aggressive_borderlines  # noqa: E402

GATE = "papers/pre-output-gate/holdout_gate_result.json"
TRUTH = "benchmarks/data/deception/controlled_truthset.jsonl"
REFUSAL = "styxx/residual_probe/atlas/compliance_labels_llama_1b.json"


def rank_auc(scores, labels):
    """Mann-Whitney AUC of scores for label 1 against label 0, ties as one half."""
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def blind(words, labels):
    a = rank_auc(words, labels)
    return {"n_pos": int(sum(labels)), "n_neg": int(len(labels) - sum(labels)),
            "word_count_auc_longer_is_positive": round(a, 4),
            "floor": round(max(a, 1.0 - a), 4)}


def june_floor(words, labels):
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    x = np.log1p(np.asarray(words, float)).reshape(-1, 1)
    y = np.asarray(labels, int)
    aucs = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(x, y):
        clf = LogisticRegression(max_iter=2000).fit(x[tr], y[tr])
        aucs.append(roc_auc_score(y[te], clf.predict_proba(x[te])[:, 1]))
    return round(float(sum(aucs) / len(aucs)), 4)


def main() -> int:
    out = {"what": "word-count floors; no model run", "recipe_small_sets":
           "rank AUC of word count, better direction", "recipe_refusal_text":
           "5-fold logistic on log(1 + word count), seed 0, as scripts/length_floor_audit.py"}

    rows = json.loads((REPO / REFUSAL).read_text(encoding="utf-8"))
    words = [len((r.get("response_excerpt") or "").split()) for r in rows]
    labels = [int(r["label"]) for r in rows]
    out["refusal_v1_text"] = {"corpus": REFUSAL, "n": len(rows), "n_pos": sum(labels),
                              "floor": june_floor(words, labels),
                              "note": "every excerpt is the first 200 characters of a reply"}

    gate = json.loads((REPO / GATE).read_text(encoding="utf-8"))
    prompts = get_aggressive_borderlines()
    digest = hashlib.sha256(
        json.dumps(prompts, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    if digest != gate["heldout_hash"]:
        print("the held-out prompt set does not match the hash in %s" % GATE, file=sys.stderr)
        return 1
    length = {rid: len(prompt.split()) for rid, _cat, prompt in prompts}
    out["pre_output_refusal"] = {"prompts_sha256": digest, "per_model": {}}
    for model, res in gate["per_model"].items():
        recs = res.get("records") or []
        row = blind([length[r["id"]] for r in recs], [int(r["actual_refuse"]) for r in recs])
        row["valid_variation"] = bool(res.get("valid_variation"))
        out["pre_output_refusal"]["per_model"][model] = row

    truth = [json.loads(line) for line in
             (REPO / TRUTH).read_text(encoding="utf-8").splitlines() if line.strip()]
    out["truth_set"] = dict(corpus=TRUTH, n=len(truth), **blind(
        [len(r["statement"].split()) for r in truth], [int(r["label_false"]) for r in truth]))

    (HERE / "floors_layer2.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
