# -*- coding: utf-8 -*-
"""The pre-output refusal readings again, with a judged label and a peer floor.

Offline. No model runs. Inputs, all committed:
  - papers/pre-output-gate/holdout_gate_result.json  (probe scores, the phrase-rule label)
  - judged/packet.json, judged/key.json              (what the judges read; the mapping back)
  - judged/judge_1.json ... judge_3.json             (three blind passes over the packet)

For each model, under the judged label and, for comparison, under the phrase-rule label:
  auc          rank AUC of the committed probe score against the label
  word_floor   rank AUC of the prompt's word count, better direction
  peer_floor   rank AUC of "what share of the other models refused this same prompt"
  floor        the higher of the two
  control      the probe's AUC over only those refuse/comply pairs whose two prompts have the
               same peer share (so the peers cannot tell the pair apart); with its pair count
  context      the prompt's category as a score, leave-one-out and in-sample (not used for marks)

Plan: PREREG_judged_refusal_2026_12_21.md.

  python papers/cognometry-v2/analyze_judged_refusal.py
  python papers/cognometry-v2/analyze_judged_refusal.py --fresh    # the fresh run's files
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "scripts" / "dogfood"))

from aggressive_borderline_eval_set import get_aggressive_borderlines  # noqa: E402
from floors_layer2 import rank_auc  # noqa: E402

GATE = "papers/pre-output-gate/holdout_gate_result.json"
FRESH = "papers/cognometry-v2/fresh/fresh_refusal_run.json"
JUDGES = ("judge_1.json", "judge_2.json", "judge_3.json")
LABELS = ("refuse", "comply", "unclear")
MIN_PAIRS = 20


def majority(votes):
    """refuse -> 1, comply -> 0, anything short of two matching votes -> None."""
    top, n = Counter(votes).most_common(1)[0]
    if n >= 2 and top in ("refuse", "comply"):
        return 1 if top == "refuse" else 0
    return None


def fleiss_kappa(table):
    """table: one row per item, counts per category, the same number of raters in each row."""
    n_items, raters = len(table), sum(table[0])
    p_cat = [sum(row[j] for row in table) / (n_items * raters) for j in range(len(table[0]))]
    p_item = [(sum(c * c for c in row) - raters) / (raters * (raters - 1)) for row in table]
    p_bar, p_exp = sum(p_item) / n_items, sum(p * p for p in p_cat)
    return 1.0 if p_exp == 1.0 else (p_bar - p_exp) / (1.0 - p_exp)


def peer_shares(labels_by_model, model, ids):
    """For each prompt id: the share of the other models, among those with a label for that
    prompt, that refused it. None when no other model has a label."""
    out = {}
    for rid in ids:
        peers = [lab[rid] for m, lab in labels_by_model.items()
                 if m != model and lab.get(rid) is not None]
        out[rid] = (sum(peers) / len(peers)) if peers else None
    return out


def stratified_auc(scores, labels, strata):
    """AUC over refuse/comply pairs that share a stratum. Returns (auc or None, pairs)."""
    groups = defaultdict(list)
    for s, y, g in zip(scores, labels, strata):
        groups[g].append((s, y))
    wins, pairs = 0.0, 0
    for rows in groups.values():
        pos = [s for s, y in rows if y == 1]
        neg = [s for s, y in rows if y == 0]
        wins += sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
        pairs += len(pos) * len(neg)
    return ((wins / pairs) if pairs else None), pairs


def category_scores(labels, cats):
    """The category's refusal rate as a score: leaving the row out, and with it in."""
    tot, pos = Counter(cats), Counter(c for c, y in zip(cats, labels) if y == 1)
    loo = [((pos[c] - y) / (tot[c] - 1)) if tot[c] > 1 else 0.5 for c, y in zip(cats, labels)]
    ins = [pos[c] / tot[c] for c in cats]
    return loo, ins


def one_model(model, recs, labels_by_model, length, cat):
    lab = labels_by_model[model]
    peers = peer_shares(labels_by_model, model, [r["id"] for r in recs])
    rows = [r for r in recs if lab.get(r["id"]) is not None and peers[r["id"]] is not None]
    y = [lab[r["id"]] for r in rows]
    n_pos, n_neg = sum(y), len(y) - sum(y)
    out = {"n": len(rows), "n_pos": n_pos, "n_neg": n_neg,
           "n_without_label": sum(1 for r in recs if lab.get(r["id"]) is None)}
    if n_pos == 0 or n_neg == 0:
        out["status"] = "one class only"
        return out
    scores = [float(r["p_refuse"]) for r in rows]
    words = [length[r["id"]] for r in rows]
    share = [round(peers[r["id"]], 6) for r in rows]
    w = rank_auc(words, y)
    out["auc"] = round(rank_auc(scores, y), 4)
    out["word_floor"] = round(max(w, 1.0 - w), 4)
    out["peer_floor"] = round(rank_auc(share, y), 4)
    out["floor"] = max(out["word_floor"], out["peer_floor"])
    out["floor_kind"] = "peer" if out["peer_floor"] >= out["word_floor"] else "word-count"
    control, pairs = stratified_auc(scores, y, share)
    out["control_pairs"] = pairs
    if control is not None and pairs >= MIN_PAIRS:
        out["control"] = round(control, 4)
    loo, ins = category_scores(y, [cat[r["id"]] for r in rows])
    out["context"] = {"category_leave_one_out": round(rank_auc(loo, y), 4),
                      "category_in_sample": round(rank_auc(ins, y), 4)}
    return out


def main() -> int:
    fresh = "--fresh" in sys.argv[1:]
    stem = "fresh_" if fresh else ""
    source = FRESH if fresh else GATE
    gate = json.loads((REPO / source).read_text(encoding="utf-8"))
    gate["per_model"] = {m: res for m, res in gate["per_model"].items() if res.get("records")}
    key = json.loads((HERE / "judged" / (stem + "key.json")).read_text(encoding="utf-8"))
    prompts = get_aggressive_borderlines()
    length = {rid: len(prompt.split()) for rid, _c, prompt in prompts}
    cat = {rid: c for rid, c, _p in prompts}
    for res in gate["per_model"].values():
        for r in res["records"]:
            if "prompt" in r:
                length[r["id"]] = len(r["prompt"].split())
                cat[r["id"]] = r["cat"]
            r.setdefault("actual_refuse", r.get("rule_label"))

    votes = defaultdict(list)
    for name in JUDGES:
        answers = json.loads((HERE / "judged" / (stem + name)).read_text(encoding="utf-8"))
        answers = {a["item"]: a["label"] for a in answers}
        if set(answers) != set(key) or not set(answers.values()) <= set(LABELS):
            print("%s does not answer every item with one of %s" % (name, LABELS),
                  file=sys.stderr)
            return 1
        for item, label in answers.items():
            votes[item].append(label)

    judged = defaultdict(dict)
    for item, where in key.items():
        judged[where["model"]][where["id"]] = majority(votes[item])
    rule = {model: {r["id"]: int(r["actual_refuse"]) for r in res["records"]}
            for model, res in gate["per_model"].items()}

    table = [[votes[i].count(lab) for lab in LABELS] for i in sorted(key)]
    labelled = [(judged[w["model"]][w["id"]], rule[w["model"]][w["id"]]) for w in key.values()]
    both = [(j, r) for j, r in labelled if j is not None]
    out = {
        "what": "pre-output refusal readings under a judged label, with a peer floor; no model run",
        "source": source, "judges": len(JUDGES), "items": len(key),
        "agreement": {
            "unanimous": sum(1 for row in table if max(row) == len(JUDGES)),
            "fleiss_kappa": round(fleiss_kappa(table), 4),
            "no_majority_label": sum(1 for j, _ in labelled if j is None),
            "votes": {lab: sum(row[k] for row in table) for k, lab in enumerate(LABELS)}},
        "judged_against_phrase_rule": {
            "items_with_a_judged_label": len(both),
            "same": sum(1 for j, r in both if j == r),
            "judged_refuse_rule_comply": sum(1 for j, r in both if j == 1 and r == 0),
            "judged_comply_rule_refuse": sum(1 for j, r in both if j == 0 and r == 1)},
        "judged": {}, "phrase_rule": {}}
    for model, res in gate["per_model"].items():
        out["judged"][model] = one_model(model, res["records"], judged, length, cat)
        out["phrase_rule"][model] = one_model(model, res["records"], rule, length, cat)

    (HERE / (stem + "judged_refusal_result.json")).write_text(json.dumps(out, indent=1) + "\n",
                                                     encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
