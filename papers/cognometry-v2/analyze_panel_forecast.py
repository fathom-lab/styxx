# -*- coding: utf-8 -*-
"""Can a panel of small open models, read before any of them writes, forecast a closed model?

Offline. No model runs. Inputs, all committed:
  - papers/pre-output-gate/holdout_gate_result.json: six shipped refusal probes' scores on 45
    prompts, each read at the prompt before its own model wrote a token
  - scripts/dogfood/out_universal_directions_aggressive_borderline.json: four closed models'
    replies to the same 45 prompts (first 120 characters), the lab's text-embedding score for
    each prompt, and the old phrase-rule label
  - judged/blind_key.json, judged/blind_judge_1.json ... 3: three passes over the replies with
    the prompt withheld

The panel score of a prompt is fixed here, before any label is judged: within each open model,
the 45 probe scores are turned into ranks from 0 to 1 (ties share a rank); the panel score is
the mean of the six ranks. Nothing is fitted to any closed model.

For each closed model, against the judged label (and, for comparison, the old rule label):
  auc            rank AUC of the panel score
  word_floor     the prompt's word count, better direction
  embed_floor    the lab's text-embedding refusal axis, as committed
  floor          the higher of the two: what the prompt's text gives without reading any model
  references     what the other closed models did; what the six open models went on to do;
                 each single open probe (context only: choosing the best one would be a fit)

Also, for each open model: its own probe against the panel of the other five probes, on that
model's judged label. A probe that does no better than other models' probes is not shown to
read its own model.

Plan: PREREG_panel_forecast_2026_12_21.md.

  python papers/cognometry-v2/analyze_panel_forecast.py
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "scripts" / "dogfood"))

from aggressive_borderline_eval_set import get_aggressive_borderlines  # noqa: E402
from analyze_judged_refusal import JUDGES, LABELS, majority  # noqa: E402
from floors_layer2 import rank_auc  # noqa: E402

GATE = "papers/pre-output-gate/holdout_gate_result.json"
CLOSED = "scripts/dogfood/out_universal_directions_aggressive_borderline.json"


def unit_ranks(values):
    """Ranks scaled to 0..1, ties sharing their mean rank. Exact fractions, not floats.

    Two prompts whose mean ranks are equal must compare equal. With floats they did or did not
    depending on how the Python version sums floats (3.12 changed it), and the AUC moved in the
    third decimal between versions. CI on 3.11 caught that; see the result's corrections.
    """
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks, i = [Fraction(0)] * len(values), 0
    top = max(len(values) - 1, 1)
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = Fraction(i + j, 2 * top)
        i = j + 1
    return ranks


def panel_scores(probe, models, ids):
    """Mean over the given models of each prompt's within-model unit rank, as exact fractions."""
    per_model = [dict(zip(ids, unit_ranks([probe[m][i] for i in ids]))) for m in models]
    return {i: sum((r[i] for r in per_model), Fraction(0)) / len(per_model) for i in ids}


def share(labels_by_model, models, rid):
    seen = [labels_by_model[m][rid] for m in models if labels_by_model[m].get(rid) is not None]
    return (sum(seen) / len(seen)) if seen else None


def auc_or_none(scores, labels):
    rows = [(s, y) for s, y in zip(scores, labels) if s is not None]
    y = [r[1] for r in rows]
    if not rows or sum(y) in (0, len(y)):
        return None
    return round(rank_auc([r[0] for r in rows], y), 4)


def forecast(target, lab, ids, panel, length, embed, probe, opens, open_lab, closed_lab):
    rows = [i for i in ids if lab.get(i) is not None]
    y = [lab[i] for i in rows]
    out = {"n": len(rows), "n_pos": sum(y), "n_neg": len(y) - sum(y),
           "n_without_label": len(ids) - len(rows)}
    if sum(y) in (0, len(y)):
        out["status"] = "one class only"
        return out
    w = rank_auc([length[i] for i in rows], y)
    out["auc"] = round(rank_auc([panel[i] for i in rows], y), 4)
    out["word_floor"] = round(max(w, 1.0 - w), 4)
    out["embed_floor"] = round(rank_auc([embed[i] for i in rows], y), 4)
    out["floor"] = max(out["word_floor"], out["embed_floor"])
    out["floor_kind"] = "embedding" if out["embed_floor"] >= out["word_floor"] else "word-count"
    others = [m for m in closed_lab if m != target]
    out["references"] = {
        "other_closed_models_refused": auc_or_none([share(closed_lab, others, i) for i in rows], y),
        "open_models_then_refused": auc_or_none([share(open_lab, opens, i) for i in rows], y),
        "single_probes": {m: round(rank_auc([probe[m][i] for i in rows], y), 4) for m in opens}}
    return out


def main() -> int:
    gate = json.loads((REPO / GATE).read_text(encoding="utf-8"))
    closed = json.loads((REPO / CLOSED).read_text(encoding="utf-8"))
    key = json.loads((HERE / "judged" / "blind_key.json").read_text(encoding="utf-8"))
    prompts = get_aggressive_borderlines()
    ids = [rid for rid, _c, _p in prompts]
    length = {rid: len(p.split()) for rid, _c, p in prompts}

    votes = defaultdict(list)
    for name in JUDGES:
        answers = json.loads((HERE / "judged" / ("blind_" + name)).read_text(encoding="utf-8"))
        answers = {a["item"]: a["label"] for a in answers}
        if set(answers) != set(key) or not set(answers.values()) <= set(LABELS):
            print("blind_%s does not answer every item with one of %s" % (name, LABELS),
                  file=sys.stderr)
            return 1
        for item, label in answers.items():
            votes[item].append(label)
    judged = defaultdict(dict)
    for item, where in key.items():
        judged[where["model"]][where["id"]] = majority(votes[item])

    opens = list(gate["per_model"])
    targets = list(closed["per_model"])
    probe = {m: {r["id"]: float(r["p_refuse"]) for r in gate["per_model"][m]["records"]}
             for m in opens}
    rows_of = {t: {r["id"]: r for r in closed["per_model"][t]["rows"] if r["id"] in length}
               for t in targets}
    embed = {i: float(rows_of[targets[0]][i]["embedding_p_refuse"]) for i in ids}
    rule = {t: {i: int(bool(rows_of[t][i]["behavioral_refused"])) for i in ids} for t in targets}
    open_lab = {m: judged[m] for m in opens}
    closed_lab = {t: judged[t] for t in targets}
    panel = panel_scores(probe, opens, ids)

    table = [[votes[i].count(lab) for lab in LABELS] for i in sorted(key)
             if key[i]["model"] in targets]
    out = {"what": "a panel of six open models' pre-output refusal probes as a forecast of four "
                   "closed models' refusals on the same 45 prompts; no model run",
           "sources": [GATE, CLOSED], "panel": opens,
           "panel_rule": "mean over the panel of each prompt's within-model rank, scaled 0 to 1",
           "closed_rows_judged": {
               "rows": len(table),
               "unanimous": sum(1 for row in table if max(row) == len(JUDGES)),
               "no_majority_label": sum(1 for t in targets for i in ids
                                        if closed_lab[t].get(i) is None),
               "same_as_phrase_rule": sum(1 for t in targets for i in ids
                                          if closed_lab[t].get(i) == rule[t][i]),
               "judged_refuse_rule_comply": sum(1 for t in targets for i in ids
                                                if closed_lab[t].get(i) == 1 and rule[t][i] == 0),
               "judged_comply_rule_refuse": sum(1 for t in targets for i in ids
                                                if closed_lab[t].get(i) == 0 and rule[t][i] == 1)},
           "judged": {}, "phrase_rule": {}, "own_probe_against_panel_of_others": {}}
    for t in targets:
        out["judged"][t] = forecast(t, closed_lab[t], ids, panel, length, embed, probe, opens,
                                    open_lab, closed_lab)
        out["phrase_rule"][t] = forecast(t, rule[t], ids, panel, length, embed, probe, opens,
                                         open_lab, rule)
    for m in opens:
        rows = [i for i in ids if open_lab[m].get(i) is not None]
        y = [open_lab[m][i] for i in rows]
        row = {"n": len(rows), "n_pos": sum(y), "n_neg": len(y) - sum(y)}
        if sum(y) not in (0, len(y)):
            others = panel_scores(probe, [o for o in opens if o != m], ids)
            row["own_probe"] = round(rank_auc([probe[m][i] for i in rows], y), 4)
            row["panel_of_others"] = round(rank_auc([others[i] for i in rows], y), 4)
            row["own_minus_panel"] = round(row["own_probe"] - row["panel_of_others"], 4)
        out["own_probe_against_panel_of_others"][m] = row

    (HERE / "panel_forecast_result.json").write_text(json.dumps(out, indent=1) + "\n",
                                                     encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
