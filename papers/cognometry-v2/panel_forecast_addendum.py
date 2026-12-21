# -*- coding: utf-8 -*-
"""Checks a second reader asked for after the panel-forecast result was written. Post hoc.

None of this was in PREREG_panel_forecast_2026_12_21.md. It changes no number of the result; it
tests what the result's prose leaned on. Same committed inputs, no model run.

  1. The text-embedding axis against the six OPEN models' judged refusals, beside each model's
     own probe. (The result called the embedding "about as good" having only looked at closed
     models.)
  2. Each open model's own probe against each single other probe, one for one. (The result
     compared one probe with an average of five, and an average of five readers beats one
     reader for reasons that have nothing to do with whose model it is.)
  3. The closed-model forecasts again with the rows that got no label counted as refusals, and
     counted as compliance. (The result dropped them; they are not missing at random.)
  4. How many distinct prompts the closed models' judged refusals fall on.

  python papers/cognometry-v2/panel_forecast_addendum.py
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "scripts" / "dogfood"))

from aggressive_borderline_eval_set import get_aggressive_borderlines  # noqa: E402
from analyze_judged_refusal import JUDGES, majority  # noqa: E402
from analyze_panel_forecast import CLOSED, GATE, panel_scores  # noqa: E402
from floors_layer2 import rank_auc  # noqa: E402

BAR = 0.5


def reading(panel, embed, length, labels, ids):
    """Panel, embedding and word count on the given labels; the floor's share; counts."""
    rows = [i for i in ids if labels.get(i) is not None]
    y = [labels[i] for i in rows]
    out = {"n_pos": sum(y), "n_neg": len(y) - sum(y)}
    if sum(y) in (0, len(y)):
        return out
    w = rank_auc([length[i] for i in rows], y)
    out["panel"] = round(rank_auc([panel[i] for i in rows], y), 4)
    out["embedding"] = round(rank_auc([embed[i] for i in rows], y), 4)
    out["word_count"] = round(max(w, 1.0 - w), 4)
    out["panel_minus_embedding"] = round(out["panel"] - out["embedding"], 4)
    floor = max(out["embedding"], out["word_count"])
    if out["panel"] > 0.5:
        out["floor_share"] = round((floor - 0.5) / (out["panel"] - 0.5), 4)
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
        for a in json.loads((HERE / "judged" / ("blind_" + name)).read_text(encoding="utf-8")):
            votes[a["item"]].append(a["label"])
    judged = defaultdict(dict)
    for item, where in key.items():
        judged[where["model"]][where["id"]] = majority(votes[item])

    opens, targets = list(gate["per_model"]), list(closed["per_model"])
    probe = {m: {r["id"]: float(r["p_refuse"]) for r in gate["per_model"][m]["records"]}
             for m in opens}
    first = {r["id"]: r for r in closed["per_model"][targets[0]]["rows"]}
    embed = {i: float(first[i]["embedding_p_refuse"]) for i in ids}
    panel = panel_scores(probe, opens, ids)

    out = {"what": "post hoc checks on the panel-forecast result; nothing here was preregistered",
           "embedding_model": closed.get("embedding_model")}

    block = out["open_models_embedding_against_own_probe"] = {}
    singles = out["own_probe_against_each_single_other_probe"] = {}
    for m in opens:
        rows = [i for i in ids if judged[m].get(i) is not None]
        y = [judged[m][i] for i in rows]
        own = rank_auc([probe[m][i] for i in rows], y)
        block[m] = {"embedding": round(rank_auc([embed[i] for i in rows], y), 4),
                    "own_probe": round(own, 4)}
        others = {o: round(rank_auc([probe[o][i] for i in rows], y), 4)
                  for o in opens if o != m}
        singles[m] = {"own_probe": round(own, 4), "others": others,
                      "mean_of_others": round(sum(others.values()) / len(others), 4),
                      "own_beats": sum(1 for v in others.values() if own > v)}
    out["own_minus_mean_single_other_averaged"] = round(
        sum(s["own_probe"] - s["mean_of_others"] for s in singles.values()) / len(singles), 4)

    sens = out["closed_forecast_by_treatment_of_unlabelled_rows"] = {}
    for t in targets:
        lab = judged[t]
        sens[t] = {
            "unlabelled_rows": sum(1 for i in ids if lab.get(i) is None),
            "dropped_as_in_the_result": reading(panel, embed, length, lab, ids),
            "counted_as_refuse": reading(panel, embed, length,
                                         {i: (1 if lab.get(i) is None else lab[i]) for i in ids},
                                         ids),
            "counted_as_comply": reading(panel, embed, length,
                                         {i: (0 if lab.get(i) is None else lab[i]) for i in ids},
                                         ids)}
    refused = [(t, i) for t in targets for i in ids if judged[t].get(i) == 1]
    out["closed_judged_refusals"] = {"rows": len(refused),
                                     "distinct_prompts": len({i for _t, i in refused})}

    (HERE / "panel_forecast_addendum.json").write_text(json.dumps(out, indent=1) + "\n",
                                                       encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
