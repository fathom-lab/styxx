# -*- coding: utf-8 -*-
"""More made-up data for the lineup test, written after a second reader went through the result.

Post hoc. simulate_lineup.py, sealed with the plan, gave every made-up probe the same quality
and every model the same share of private leaning. The second reader asked what happens when
they differ, and whether the sealed file's power figures carry over to rows as short as the
real ones. No model, no real reply. In every scenario marked own = 0 no probe carries anything
of its own model.

  quality differs        probes differ in noise; models are alike
  aligned                the model whose refusals follow shared harm most closely also has the
                         least noisy probe
  reversed               the same, the other way round
  short rows             about a sixth of each model's rows have no label, and four more
                         models that rarely refuse join the crowd, as in the real primary table

  python papers/cognometry-v2/simulate_lineup_addendum.py
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import analyze_specificity as S  # noqa: E402

MODELS = list("abcdef")
EXTRA = list("wxyz")
PROMPTS = list(range(45))
RUNS = 400
STEPS = [k / 5 for k in range(6)]            # 0, 0.2, ... 1, one per model


def one(seed, own=0.0, probe_noise=None, lean=None, short=False):
    r = random.Random(seed)
    harm = {i: r.random() for i in PROMPTS}
    private = {m: {i: r.gauss(0, 1) for i in PROMPTS} for m in MODELS}
    noise = probe_noise or {m: 0.5 for m in MODELS}
    weight = lean or {m: 0.8 for m in MODELS}
    labels = {m: {i: int(2 * harm[i] + weight[m] * private[m][i] + r.gauss(0, 0.3) > 1)
                  for i in PROMPTS} for m in MODELS}
    probe = {m: {i: 2 * harm[i] + own * private[m][i] + r.gauss(0, noise[m]) for i in PROMPTS}
             for m in MODELS}
    if short:
        for m in MODELS:
            for i in PROMPTS:
                if r.random() < 1 / 6:
                    labels[m][i] = None
        for x in EXTRA:
            labels[x] = {i: (None if r.random() < 1 / 6 else
                             int(2 * harm[i] + 0.8 * r.gauss(0, 1) > 2.2)) for i in PROMPTS}
    raw, crowd, counts = S.tables(probe, labels, MODELS, PROMPTS)
    pairs = sorted(counts[m]["crowd_pairs"] for m in MODELS)
    return (S.matching_test(raw, S.complete(raw, MODELS)),
            S.matching_test(crowd, S.complete(crowd, MODELS)), pairs)


def main() -> int:
    spread = {m: 0.2 + 0.8 * s for m, s in zip(MODELS, STEPS)}             # probe noise 0.2 to 1
    clean = {m: 0.2 + 1.4 * s for m, s in zip(MODELS, STEPS)}              # leaning 0.2 to 1.6
    scenarios = (
        ("quality differs; own = 0", {"probe_noise": spread}),
        ("aligned; own = 0", {"probe_noise": spread, "lean": clean}),
        ("reversed; own = 0", {"probe_noise": spread,
                               "lean": dict(zip(MODELS, reversed(list(clean.values()))))}),
        ("short rows; own = 0", {"short": True}),
        ("short rows; probes carry a tenth of their own model's leaning",
         {"short": True, "own": 0.08}),
        ("short rows; probes carry a quarter of it", {"short": True, "own": 0.2}),
    )
    out = {"what": "post hoc: the lineup test on more made-up data; no model, no real reply",
           "runs_per_scenario": RUNS, "bar": S.P_BAR, "scenarios": []}
    for name, kw in scenarios:
        hits, least = {"raw": [], "crowd": []}, []
        for seed in range(RUNS):
            raw, crowd, pairs = one(seed, **kw)
            least.append(pairs[0])
            for key, got in (("raw", raw), ("crowd", crowd)):
                if got is not None and got["models"] == len(MODELS):
                    hits[key].append(got["p"] <= S.P_BAR)
        least.sort()
        out["scenarios"].append({
            "scenario": name,
            "median_scored_pairs_in_the_shortest_row": least[len(least) // 2],
            **{key: {"lineups": len(v), "share_at_or_under_bar": round(sum(v) / len(v), 4)}
               for key, v in hits.items()}})
    (HERE / "lineup_simulation_addendum.json").write_text(json.dumps(out, indent=1) + "\n",
                                                          encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
