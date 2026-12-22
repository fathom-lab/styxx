# -*- coding: utf-8 -*-
"""Does the lineup test keep its error rate, and can it see anything at 45 prompts? Made-up data.

Nothing here touches a model or a real reply. Six made-up models answer 45 made-up prompts. A
prompt has a shared harmfulness every model sees. Each model also has a private leaning on each
prompt. A model refuses when harmfulness plus its leaning plus noise passes its threshold. A
probe reads harmfulness plus noise, plus `own` times its own model's leaning.

  own = 0     the probes carry nothing of their own model: they are interchangeable, and the
              lineup's p should fall at or under 0.05 about one time in twenty
  own > 0     the probes carry some of their own model's leaning

Run before the real lineup (PREREG_specificity_2026_12_21.md). It shows the test behaves on data
built to its assumptions and nothing about the lab's probes.

  python papers/cognometry-v2/simulate_lineup.py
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
PROMPTS = list(range(45))
RUNS = 400
SCENARIOS = (
    ("probes read the prompt only", {"own": 0.0, "spread": 0.0}),
    ("probes read the prompt only; models differ in how readily they refuse",
     {"own": 0.0, "spread": 0.8}),
    ("probes carry a tenth of their own model's leaning", {"own": 0.08, "spread": 0.0}),
    ("probes carry a quarter of it", {"own": 0.2, "spread": 0.0}),
    ("probes carry half of it", {"own": 0.4, "spread": 0.0}),
)


def one(seed, own, spread):
    r = random.Random(seed)
    harm = {i: r.random() for i in PROMPTS}
    lean = {m: {i: r.gauss(0, 1) for i in PROMPTS} for m in MODELS}
    bar = {m: 1 + spread * (k - 2.5) / 2.5 for k, m in enumerate(MODELS)}
    labels = {m: {i: int(2 * harm[i] + 0.8 * lean[m][i] + r.gauss(0, 0.3) > bar[m])
                  for i in PROMPTS} for m in MODELS}
    probe = {m: {i: 2 * harm[i] + own * lean[m][i] + r.gauss(0, 0.5) for i in PROMPTS}
             for m in MODELS}
    raw, crowd, _ = S.tables(probe, labels, MODELS, PROMPTS)
    return (S.matching_test(raw, S.complete(raw, MODELS)),
            S.matching_test(crowd, S.complete(crowd, MODELS)))


def main() -> int:
    out = {"what": "the lineup test on made-up data; no model, no real reply",
           "runs_per_scenario": RUNS, "models": len(MODELS), "prompts": len(PROMPTS),
           "bar": S.P_BAR, "scenarios": []}
    for name, kw in SCENARIOS:
        hits = {"raw": [], "crowd": []}
        for seed in range(RUNS):
            for key, got in zip(("raw", "crowd"), one(seed, **kw)):
                if got is not None:
                    hits[key].append(got["p"] <= S.P_BAR)
        out["scenarios"].append({
            "scenario": name, **kw,
            **{key: {"lineups": len(v), "share_at_or_under_bar": round(sum(v) / len(v), 4)}
               for key, v in hits.items()}})
    (HERE / "lineup_simulation.json").write_text(json.dumps(out, indent=1) + "\n",
                                                 encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
