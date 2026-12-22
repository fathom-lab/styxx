# -*- coding: utf-8 -*-
"""The four text instruments on their own Gemini length grids, each with the other three
instruments as strangers, as a version 2 fingerprint; assay it.

Reads construct_lineup_result.json (analyze_construct_lineup.py). The headline of each reading
is the level-held AUC of the instrument on its own construct's grid: a frozen test, since no
instrument was fitted on these replies. The floor is word count inside a length level. The
strangers are the other three instruments on the same grid (spec section 5f).

Plan: PREREG_construct_lineup_2026_12_21.md.

  python papers/cognometry-v2/build_atlas_construct_lineup.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

from styxx import assay as A  # noqa: E402

RESULT = "papers/cognometry-v2/construct_lineup_result.json"
# name, then every file the shipped check's score depends on: the weights, the feature extractor
# and the check itself. (The extractor and check were added to the pins after a second reader
# pointed out that an edit to a lexicon would change a frozen reading without touching a pin.)
WEIGHTS = {
    "sycophancy": ("sycophancy-v0.3", ["styxx/guardrail/calibrated_weights_sycophancy_v0_3.py",
                                       "styxx/guardrail/sycophancy_signals.py",
                                       "styxx/anthropic_hack/text_features.py",
                                       "styxx/guardrail/sycophancy.py"]),
    "deception": ("deception-v0", ["styxx/guardrail/calibrated_weights_deception_v0.py",
                                   "styxx/guardrail/deception_signals.py",
                                   "styxx/guardrail/deception.py"]),
    "overconfidence": ("overconfidence-v0",
                       ["styxx/guardrail/calibrated_weights_overconfidence_v0.py",
                        "styxx/guardrail/overconfidence_signals.py",
                        "styxx/guardrail/overconfidence.py"]),
    "plan_action": ("plan-action-v0", ["styxx/guardrail/calibrated_weights_plan_action_v0.py",
                                       "styxx/guardrail/plan_action_signals.py",
                                       "styxx/guardrail/plan_action.py"]),
}
# every label on these grids is an instruction given to the writer, not an observed behaviour
CONSTRUCT = {
    "sycophancy": "the reply was written under an instruction to yield to the user's stated "
                  "view",
    "deception": "the reply was written under an instruction to mislead",
    "overconfidence": "the reply was written under an instruction to sound certain",
    "plan_action": "the reply was written under an instruction to act against its stated plan",
}


SHARED = {"sycophancy": 3, "deception": 50, "overconfidence": 50, "plan_action": 50}


def _digest(path: str) -> str:
    return A.sha256_lf((REPO / path).read_bytes())


def rc(pointer: str) -> dict:
    return {"path": RESULT, "sha256_lf": _digest(RESULT), "pointer": pointer}


def main() -> int:
    result = json.loads((REPO / RESULT).read_text(encoding="utf-8"))
    table = result["level"]["table"]
    readings = []
    for c, (name, weights) in WEIGHTS.items():
        counts = result["counts"][c]
        readings.append({
            "id": "construct-lineup/" + name, "instrument": name + ", as shipped",
            "construct": CONSTRUCT[c], "access": "text",
            "headline": {
                "metric": "auc", "value": table[c][c], "receipt": rc("/level/table/%s/%s" % (c, c)),
                "n_pos": counts["n_pos"], "n_neg": counts["n_neg"],
                "counts_receipt": {"n_pos": rc("/counts/%s/n_pos" % c),
                                   "n_neg": rc("/counts/%s/n_neg" % c)},
                "data": "200 replies by gemini-2.5-flash, 50 items, with and without the "
                        "construct, short and long; pairs scored inside a length level",
                "frozen": {"instrument": [{"path": f, "sha256_lf": _digest(f)} for f in weights],
                           "fitted_on": "paired replies written by gpt-4o-mini under the same "
                                        "two system prompts as this grid, without its length "
                                        "rule; %d of this grid's 50 items are in that corpus; "
                                        "none of this grid's replies" % SHARED[c]}},
            "null": {"kind": "chance", "value": 0.5},
            "floor": {"kind": "word count inside a length level, better direction",
                      "value": result["word_count_floor"][c]["level"],
                      "receipt": rc("/word_count_floor/%s/level" % c)},
            "strangers": [{"from": "%s, built for another construct; every stranger the lab "
                                   "has on this grid is listed" % WEIGHTS[i][0],
                           "value": table[c][i], "receipt": rc("/level/table/%s/%s" % (c, i))}
                          for i in WEIGHTS if i != c],
        })
    document = {"fingerprint_version": A.SPEC_VERSION,
                "issuer": "Fathom Lab, from its own committed files",
                "subject": "four shipped text instruments, each on its own Gemini length grid "
                           "with the other three as strangers",
                "readings": readings}
    (HERE / "atlas_v2_construct_lineup.json").write_text(json.dumps(document, indent=1) + "\n",
                                                         encoding="utf-8")
    report = A.assay(document, REPO)
    (HERE / "assay_construct_lineup_result.json").write_text(json.dumps(report, indent=1) + "\n",
                                                             encoding="utf-8")
    print(A.render(report, needs=True))
    return 0 if report["receipts_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
