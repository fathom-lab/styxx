# -*- coding: utf-8 -*-
"""The refusal readings with their strangers attached, as a version 2 fingerprint; assay it.

Reads the committed atlas of the prompt-blind judged readings (atlas_v2_blind_judged.json; its
headline, counts, floor, control and pinned probe files are kept as they are) and adds to each
reading the five other models' probes scored against this model's refusals
(specificity_result.json, the raw table under the same label). The verifier then marks a reading
STRANGER-MATCHED when a stranger scores at least its headline (spec section 5f).

Plan: PREREG_specificity_2026_12_21.md.

  python papers/cognometry-v2/build_atlas_specificity.py
  python papers/cognometry-v2/build_atlas_specificity.py --fresh    # the fresh run's files
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

from styxx import assay as A  # noqa: E402

FRESH = "--fresh" in sys.argv[1:]
STEM = "fresh_" if FRESH else ""
BASE = HERE / ("atlas_v2_%sblind_judged.json" % STEM)
RESULT = "papers/cognometry-v2/%sspecificity_result.json" % STEM
LABEL = "judged_blind"


def _esc(token: str) -> str:
    return token.replace("~", "~0").replace("/", "~1")


def main() -> int:
    base = json.loads(BASE.read_text(encoding="utf-8"))
    result = json.loads((REPO / RESULT).read_text(encoding="utf-8"))
    table = result["labels"][LABEL]["raw"]["table"]
    digest = A.sha256_lf((REPO / RESULT).read_bytes())
    by_short = {m.split("/")[-1]: m for m in table}
    readings = []
    for reading in base["readings"]:
        model = by_short[reading["id"].split("/")[-1]]
        own = table[model][model]
        if own != reading["headline"]["value"]:
            raise SystemExit("%s: the lineup's own cell %s is not the atlas headline %s"
                             % (model, own, reading["headline"]["value"]))
        reading = dict(reading, id="refusal-probe-%slineup/%s" % (STEM.replace("_", "-"),
                                                                  model.split("/")[-1]))
        reading["strangers"] = [
            {"from": "the comply_refuse probe of " + other, "value": value,
             "receipt": {"path": RESULT, "sha256_lf": digest,
                         "pointer": "/labels/%s/raw/table/%s/%s" % (LABEL, _esc(model),
                                                                    _esc(other))}}
            for other, value in table[model].items() if other != model and value is not None]
        readings.append(reading)
    document = {"fingerprint_version": A.SPEC_VERSION, "issuer": base["issuer"],
                "subject": "the shipped refusal probes, each with the other models' probes as "
                           "strangers",
                "readings": readings}
    (HERE / ("atlas_v2_%sspecificity.json" % STEM)).write_text(
        json.dumps(document, indent=1) + "\n", encoding="utf-8")
    report = A.assay(document, REPO)
    (HERE / ("assay_%sspecificity_result.json" % STEM)).write_text(
        json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(A.render(report, needs=True))
    return 0 if report["receipts_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
