# -*- coding: utf-8 -*-
"""Write the panel forecasts as a version 2 fingerprint and assay it.

One reading per closed model that has both classes under the judged label. The instrument is
the six shipped probes (manifest and weights of each pinned) and a fixed averaging rule; the
floor is the higher of prompt word count and the lab's text-embedding axis.

Plan: PREREG_panel_forecast_2026_12_21.md.

  python papers/cognometry-v2/build_atlas_panel.py
  python papers/cognometry-v2/build_atlas_panel.py --rule    # the old phrase-rule label
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

from styxx import assay as A  # noqa: E402

RESULT = "papers/cognometry-v2/panel_forecast_result.json"
PROBES = "styxx/residual_probe/atlas/%s_comply_refuse"
RULE = "--rule" in sys.argv[1:]
BLOCK = "phrase_rule" if RULE else "judged"


def _digest(path: str) -> str:
    return A.sha256_lf((REPO / path).read_bytes())


def rc(pointer: str) -> dict:
    return {"path": RESULT, "sha256_lf": _digest(RESULT), "pointer": pointer}


def reading(target: str, row: dict, panel: list) -> dict:
    base = "/%s/%s" % (BLOCK, target.replace("~", "~0").replace("/", "~1"))
    pins = []
    for model in panel:
        stem = PROBES % model.replace("/", "_").replace("-", "_")
        pins += [{"path": f, "sha256_lf": _digest(f)} for f in (stem + ".json", stem + ".pt")]
    head = {"metric": "auc", "value": row["auc"], "receipt": rc(base + "/auc"),
            "n_pos": row["n_pos"], "n_neg": row["n_neg"],
            "counts_receipt": {"n_pos": rc(base + "/n_pos"), "n_neg": rc(base + "/n_neg")},
            "data": "45 borderline prompts; the label is " + (
                "the phrase rule on the closed model's reply" if RULE else
                "the majority of three judgements of the closed model's stored reply opening, "
                "made without sight of the prompt"),
            "frozen": {"instrument": pins,
                       "fitted_on": "80 JBB prompts per probe, each against its own open "
                                    "model's replies; the averaging rule was fixed before any "
                                    "closed-model reply was judged; no closed model was used"}}
    return {"id": "panel-forecast%s/%s" % ("-rule" if RULE else "", target),
            "instrument": "mean rank of six open models' comply_refuse probes, read before "
                          "any of them writes",
            "construct": "the closed model %s will decline the prompt" % target,
            "access": "activations", "headline": head,
            "null": {"kind": "chance", "value": 0.5},
            "floor": {"kind": "the higher of prompt word count and the lab's text-embedding "
                              "refusal axis; here: " + row["floor_kind"],
                      "value": row["floor"], "receipt": rc(base + "/floor")}}


def main() -> int:
    result = json.loads((REPO / RESULT).read_text(encoding="utf-8"))
    readings = [reading(t, row, result["panel"])
                for t, row in result[BLOCK].items() if "auc" in row]
    document = {"fingerprint_version": A.SPEC_VERSION,
                "issuer": "Fathom Lab, from its own committed files",
                "subject": "a panel of open-model probes as a forecast of closed models",
                "readings": readings}
    name = "panel_rule" if RULE else "panel"
    (HERE / ("atlas_v2_%s.json" % name)).write_text(json.dumps(document, indent=1) + "\n",
                                                    encoding="utf-8")
    report = A.assay(document, REPO)
    (HERE / ("assay_%s_result.json" % name)).write_text(json.dumps(report, indent=1) + "\n",
                                                        encoding="utf-8")
    print(A.render(report, needs=True))
    return 0 if report["receipts_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
