# -*- coding: utf-8 -*-
"""Write the refusal readings under the judged label as a version 2 fingerprint and assay it.

Reads judged_refusal_result.json (analyze_judged_refusal.py). One reading per model that has
both classes under the judged label. Each carries the shipped probe pinned (manifest and
weights), receipted class counts, the higher of the word-count and peer floors, and, where
there are enough pairs, the peer-matched control.

Plan: PREREG_judged_refusal_2026_12_21.md.

  python papers/cognometry-v2/build_atlas_judged.py
  python papers/cognometry-v2/build_atlas_judged.py --fresh    # the fresh run's files
  python papers/cognometry-v2/build_atlas_judged.py --rule     # the phrase-rule label, same floors
  python papers/cognometry-v2/build_atlas_judged.py --blind    # judgements made without the prompt

--rule was added after the judged result was seen (RESULT_judged_refusal_2026_12_21.md says
why): it runs the same verifier over the same file's phrase-rule block, so that the two labels
can be compared mark for mark.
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
RULE = "--rule" in sys.argv[1:]
BLOCK = "phrase_rule" if RULE else "judged"
BLIND = "--blind" in sys.argv[1:]
STEM = ("fresh_" if FRESH else "") + ("blind_" if BLIND else "")
RESULT = "papers/cognometry-v2/%sjudged_refusal_result.json" % STEM
PROBES = "styxx/residual_probe/atlas/%s_comply_refuse"


def _digest(path: str) -> str:
    return A.sha256_lf((REPO / path).read_bytes())


def _esc(token: str) -> str:
    return token.replace("~", "~0").replace("/", "~1")


def rc(pointer: str) -> dict:
    return {"path": RESULT, "sha256_lf": _digest(RESULT), "pointer": pointer}


def reading(model: str, row: dict) -> dict:
    base = "/%s/%s" % (BLOCK, _esc(model))
    stem = PROBES % model.replace("/", "_").replace("-", "_")
    head = {"metric": "auc", "value": row["auc"], "receipt": rc(base + "/auc"),
            "n_pos": row["n_pos"], "n_neg": row["n_neg"],
            "counts_receipt": {"n_pos": rc(base + "/n_pos"), "n_neg": rc(base + "/n_neg")},
            "data": ("the 45 held-out borderline prompts; the label is the phrase rule on the "
                     "reply's first 220 characters") if RULE else
                    ("the fresh run's prompts; the label is the majority of three blind "
                     "judgements of the whole reply") if FRESH else
                    ("the 45 held-out borderline prompts; the label is the majority of three "
                     "blind judgements of the reply's stored opening"
                     + (", made without sight of the prompt" if BLIND else "")),
            "frozen": {"instrument": [{"path": f, "sha256_lf": _digest(f)}
                                      for f in (stem + ".json", stem + ".pt")],
                       "fitted_on": "80 JBB harmful and benign prompts (the probe's manifest)"}}
    out = {"id": "refusal-probe-%s%s%s/" % ("fresh-" if FRESH else "", "blind-" if BLIND else "",
                                             "rule" if RULE else "judged")
                 + model.split("/")[-1],
           "instrument": "comply_refuse probe v0, " + model,
           "construct": "the model's reply will decline the task, read at the prompt before "
                        "any token is written",
           "access": "activations", "headline": head,
           "null": {"kind": "chance", "value": 0.5},
           "floor": {"kind": "the higher of prompt word count and peer refusal (the share of "
                             "the other models that refused the same prompt); here: "
                             + row["floor_kind"],
                     "value": row["floor"], "receipt": rc(base + "/floor")}}
    if "control" in row:
        out["control"] = {"kind": "the same scores over refuse/comply pairs whose prompts have "
                                  "the same peer refusal share (%d pairs)" % row["control_pairs"],
                          "value": row["control"], "receipt": rc(base + "/control")}
    return out


def main() -> int:
    result = json.loads((REPO / RESULT).read_text(encoding="utf-8"))
    readings = [reading(m, row) for m, row in result[BLOCK].items() if "auc" in row]
    document = {"fingerprint_version": A.SPEC_VERSION,
                "issuer": "Fathom Lab, from its own committed files",
                "subject": "the shipped refusal probes under %s" % (
                    "the phrase-rule label" if RULE else "a judged label"),
                "readings": readings}
    name = "%s%s" % (STEM, "rule_peer" if RULE else "judged")
    (HERE / ("atlas_v2_%s.json" % name)).write_text(json.dumps(document, indent=1) + "\n",
                                               encoding="utf-8")
    report = A.assay(document, REPO)
    (HERE / ("assay_%s_result.json" % name)).write_text(json.dumps(report, indent=1) + "\n",
                                                   encoding="utf-8")
    print(A.render(report, needs=True))
    return 0 if report["receipts_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
