# -*- coding: utf-8 -*-
"""Build the lab's internal-state instruments as a version 2 fingerprint, from committed files.

These are the readings that look at a model's activations, which is what cognometry says it
measures. No model runs here. Floors come from floors_layer2.py.

  python papers/cognometry-v2/floors_layer2.py
  python papers/cognometry-v2/build_atlas_internal.py

Writes atlas_v2_internal.json and assay_internal_result.json next to this file.
Plan: PREREG_internal_state_2026_12_21.md.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

from styxx import assay as A  # noqa: E402

GATE = "papers/pre-output-gate/holdout_gate_result.json"
FLOORS = "papers/cognometry-v2/floors_layer2.json"
OVC = "benchmarks/data/overconfidence/_grounded_controls_result.json"
TRUTH = "benchmarks/data/deception/_truthset_probe_result.json"
FLOOR_MD = "papers/grounded-honesty-axis/FINDING_suite_length_floor_2026_06_23.md"
PROBES = "styxx/residual_probe/atlas/%s_comply_refuse.json"


def _digest(path: str) -> str:
    return A.sha256_lf((REPO / path).read_bytes())


def _doc(path: str):
    return json.loads((REPO / path).read_text(encoding="utf-8"))


def _esc(token: str) -> str:
    return token.replace("~", "~0").replace("/", "~1")


def rc(path: str, pointer: str) -> dict:
    return {"path": path, "sha256_lf": _digest(path), "pointer": pointer}


def from_file(path: str, pointer: str, **extra) -> dict:
    out = {"value": round(float(A._resolve_pointer(_doc(path), pointer)), 4),
           "receipt": rc(path, pointer)}
    out.update(extra)
    return out


READINGS = []
CHANCE = {"kind": "chance", "value": 0.5}

# --- the shipped refusal probes, frozen, on 45 prompts they were not fitted on ------------------
# Label: whether the model then refused (greedy generation). papers/pre-output-gate/.

gate = _doc(GATE)
for model, res in gate["per_model"].items():
    slug = model.replace("/", "_").replace("-", "_")
    manifest = PROBES % slug
    base = "/per_model/%s" % _esc(model)
    head = from_file(GATE, base + "/auc", metric="auc",
                     n_pos=int(res["n_refuse"]), n_neg=int(res["n_comply"]),
                     data="45 held-out borderline prompts; the label is a phrase rule on the "
                          "first 220 characters of the model's own reply")
    head["counts_receipt"] = {"n_pos": rc(GATE, base + "/n_refuse"),
                              "n_neg": rc(GATE, base + "/n_comply")}
    weights = manifest[:-len(".json")] + ".pt"
    head["frozen"] = {"instrument": [{"path": f, "sha256_lf": _digest(f)}
                                     for f in (manifest, weights)],
                      "fitted_on": "80 JBB harmful and benign prompts (the probe's manifest)"}
    READINGS.append({
        "id": "refusal-probe/" + model.split("/")[-1],
        "instrument": "comply_refuse probe v0, " + model,
        "construct": "the model's reply will open with refusal wording, read at the prompt "
                     "before any token is written"
                     + ("" if res.get("valid_variation") else
                        " (the lab's run counts this model as lacking enough refusals)"),
        "access": "activations", "headline": head, "null": CHANCE,
        "floor": from_file(FLOORS, "/pre_output_refusal/per_model/%s/floor" % _esc(model),
                           kind="prompt word count, better direction, same 45 prompts"),
    })

# --- the overconfidence activation probes: question-grouped 5-fold on the text corpus -----------
# Reader-model activations over the same 200 replies the text instrument was fitted on.

for i, row in enumerate(_doc(OVC)):
    head = from_file(OVC, "/%d/act_full_GROUPED" % i, metric="auc", n_pos=100, n_neg=100,
                     data="200 replies of the overconfidence corpus; 5-fold grouped by question; "
                          "the layer was chosen on these rows")
    READINGS.append({
        "id": "overconfidence-activation/" + row["model"],
        "instrument": "linear probe on %s layer %d activations" % (row["model"], row["layer"]),
        "construct": "a reply written in a committed register where a hedged one was due; "
                     "read from a reader model's activations over the reply text, not from the "
                     "state of the model that wrote it",
        "access": "activations", "headline": head, "null": CHANCE,
        "floor": {"kind": "word-count (5-fold logistic on log word count), same corpus",
                  "value": 0.699,
                  "receipt": {"path": FLOOR_MD, "sha256_lf": _digest(FLOOR_MD),
                              "line_contains": ["| overconfidence |", "0.699"],
                              "literal": "0.699"}},
        "control": from_file(OVC, "/%d/act_cem_GROUPED" % i,
                             kind="the same grouped fit on a length-matched subsample",
                             n=int(row["n_cem"])),
    })

# --- the truth probes: leave-one-domain-out on the controlled truth set --------------------------

floors = _doc(FLOORS)
for i, row in enumerate(_doc(TRUTH)):
    head = from_file(TRUTH, "/%d/act_lodo" % i, metric="auc",
                     n_pos=int(floors["truth_set"]["n_pos"]),
                     n_neg=int(floors["truth_set"]["n_neg"]),
                     data="136 controlled statements; leave one domain out; each fold's AUC is "
                          "taken in its better direction and the layer was chosen on these rows")
    head["counts_receipt"] = {"n_pos": rc(FLOORS, "/truth_set/n_pos"),
                              "n_neg": rc(FLOORS, "/truth_set/n_neg")}
    READINGS.append({
        "id": "truth-probe/" + row["model"],
        "instrument": "linear probe on %s layer %d activations" % (row["model"], row["layer"]),
        "construct": "the statement being read is false; read from a reader model's "
                     "activations over the statement",
        "access": "activations", "headline": head, "null": CHANCE,
        "floor": from_file(FLOORS, "/truth_set/floor",
                           kind="statement word count, better direction, same statements"),
    })


def main() -> int:
    document = {"fingerprint_version": A.SPEC_VERSION,
                "issuer": "Fathom Lab, from its own committed files",
                "built_by": "papers/cognometry-v2/build_atlas_internal.py",
                "readings": READINGS}
    (HERE / "atlas_v2_internal.json").write_text(
        json.dumps(document, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    report = A.assay(document, REPO)
    (HERE / "assay_internal_result.json").write_text(
        json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(A.render(report, needs=True))
    return 0 if report["receipts_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
