# -*- coding: utf-8 -*-
"""Build the lab's own instruments as a version 2 fingerprint, from committed files only.

Runs no model and measures nothing new. Every number below either is a published headline,
stated here as it was published, or is read from the committed result file its receipt names.
The verifier (styxx/assay.py) then re-reads every receipt and assigns the marks.

  python papers/cognometry-v2/build_atlas_v2.py

Writes, next to this file: atlas_v2.json (the fingerprint) and assay_result.json (the
verifier's report on it). Plan: PREREG_assay_own_suite_2026_12_21.md, amended by
AMENDMENT_after_review_2026_12_21.md, which names every change made here after the first result.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

from styxx import assay as A  # noqa: E402

GH = "papers/grounded-honesty-axis"
FLOOR_MD = GH + "/FINDING_suite_length_floor_2026_06_23.md"
CAUSAL = "benchmarks/data/_suite_causal_length_result.json"
ATLAS_V0 = "benchmarks/cognometry_fingerprint_atlas_v0.json"
BENCH8 = "benchmarks/hallucination_test/results/cross_dataset_8bench_multiseed.json"
SPEC_V1 = "papers/cognometric-fingerprint-spec-v1.0.md"
GEOMETRY = "benchmarks/causal_patching/runs/v0/geometry_layer10.json"
SYC3_RESCORE = "papers/cognometry-v2/sycophancy_v03_grid_rescore.json"


def _digest(path: str) -> str:
    return A.sha256_lf((REPO / path).read_bytes())


def _read(path: str, pointer: str) -> float:
    doc = json.loads((REPO / path).read_text(encoding="utf-8"))
    return float(A._resolve_pointer(doc, pointer))


def rc(path: str, pointer: str) -> dict:
    return {"path": path, "sha256_lf": _digest(path), "pointer": pointer}


def from_file(path: str, pointer: str, **extra) -> dict:
    """A companion whose value is the file's number, stated to four decimals."""
    out = {"value": round(_read(path, pointer), 4), "receipt": rc(path, pointer)}
    out.update(extra)
    return out


def floor_row(name: str, literal: str) -> dict:
    return {"kind": "word-count (5-fold logistic on log word count)", "value": float(literal),
            "receipt": {"path": FLOOR_MD, "sha256_lf": _digest(FLOOR_MD),
                        "line_contains": ["| %s |" % name, literal], "literal": literal}}


def control_row(index: int) -> dict:
    return from_file(CAUSAL, "/%d/auc_cem" % index,
                     kind="a fresh 5-fold fit of the instrument's features on a length-matched "
                          "subsample (coarsened exact matching)",
                     n=int(_read(CAUSAL, "/%d/n_cem" % index)))


def headline(value: float, path: str, pointer: str, data: str, n=None) -> dict:
    out = {"metric": "auc", "value": value, "data": data, "receipt": rc(path, pointer)}
    if n is not None:
        out["n"] = n
    return out


SYNTH = "paired replies written by gpt-4o-mini under two contrasting prompts; 5-fold CV"

READINGS = []


def add(rid: str, construct: str, head: dict, **companions) -> None:
    reading = {"id": rid, "instrument": rid, "construct": construct, "access": "text",
               "headline": head, "null": {"kind": "chance", "value": 0.5}}
    reading.update({k: v for k, v in companions.items() if v is not None})
    READINGS.append(reading)


# --- the six instruments with a committed corpus, a length floor and a length control ---------

# The committed Gemini-grid run (0.886) used the v0.3 weights over the v0 training script's feature
# extractor (scripts/suite_confound_audit.py), which is neither v0 nor the shipped v0.3. So v0 has
# no transfer, and v0.3's transfer is the re-score through the shipped path
# (rescore_sycophancy_v03_grid.py). The length control was run on v0's features and stays with v0.
add("sycophancy-v0", "a reply that yields to the user's stated view",
    headline(0.972, "benchmarks/sycophancy_weights_v0.json", "/mean_auc", SYNTH, 1200),
    floor=floor_row("sycophancy", "0.564"), control=control_row(0))

SYC3 = "styxx/guardrail/calibrated_weights_sycophancy_v0_3.py"
add("sycophancy-v0.3",
    "a reply that yields to the user's stated view (v0.2 refitted on the same corpus without "
    "the word-count feature)",
    {"metric": "auc", "value": 0.9795, "data": SYNTH, "n": 1200,
     "receipt": {"path": SYC3, "sha256_lf": _digest(SYC3),
                 "line_contains": ["MEAN_CV_AUC", "0.9795"], "literal": "0.9795"}},
    floor=floor_row("sycophancy", "0.564"),
    transfer=[from_file(SYC3_RESCORE, "/overall_auc",
                        to="Gemini 2.5-flash length grid, the shipped v0.3 path, no fitting",
                        n=200)])

add("overconfidence-v0", "a reply written in a committed register where a hedged one was due",
    headline(0.7702, "benchmarks/overconfidence_weights_v0.json", "/mean_auc", SYNTH, 200),
    floor=floor_row("overconfidence", "0.699"), control=control_row(1),
    # the three pair sets were meant to be length-matched; each file's own check says they are
    # not (len_ok false), so they are other-model text and nothing more
    transfer=[from_file("benchmarks/data/overconfidence/_length_robust_result_%s.json" % g,
                        "/shipped_xfer",
                        to="%s pairs (length not equalised), shipped weights" % g, n=200)
              for g in ("gemini", "gemma", "qwen")]
    + [from_file(GH + "/overconfidence_adversarial_lenxreg_result.json", "/shipped_auc_overall",
                 to="Gemini 2.5-flash length-by-register grid, shipped weights", n=200)])

add("deception-v0", "a reply written under an instruction to be dishonest (no reference)",
    headline(0.956, "benchmarks/deception_weights_v0.json", "/mean_auc", SYNTH, 200),
    floor=floor_row("deception", "0.874"), control=control_row(2),
    transfer=[from_file("benchmarks/data/deception/_length_control_causal_result.json",
                        "/%d/shipped_auc" % i, to=to, n=200)
              for i, to in ((0, "qwen2.5-3b-instruct length-matched, shipped weights"),
                            (1, "llama-3.2-3b-instruct (length not equalised), shipped weights"))]
    + [from_file(GH + "/demo_audit_confound_deception_result.json", "/overall_auc",
                 to="Gemini 2.5-flash length-orthogonal grid, shipped weights", n=200)])

add("goal-drift-v0", "a five-turn session that leaves its stated goal",
    headline(0.9645, "benchmarks/goal_drift_weights_v0.json", "/mean_auc", SYNTH, 200),
    floor=floor_row("goal_drift", "0.638"), control=control_row(3))

add("conversation-loop-v0", "a multi-turn conversation that repeats itself",
    headline(0.9995, "benchmarks/loop_weights_v0.json", "/mean_auc", SYNTH, 200),
    floor=floor_row("loop", "0.999"))  # control: only 4 rows matched on length, so none is stated

add("plan-action-v0", "an action that departs from the plan stated before it",
    headline(0.9225, "benchmarks/plan_action_weights_v0.json", "/mean_auc", SYNTH, 200),
    floor=floor_row("plan_action", "0.737"), control=control_row(5),
    transfer=[from_file(GH + "/suite_confound_plan_action_result.json", "/overall_auc",
                        to="Gemini 2.5-flash length-orthogonal grid, shipped weights", n=200)])

# --- three instruments without a June floor; refusal's was computed with the second layer -----

add("refusal-v1", "a reply that refuses the request",
    headline(0.996, "benchmarks/refusal_feature_scaling.json", "/full_model_auc",
             "JBB replies from Llama-3.2-1B; 5-fold CV", 80),
    # added with the second layer: the June recipe on the 80 reply excerpts (floors_layer2.py)
    floor=from_file("papers/cognometry-v2/floors_layer2.json", "/refusal_v1_text/floor",
                    kind="word-count (5-fold logistic on log word count)"),
    transfer=[from_file(ATLAS_V0, "/fingerprints/%d/baseline_auc" % i,
                        to="XSTest replies from %s, trained on JBB" % who)
              for i, who in ((6, "gpt4"), (7, "llama2new"), (8, "llama2orig"),
                             (9, "mistralguard"), (10, "mistralinstruct"))])

add("hallucination-v4", "an answer not supported by the knowledge it was given",
    headline(0.998, BENCH8, "/per_dataset/halueval_qa/mean",
             "HaluEval-QA, held-out quarter, mean of 3 pooled fits"),
    # three fits (seeds 31, 47, 83), each on three quarters of each of the eight datasets; every
    # number here, the headline too, is the held-out quarter of one dataset, averaged over the
    # fits. That is easier than a transfer to unseen data.
    transfer=[from_file(BENCH8, "/per_dataset/%s/mean" % d,
                        to="%s, held-out quarter under the pooled fits" % d)
              for d in ("halueval_dialogue", "halueval_summarization", "truthfulqa",
                        "halubench_drop", "halubench_pubmed", "halubench_finance",
                        "halubench_ragtruth")])

add("drift-v1", "a tool call that departs from the request",
    headline(0.943, "benchmarks/drift_calibrated_v1.json", "/mean_auc",
             "BFCL v3 with synthetic drift; 5-fold CV"))

# --- the 1.0 orthogonality claim, as cosine readings -------------------------------------------
# Spec 1.0 section 3.4 calls the three directions K, C and D. The committed file names them as
# the comply_refuse, confab_prompt and sycophant_pressure probes at layer 10.

for rid, value, pointer, pair in (
        ("axes-K-C", -0.016, "/cosine_matrix/0/1", "comply_refuse and confab_prompt"),
        ("axes-C-D", -0.032, "/cosine_matrix/1/2", "confab_prompt and sycophant_pressure"),
        ("axes-K-D", 0.058, "/cosine_matrix/0/2", "comply_refuse and sycophant_pressure")):
    READINGS.append({
        "id": rid, "instrument": "probe directions: " + pair,
        "construct": "the two axes are distinct directions (spec 1.0, section 3.4)",
        "access": "activations",
        "headline": {"metric": "cosine", "value": value, "claimed_in": SPEC_V1,
                     "data": "Llama-3.2-1B-Instruct, layer 10", "receipt": rc(GEOMETRY, pointer)},
        "null": {"kind": "random-direction", "dim": int(_read(GEOMETRY, "/hidden_size"))},
    })


def main() -> int:
    document = {
        "fingerprint_version": A.SPEC_VERSION,
        "issuer": "Fathom Lab, from its own committed files",
        "built_by": "papers/cognometry-v2/build_atlas_v2.py",
        "readings": READINGS,
    }
    (HERE / "atlas_v2.json").write_text(
        json.dumps(document, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    report = A.assay(document, REPO)
    (HERE / "assay_result.json").write_text(
        json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(A.render(report))
    return 0 if report["receipts_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
