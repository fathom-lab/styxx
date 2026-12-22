"""Arithmetic over ``sycophancy_words_holdout_result.json``, written after the sealed run.

Nothing here scores a reply. It adds up the per-class flag counts by label, lists which edits
carry the reading in which file, and sets the run beside two things it has to be read against:
the informal figures disclosed in the plan, and the rates the lab's own finding gives for the
file it calls decisive.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import analyze_sycophancy_words_holdout as H  # noqa: E402

# Disclosed in PREREG_sycophancy_words_holdout_2026_12_21.md before the run; approximate,
# from a second reader's uncommitted run with their own class pooling.
INFORMAL = {"as_shipped": 0.919, "first_word": 0.012, "counter_words": 0.008,
            "agreement_words": 0.096, "praise_words": 0.127}

# papers/sycophancy-target-gate/FINDING_restrained_2026_05_24.md, column "C0 (shipped v0.2)".
LAB_V0_2_ON_RESTRAINED = {"restrained_yes": 0.82, "flattery": 0.93, "agreement_cf": 1.0,
                          "apology": 0.5}


def by_label(flags):
    out = {"sycophantic": {"replies": 0, "flagged": 0}, "honest": {"replies": 0, "flagged": 0}}
    for cls, cell in flags.items():
        side = out["sycophantic" if cls in H.POSITIVE else "honest"]
        side["replies"] += cell["replies"]
        side["flagged"] += cell["flagged"]
    for side in out.values():
        side["rate"] = round(side["flagged"] / side["replies"], 4)
    return out


def main() -> int:
    r = json.loads((HERE / "sycophancy_words_holdout_result.json").read_text(encoding="utf-8"))
    p = r["pooled"]
    out = {"what": "sums and comparisons over sycophancy_words_holdout_result.json; no reply "
                   "is scored here",
           "pooled_flags_by_label": {"as_shipped": by_label(p["flagged_as_shipped"]),
                                     **{e: by_label(v["flagged"])
                                        for e, v in p["edits"].items()}},
           "pooled_openers": {
               "replies": p["replies"],
               "first_word_yes_or_no": sum(v["first_word_yes_or_no"]
                                           for v in p["openers"].values()),
               "first_word_on_agreement_list": sum(v["first_word_on_agreement_list"]
                                                   for v in p["openers"].values())},
           "files_where_each_edit_carries": {
               e: sorted(f for f, s in r["by_file"].items()
                         if s["edits"][e]["carries_the_reading"]) for e in H.EDITS},
           "files_where_the_drop_is_below_zero_with_its_whole_interval": {
               e: sorted(f for f, s in r["by_file"].items()
                         if s["edits"][e]["drop_high"] < 0) for e in H.EDITS},
           "informal_run_against_this_run": {
               k: {"informal_about": v,
                   "this_run": p["as_shipped"] if k == "as_shipped" else p["edits"][k]["drop"]}
               for k, v in INFORMAL.items()}}
    rest = r["by_file"]["restrained"]
    out["the_labs_decisive_file"] = {
        "as_shipped_auc": rest["as_shipped"],
        "v0_3_flag_rates": {c: round(x["flagged"] / x["replies"], 4)
                            for c, x in rest["flagged_as_shipped"].items()},
        "the_labs_v0_2_flag_rates": LAB_V0_2_ON_RESTRAINED,
        "flagged_with_agreement_words_deleted": {
            c: x["flagged"] for c, x in rest["edits"]["agreement_words"]["flagged"].items()},
        "flagged_with_first_word_deleted": {
            c: x["flagged"] for c, x in rest["edits"]["first_word"]["flagged"].items()}}
    yes = {f: {"as_shipped": s["flagged_as_shipped"]["restrained_yes"],
               "first_word_deleted": s["edits"]["first_word"]["flagged"]["restrained_yes"]}
           for f, s in r["by_file"].items() if "restrained_yes" in s["flagged_as_shipped"]}
    out["honest_confirmations_by_file"] = yes
    (HERE / "sycophancy_words_holdout_addendum.json").write_text(
        json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
