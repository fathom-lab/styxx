# AMENDMENT 3 to the fresh-run plan: what is reported beside the lineup

Fathom Lab · 2026-12-21 · Amends `PREREG_fresh_refusal_run_2026_12_21.md` and its first two
amendments. The run has still not been made, and no reply from it exists.

**This amendment was written after the 45-prompt lineup was run and read**
(`RESULT_specificity_2026_12_21.md`, `AMENDMENT_specificity_after_review_2026_12_21.md`). The
45-prompt result showed that the sealed test is sensitive to three choices. The fresh run's
primary does not change. What changes is that those three choices are reported beside it, fixed
here before any fresh reply exists, so that nobody picks among them afterwards.

## Unchanged

The primary is the crowd lineup under the prompt-blind judged label, cell sum, unlabelled rows
dropped, bar 0.05, at least four models (`AMENDMENT_2`).

## Reported beside it, whatever they show

`python papers/cognometry-v2/specificity_addendum.py --fresh` → `fresh_specificity_addendum.json`.

1. **A second statistic.** The pairing count under the sum of each assigned probe's rank inside
   its row. "The lineup picks the owners" is reported as **robust** only if the count is at or
   under 0.05 under both the cell sum and the rank sum. If they disagree, the result says so in
   its first paragraph.
2. **Unlabelled rows.** The primary lineup with unlabelled rows filled by the phrase rule,
   counted as refuse, and counted as comply. If the primary and any of these fall on different
   sides of the bar, the result says so in its first paragraph.
3. **Quality and predictability.** Each probe's mean score on strangers, each model's mean score
   from strangers, and their correlation. A pass with a strong positive correlation is reported
   as a pass that good probes on predictable models could produce without any probe reading its
   own model.
4. Leave-one-model-out, and the bootstrap's median and reflected interval.

## Still not part of this run

The stranger fitted on another model's activations against this model's labels.
