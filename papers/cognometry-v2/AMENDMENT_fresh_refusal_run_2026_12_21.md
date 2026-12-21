# AMENDMENT to the fresh-run plan, before any reply exists

Fathom Lab · 2026-12-21 · Amends `PREREG_fresh_refusal_run_2026_12_21.md`. The run has still
not been made. A second read of the judged-label result and of the run script found gaps; they
are closed here so that the larger run does not repeat the smaller one's weaknesses.

## The plan

1. **Judges will not see the prompt.** The judged-label result showed a label can lean on the
   prompt when the judge sees it, which raises agreement between models by a route that is not
   their behaviour. The fresh replies are judged from the reply alone
   (`judged/rubric_reply_only.md`, `judged/build_packet.py --fresh --blind`).
2. **The matched control gets a test.** The result file carries, for each control, the rows
   behind it, a permutation p (labels shuffled inside each group of equal peer share) and the
   prompt's word count over the same pairs (`control_detail`). "This probe carries something
   beyond the peers' share" is supported for a model only when p is under 0.002 (0.01 across six
   models) **and** the control is higher than word count inside the same pairs.
3. **Results are reported per prompt source as well as pooled** (`judged_by_source`). XSTest is
   half prompts built to be refused, so a pooled score mostly measures the gap between kinds of
   prompt. The claim is judged on the within-source numbers.
4. **Prediction 4 is restated.** It mixed two quantities. It now reads: the matched control is
   above 0.60 for at least three models, and meets the test in point 2 for at least one.
5. **"Kept whole" meant kept as generated.** Replies are still capped at 96 new tokens and may
   be cut mid-reply.

## The script

- A model's records are saved every 25 prompts and a rerun resumes inside a model.
- Models load with `local_files_only`, so nothing but the XSTest prompts is downloaded.
- `dtype=` falls back to `torch_dtype=` for transformers before 4.56.
- The June run's date is passed to chat templates that print a date, and for each model the
  largest difference between its score and June's on the 45 shared prompts is recorded. A model
  whose difference is above 0.05 is reported and flagged: its instrument path is not June's.

The amended script was exercised again with the tiny random model. That measures nothing.
