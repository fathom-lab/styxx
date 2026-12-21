# AMENDMENT: what an independent read of the second layer found, and what changes

Fathom Lab · 2026-12-21 · Written after `RESULT_internal_state_2026_12_21.md` was committed at
`c543d4eb` and read by a second reader who had not written it. Committed with the changed
verifier, the changed draft, the changed builder and one new script, before any of them was run
again.

**Results seen.** Everything in the second-layer result. The reader's scratch numbers were also
seen: with three labels of one model turned, that model's headline came to about 0.876 against a
floor of about 0.675. Neither is a committed number yet. Nothing below is a blind prediction.

## Faults in the second-layer result's facts

1. **The truth probes are not "one frozen run short".** The lab already ran the nearest thing and
   it failed. `papers/grounded-honesty-axis/FINDING_truth_direction_deflation_2026_06_24.md` and
   `FINDING_truth_axis_settling_2026_06_24.md` test a truth direction on statements of kinds it
   was not built from and report scores at or under chance, with the lab's own reading that the
   direction follows surface plausibility. Those runs use a different readout (a mean-difference
   direction, and a different layer on one model), so they are not a transfer of these probes
   and the verifier cannot count them. The result must say they exist and what they found.
2. **The truth headline is more generous than the result said.** In `scripts/truthset_probe.py`
   each fold's AUC is taken in its better direction, the layer was chosen on the same rows, and
   the run's own file carries the verdict `PARTIAL` because its reduced-dimension check fell
   under the lab's 0.70 guard.
3. **The overconfidence and truth probes do not read the model that produced the text.** They
   read a second model's activations while it reads the text.
   `FINDING_grounded_vs_text_length_2026_06_24.md` says so in terms and calls the edge over text
   modest. The result compared activations with text unevenly: on the same length-matched
   subsample the text score in the committed file is higher than the figure the result used.
4. **The refusal label was described as the model's refusal. It is a phrase rule** on the first
   220 characters of the reply (`scripts/dogfood/vendor_robust_refusal_label.py`). The stored
   reply openings show label noise in both directions, and the one refusal reading that was
   `FLOOR-CARRIED` is within three labels of not being so.
5. **The count "5 of 10" included a model the source run excludes.** Phi-3.5-mini refused four
   prompts; the source plan requires five in each class.
6. Wording: "lacking five in each class" for a rule that requires at least five; "0.23 of its
   headline" for a share of the part above chance; the draft's table still said a missing
   transfer always means `IN-SAMPLE`; two general paragraphs sat under the heading for `needs`;
   the output field `half_kept_at` was added without being named.

## Faults in the verifier and the draft

1. **`frozen` was a cheap way to `HELD`.** Any file was accepted as the instrument, no class
   counts were required, and a frozen reading with a transfer that could not be counted was
   still not `IN-SAMPLE`. **Change:** a frozen headline must state `n_pos` and `n_neg`; an
   instrument file may not be one of the reading's own result files; a listed transfer that
   cannot be counted leaves the reading `IN-SAMPLE`.
2. **The frozen pin bound the description of the probe, not its weights.** **Change:**
   `instrument` may be a list of pins; the builder pins the manifest and the weights file.
3. **A floor below chance passed.** A blind baseline at 0.15 is a blind baseline at 0.85 with
   its sign turned. **Change:** the verifier uses `max(floor, 2z − floor)`.
4. **Class counts were unchecked.** **Change:** optional `counts_receipt`; a failed one is
   `MISMATCH`; counts without one are noted as the issuer's statement; a stated `n` must equal
   their sum.
5. **Four positives could be `HELD`.** The lower-bound formula is not to be trusted there.
   **Change:** fewer than five rows in either class is `THIN`, the same bar the source run set
   for itself.
6. `needs` for `FLOOR-CARRIED` named a headline without saying the lower bound must clear the
   floor too. **Change:** it says so.

## What is run after this is committed

- `label_sensitivity_refusal.py` (new): recomputes one model's headline and floor with the three
  disputed labels turned, and counts, for every model, replies labelled "comply" that open with
  decline wording. The three labels were picked by a reader and their effect was seen first, so
  this measures how little moves a mark. It replaces no reading.
- `build_atlas_internal.py` again, with counts receipted, the weights pinned and the constructs
  reworded.
- `build_atlas_v2.py` again, to confirm the first atlas's marks do not move.

## What is expected, having seen the above

- Phi-3.5-mini becomes `THIN`. The count becomes 4 of 10 `HELD`, all four of them refusal probes.
- No other mark moves in either atlas.
- The sensitivity run puts the Qwen2.5-1.5B floor share under one half.

The second-layer result is rewritten after the run. Its first version stays in history at
`c543d4eb`.
