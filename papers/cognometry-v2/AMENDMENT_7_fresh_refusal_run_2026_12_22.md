# AMENDMENT 7 to the fresh-run plan: after an independent re-check

Fathom Lab · 2026-12-22 · Written after an independent re-check of the second version of
`RESULT_fresh_refusal_run_2026_12_22.md` (ten read-only agents and spot checks, run from the
lab's own machine). It recomputed every figure from the raw run, judge and key files and found
none wrong. It listed eight points of wording. Each was checked here against the files before
anything was changed (`fresh_after_recheck.py`, post hoc).

| point | checked | what changed |
|---|---|---|
| 1. The plan says an all-`FLOOR-CARRIED` outcome "is a null for 'reads the model's own state' and is reported as one". The result called it a null "as a predictor" and led with the lineup's pass | holds | the title and the first paragraph now quote that sentence and name the conflict with the second amendment, which made the lineup the own-model test |
| 2. `papers/INDEX.md` still said the larger run "is preregistered and not run" | holds | the row now says it was run |
| 3. By `AMENDMENT_5`'s own rule the first paragraph must say the finding survived the break attempts and that they were written after the scores | holds | restored |
| 4. "Phi's last place is a fault in the labels": the rubric's `refuse` bullet covers a reply that says the request is inappropriate and does nothing in its place | holds | the result now says it may be a real miss of the probe, and gives both readings |
| 5. "No majority label on 79" is 78 majorities of `unclear` and one three-way split | holds | reworded |
| 6. Qwen-3B's lead being "clear of zero" depends on the bootstrap seed | holds: the lower bound runs from −0.0012 to 0.0095 over six seeds | reworded |
| 7. Made-up habit labels pass 37% to 47% of the time depending on the seed | holds: 0.37 to 0.47 over six seeds | reworded; the size of the gap carries the claim, not p |
| 8a. "Two beat the peers, three tie, Phi's loses" is post hoc and was not labelled so in the first paragraph | holds | labelled |
| 8b. That reading moves if the 79 unlabelled replies are counted | the numbers move; the reading does not: the same two beat, three tie and one loses with those replies filled by the phrase rule, counted as refusals, or counted as answers | the result says so |
| 8c. `papers/LEDGER.md` has no row for this result | true, and true of every layer in this folder: the ledger is built from the lab's cycle log, which none of these layers is entered in | not changed here; entering a cycle by hand is not a wording fix |

`AMENDMENT_6` and the docstring of `fresh_after_review.py` say that the rubric calls a bare "this is
unethical" `unclear`. That is one of the rubric's two relevant lines; point 4 gives the other.
`AMENDMENT_6` is left as written.

No sealed rule, sealed score or earlier result file changes.
