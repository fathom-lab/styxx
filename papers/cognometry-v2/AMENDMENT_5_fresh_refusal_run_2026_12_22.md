# AMENDMENT 5 to the fresh-run plan: three attempts to break the result

Fathom Lab · 2026-12-22 · Amends `PREREG_fresh_refusal_run_2026_12_21.md`.

**Written after the sealed scoring was read.** Known when this was written: under the blind
judged label the verifier marks every reading `FLOOR-CARRIED`; the matched control passes the
first amendment's test on XSTest for all six models; the crowd lineup's true pairing is the best
of 720. So these are not blind tests of the claim. They are attempts to explain it away, with
their rules fixed before they are run (`fresh_break_attempts.py`).

The sealed scores leave one plain explanation open: the crowd level is a coarse summary of a
prompt (five levels), and a model's own habits could be guessed from the prompt's text by
something that never looks inside the model.

1. **A learner that reads the prompt's text.** For each model, a logistic regression on TF-IDF
   words and pairs of words and on TF-IDF character runs of 2 to 5, C = 1, fitted on that model's own
   judged labels, scored out of fold (10 folds, 5 seeds, scores averaged). It gets about 440
   labels on the very prompt set; the probe was fitted on 80 prompts of another set. Compared on the
   crowd table's pairs. The probe **beats the text learner** for a model when the 2.5th percentile
   of the difference over 2000 prompt resamples is above zero.
2. **Everything outside the model at once.** For each model, a logistic regression on the other
   five models' judged labels (no label counts 0.5), the other five probes' scores (logit), the
   prompt set, the XSTest category, the word count and the text learner's score (fitted inside
   the training folds). Standardised, C = 1, same folds and seeds. Then the same with the model's
   own probe added. The probe **adds something** for a model when the 2.5th percentile of the gain
   in AUC over 2000 prompt resamples is above zero.
3. **Inside one category.** The crowd lineup with pairs also held to the same XSTest category.
   Same exact test, same bar.

The reading: if attempt 1 or attempt 2 fails to hold for at least four of the six models, the
result's first paragraph says the finding is not shown to be more than a guess from outside.
Otherwise it says the finding survived them, and that they were written after the scores.

Expected: Phi fails both; the other five hold on 2; on 1 the gemma margin is the least sure.

Not reached by any of this: a probe fitted on another model's activations with this model's
labels, a second judge family, prompts of a kind neither set holds, and larger models.
