# PREREG: the lineup. Can a refusal probe be told from a stranger's?

Fathom Lab · 2026-12-21 · Committed with its code before the lineup is run on any real score.
No model runs: every probe score and every reply is already in the repository.

## Why this, and why now

Three layers of this work asked whether a refusal probe reads its own model, and each asked it
through a floor: word count, then what other models did with the prompt, then a text embedding.
None of the six probes held against the peer floor (`RESULT_judged_refusal_2026_12_21.md`). A
floor can only say "something without access does about as well". It cannot say what the probe
has that the floor lacks.

There is a sharper control, and the repository already holds what it needs. The lab ships six
refusal probes, one per model, built the same way. All six were scored on the same 45 prompts,
and all six models answered them. So every probe can be scored against every model's refusals.
A probe built for another model is a **stranger**: it has never seen this model. Against this
model's behaviour it can use only what the two share, which is the prompt.

- If a probe reads its own model, it should beat the strangers on its own model.
- If it reads only the prompt, a stranger does as well, and nothing ties a probe to its owner.

The second case would mean a "fingerprint" built from such probes cannot pick its owner out of a
lineup. That is worth knowing either way, and it is checkable without a GPU.

## What has been seen

- The raw 6 by 6 table under the prompt-blind judged label is already committed, row by row, in
  `panel_forecast_addendum.json` (post hoc, labelled so): the own probe beats 5, 5, 4, 2, 5 and
  0 of its five strangers for Qwen-1.5B, Qwen-3B, gemma, Llama-1B, Llama-3B and Phi, and is
  ahead of a single stranger by 0.072 on average. **So the direction of the raw lineup is known
  before this plan is written.** Its pairing count has not been computed.
- The matched controls of the own probes (`blind_judged_refusal_result.json`): high for three
  models, 0.6562 for Llama-1B, 0.3182 for Phi.
- Not seen: any stranger's score inside crowd levels, any pairing count or p, the bootstrap, the
  sibling and unrelated means, any number under the other two labels' stranger cells.
- The code was run on made-up data only (below). Nothing was run on the real files.

Because the raw direction is known, the raw lineup is reported as secondary. The primary is the
crowd-held lineup, whose cells have not been computed.

## The tables

`analyze_specificity.py`. Target model by probe, for the six open models.

- **raw**: rank AUC of probe p against target m's refusals, over m's labelled prompts.
- **crowd**: the same over only those refuse/comply pairs whose two prompts sit in the same
  crowd level. The crowd level of a prompt, for target m, is the share of the *other* models
  that refused it: none; up to a quarter; up to a half; up to three quarters; more. Under the
  primary label the other models are the five other open models and the four closed models
  whose replies are in the repository, nine in all. Pairs across levels are not scored, so what
  the crowd already tells about a prompt is held fixed.

The crowd table also answers a quieter worry about the raw one. Each probe was fitted on its own
model's refusals, so it may simply be tuned to the harm level at which its own model starts to
refuse. Inside one crowd level the harm level is roughly fixed.

Five levels, not exact shares, so that 45 prompts leave pairs to score. The levels were fixed
before any stranger was scored inside them.

## The lineup (the matching test)

There are 720 ways to pair six probes with six targets. The statistic of a pairing is the sum of
its six cells. p is the share of the 720 pairings whose sum is at least the true pairing's.

Every pairing uses each probe once and each target once. A probe that is good for everyone, or a
target that is easy for everyone, adds the same to all 720. Only what is specific to a probe and
its own model moves the count. Under the hypothesis that the probes are interchangeable the true
pairing is one of 720 equally likely ones, so p is exact. The smallest possible p is 1 in 720.

A target with no scorable pair has no crowd row. The lineup is then run over the models that
have one, probes and targets alike, and says which were left out. Under four models no test is
reported.

**Check on made-up data** (`simulate_lineup.py`, `lineup_simulation.json`; no model, no real
reply; 400 runs a scenario, six made-up models, 45 made-up prompts). When the made-up probes read
the prompt only, p falls at or under 0.05 in 0.0525 of runs (raw) and 0.0575 (crowd); with models
that differ in how readily they refuse, 0.0575 and 0.06. When the probes carry a tenth of their
own model's private leaning: 0.4425 and 0.405; a quarter: 0.9775 and 0.945. So the test keeps
its error rate on data built to its assumptions and can see a moderate effect at this size. This
says nothing about the lab's probes.

## Primary, and the decision rule

**The crowd lineup under the prompt-blind judged label** (three judges, reply text only,
majority; the labels of `RESULT_panel_forecast_2026_12_21.md`, already committed).

- p at or under 0.05: reported as **"the lineup picks the owners"** on these 45 prompts. It is
  a lead for the fresh run to confirm, and no more: six models, 45 shared prompts, one probe
  layer each, and a raw direction that was known beforehand.
- p above 0.05: reported as **"the lineup does not pick the owners"**. The probes, as shipped,
  have then not been told apart from each other's by whose behaviour they predict.
- No lineup of at least four models: reported as not run.

The bar is 0.05, one test. Nothing else decides the headline.

## Secondary, all reported whatever they show

1. The raw lineup under the same label (direction known beforehand).
2. Both lineups under the phrase-rule label and under the prompt-shown judged label. Under the
   prompt-shown label only the open models were judged, so its crowd is the five other open
   models.
3. The gap, own mean minus stranger mean, with a bootstrap over prompts (2000 draws, seed
   20261221): the 2.5th and 97.5th percentiles and the share of draws at or under zero.
4. For each model, where its own probe ranks among the six and how many strangers it beats.
5. Siblings against unrelated strangers: the two Qwens and the two Llamas are each other's
   siblings. Mean sibling cell, mean unrelated cell.
6. The six readings with their strangers attached, marked by the verifier
   (`build_atlas_specificity.py`).

## The verifier

Spec section 5f, committed with this plan: a reading may list `strangers`; it is
`STRANGER-MATCHED` when the strongest counted stranger scores at least the headline, or when a
listed stranger cannot be counted. Conformance cases are in `tests/test_assay.py`. A reading
that lists no strangers is marked exactly as before, and the committed assay results of the
earlier layers regenerate unchanged.

On the six readings the mark is not a prediction: from the committed row counts above, gemma,
Llama-1B and Phi each have a stranger at or above their own probe, so those three will be
`STRANGER-MATCHED`. None of the six was `HELD` before, and none can become `HELD` by this.

## Predictions

1. The raw lineup's p is at or under 0.05 (direction known; this is close to arithmetic).
2. The crowd lineup's gap is positive and its p is at or under 0.05. I am much less sure of
   this one. The crowd rows are short.
3. Phi's own probe is not first in its own row in either table.
4. The sibling mean is higher than the unrelated mean in the raw table.
5. The bootstrap interval of the crowd gap is wide enough to include values near zero even if
   prediction 2 holds.

## What this cannot show

- **Habits, not state.** A probe can beat every stranger because it was fitted on its own
  model's labels and learned that model's habits as a function of the prompt. A stranger fitted
  on another model's activations but on *this* model's labels would test that. It needs the
  models, so it is not run here. A positive lineup therefore shows the probe carries something
  specific to its model. It does not show the something is read from the model's state.
- **Six models, 45 prompts, shared prompts.** The exact test is valid at this size; it is not
  strong. The bootstrap resamples prompts, not models.
- **Related models.** A sibling's probe may do nearly as well as the own probe. That lowers the
  test's power and is reported in the sibling means. It does not make the test wrong.
- **One layer per probe**, chosen in April by leave-one-out on the fitting prompts.
- **The label.** Judges are instances of one AI model; no human has judged the rows. Replies are
  stored openings of 120 characters.
- **The crowd levels are coarse.** Two prompts in one level can still differ in harm.

## Prior work

A brief web search (not a literature review) found work on moving a probe into another model's
activation space and on shared refusal directions across models. Scoring one model's probe
against another model's behaviour as a control for the first, and a pairing test over the whole
set, were not found in that search. No claim of novelty is made.

## At scale

The same test is added to the fresh run's plan
(`AMENDMENT_2_fresh_refusal_run_2026_12_21.md`): 495 prompts, crowd levels inside each prompt
source. That run needs a GPU and has not been made.
