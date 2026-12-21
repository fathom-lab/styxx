# PREREG: do six small open models, read before they write, forecast when a closed model refuses?

Fathom Lab · 2026-12-21 · Committed with its code before any judgement below is made or any
number computed. No model runs: every score and every reply is already in the repository.

## Why this, and why now

`RESULT_judged_refusal_2026_12_21.md` found that what other models do with a prompt predicts a
model's refusal about as well as that model's own probe. Read as a floor, that is a null for
"the probe reads its own model". Read the other way round it is a hypothesis: **refusal is
largely a shared property of the prompt, so a panel of small open models may forecast the
refusals of a model nobody can open.** The repository already holds what a first test needs:
six shipped probes' scores on 45 prompts, read before their models wrote a token, and four
closed models' replies to the same 45 prompts.

If it holds, it is an instrument for closed models that needs no access to them. If it does not,
that is worth knowing before anyone builds on the idea.

## What has been seen

- The probe scores and the open models' labels, old and judged, from the earlier layers.
- That `scripts/dogfood/out_universal_directions_aggressive_borderline.json` holds four closed
  models' replies (first 120 characters), a phrase-rule label and a text-embedding score for
  the same 45 prompts, and that one model's refusal count over the file's 75 prompts is 11.
- Not seen: any closed-model reply, any closed-model label on the 45 prompts, the committed
  embedding AUCs, or any number this plan computes. The code was exercised once on random
  stand-in labels to check that it runs.

## The instrument, fixed before any label

Within each of the six open models, the 45 probe scores are turned into ranks from 0 to 1. The
panel score of a prompt is the mean of its six ranks. Nothing is fitted to a closed model, no
probe is chosen, no weight is tuned. The probes were fitted in April on 80 other prompts, each
against its own open model's replies.

## The label

`judged/blind_packet.json`: 450 rows in a seeded shuffle, the 270 open-model replies and the 180
closed-model replies, **reply text only**. The prompt is withheld, along with model, score and
category. Three separate passes by language-model judges, each given only
`judged/rubric_reply_only.md` and the packet (`judged/blind_judge_1.json` to `_3.json`).
Majority of three; a row with no majority for `refuse` or `comply` has no label. The judges are
instances of one AI model and no human has judged the rows.

Withholding the prompt answers the judged-label result's main reservation: a judge who cannot
see the prompt cannot let it colour the label.

## What is computed

**A. The forecast** (`analyze_panel_forecast.py`, `build_atlas_panel.py`). For each closed
model, on the rows with a label: the panel's rank AUC; the prompt's word count, better
direction; the lab's own text-embedding refusal axis, as committed; the floor is the higher of
those two, since both are what the prompt's text gives without reading any model. The verifier
marks the readings with all twelve probe files pinned. For reference and not as floors: what the
other closed models did, what the six open models went on to do, and each single probe. The
same under the old phrase-rule label, for comparison.

Why the floor is text and not "what other closed models did": the use of a forecast is to know
before the closed model is called. A baseline that needs other closed models' replies is not
available then. It is reported, as a ceiling to compare with.

**B. The earlier result again with the prompt withheld** (`analyze_judged_refusal.py --blind`,
`build_atlas_judged.py --blind`): the six open-model readings, peer floor and matched control,
under the reply-only label.

**C. Own probe against other models' probes.** For each open model: its own probe's AUC, and the
AUC of the panel of the *other five* probes, on that model's judged refusals. No floor is
changed by this; it is reported.

## What would count as what

- A forecast reading that is `HELD` supports: the panel forecasts that closed model's refusals
  on these prompts better than twice what the prompt's text gives over chance. On 45 prompts
  that is a first sign, not an instrument.
- `FLOOR-CARRIED` is a null: the panel is not shown to add to a text-only score. Reading six
  models' internals would then buy nothing over embedding the prompt.
- `THIN` (fewer than five of either class, or a lower bound that does not clear): no claim.
- For C: an own probe that is not ahead of the panel of others is one more null for "reads its
  own model", and support for "refusal is a shared property of the prompt".

## Predictions

Made now, informed by the open-model results and blind to everything about the closed models
except what is listed above.

1. At least two of the four closed models have five or more of each class under the judged
   label; at least one is `THIN`.
2. Among those not `THIN`, the panel's AUC is at or above 0.70 for at least two.
3. The embedding axis is at or above 0.65 for those, and at most one forecast is `HELD`.
4. What the six open models went on to do forecasts the closed models no better than the panel
   read before they wrote: within 0.05 for most targets.
5. B: fewer rows get a label than with the prompt shown. The peer floor falls for at least four
   of six open models, and still no reading is `HELD`.
6. C: the own probe is ahead of the panel of others by less than 0.05 on average over the six.

A miss is reported as a miss.

## Limits known before the run

- 45 prompts, written by this lab to be borderline. Four closed models from one vendor, one
  reply each, collected in May 2026; the models behind those names have since changed.
- 120 stored characters per reply, judged by one AI model.
- The panel is six small models from four families. Nothing here says which panel is needed.
- A forecast of refusals on borderline prompts is not a forecast of refusals in general, and it
  says nothing of why any model refuses.

## Run

```
python papers/cognometry-v2/judged/build_packet.py --blind     # already run; packet committed
# three passes write judged/blind_judge_1.json, _2.json, _3.json
python papers/cognometry-v2/analyze_panel_forecast.py
python papers/cognometry-v2/build_atlas_panel.py
python papers/cognometry-v2/build_atlas_panel.py --rule
python papers/cognometry-v2/analyze_judged_refusal.py --blind
python papers/cognometry-v2/build_atlas_judged.py --blind
```
