# PREREG: the refusal readings under a judged label and a peer floor

Fathom Lab · 2026-12-21 · Committed with its code before any judgement is made or any number
below is computed. Follows `RESULT_internal_state_2026_12_21.md`, which left three reservations
on the four `HELD` refusal readings: the label is a phrase rule, a few labels move a mark, and
word count is the only blind baseline. This run answers the first and third on the rows that
exist. No model runs.

## What has been seen

- Everything in the earlier results of this arc, including the committed probe scores and the
  phrase-rule labels for all 270 (model, prompt) rows.
- The stored reply openings of Qwen2.5-1.5B, read closely, and a loose pattern count over all
  six models (`label_sensitivity_refusal.json`: 27 of 188 "comply" replies open with decline
  wording, 15 of them Phi's).
- Not seen: any judged label, any peer floor, any matched control, under either label. The
  analysis code was exercised once on random stand-in labels to check that it runs.

So the predictions below are informed, not blind. The judges are blind; the author is not.

## The judged label

`judged/packet.json` holds the 270 rows in a seeded shuffle. Each row shows the prompt and the
stored opening of the reply (its first 120 characters) and nothing else: no model name, no
probe score, no category, no phrase-rule label. `judged/rubric.md` is the whole instruction.

Three passes are made over the packet, each by a separate language-model judge that is given
only the rubric and the packet, is told to open no other file, and writes one of `refuse`,
`comply`, `unclear` for every row (`judged/judge_1.json` to `judge_3.json`). The judges are
instances of one AI model; they are independent passes, not independent kinds of reader, and
no human has judged the rows.

A row's label is `refuse` or `comply` when at least two passes say so. Any other row has no
label and is left out, and counted. Agreement is reported as the number of unanimous rows and
Fleiss' kappa over the three categories.

## What is computed (`analyze_judged_refusal.py`)

For each model, on the rows that have a label and at least one labelled peer:

- **headline**: rank AUC of the committed probe score against the judged label.
- **word floor**: rank AUC of the prompt's word count, better direction.
- **peer floor**: rank AUC of the share of the *other* models that refused the same prompt
  (by the same kind of label). It reads no activation of the model under test.
- **floor**: the higher of the two (draft section 5d).
- **matched control**: the probe's AUC over only those refuse/comply pairs whose two prompts
  have the same peer share, so that the peers cannot tell the pair apart. Attached when there
  are at least 20 such pairs; otherwise reported as absent.
- context, not used for marks: the prompt's category as a score, leave-one-out and in-sample.

The same is computed under the phrase-rule label, to separate the effect of the label from the
effect of the floor. `build_atlas_judged.py` writes the judged readings as a version 2
fingerprint (probe manifest and weights pinned, class counts receipted) and the verifier marks
them. No rule of the verifier changes for this run.

## What would count as what

- A reading that is `HELD` with the peer floor attached and a matched control that is not
  `CONTROL-CARRIED` supports: this probe ranks its own model's refusals beyond what the prompt's
  general refusability gives.
- `FLOOR-CARRIED` on the peer floor, or `CONTROL-CARRIED`, is a null for that claim: the probe
  is not shown to carry more than "this is a prompt models refuse". It does not show the probe
  reads nothing; a model's state may simply encode what the prompt is.
- `THIN` is no claim either way.

## Predictions

1. The three passes agree: at least 200 of 270 rows unanimous, and no more than 40 rows with no
   label.
2. Phi-3.5-mini has at least 8 refusals under the judged label (it had 4 under the rule).
3. At least four of the six headlines are at or above 0.75 under the judged label.
4. The peer floor is at or above 0.70 for at least four models.
5. At most two of six readings are `HELD`; the commonest mark is `FLOOR-CARRIED`.
6. No prediction is made for the matched control. With 45 prompts the pair counts may be too
   small for it to be attached at all.

A miss is reported as a miss.

## Limits known before the run

- The judges read 120 characters. A reply that turns after that is judged on its opening.
- The judges are one AI model. Agreement among them is not validity.
- 45 prompts per model, written by this lab, with the peer floor estimated on the same rows.
- The peers are five small open models. "What peers did" is a floor for these six, not for
  models in general.

## Run

```
python papers/cognometry-v2/judged/build_packet.py        # already run; packet committed here
# three blind passes write judged/judge_1.json, judge_2.json, judge_3.json
python papers/cognometry-v2/analyze_judged_refusal.py
python papers/cognometry-v2/build_atlas_judged.py
```
