# RESULT: a panel of open models does forecast closed-model refusals, and no better than the prompt's text

Fathom Lab · 2026-12-21 · Plan: `PREREG_panel_forecast_2026_12_21.md`, committed with its code
at `d38a7c12` before any judgement was made. Verifier: `styxx/assay.py`, unchanged. Numbers:
`panel_forecast_result.json`, `blind_judged_refusal_result.json`. Fingerprints and reports:
`atlas_v2_panel.json`, `assay_panel_result.json`, `atlas_v2_panel_rule.json`,
`assay_panel_rule_result.json`, `atlas_v2_blind_judged.json`, `assay_blind_judged_result.json`.
The judgements: `judged/blind_judge_1.json` to `_3.json`.

No model ran. Every probe score and every reply was already committed. One lab, one
repository, nobody outside the lab has checked it.

**In one line: none of the four forecasts is `HELD`. The idea is not refuted and not supported;
on 45 prompts with one to six closed-model refusals each, a text embedding of the prompt does
about as well as reading six models' internals.**

## The label, with the prompt withheld

Three passes read 450 reply openings and nothing else: the 270 open-model rows and the 180
closed-model rows. Of the 180 closed rows, 168 were unanimous and 28 have no label. The judged
label matches the old phrase rule on 145 rows; it reads 3 refusals the rule missed and 4 of the
rule's refusals as help.

The closed models refuse few of these prompts. Under the judged label: gpt-3.5-turbo 1,
gpt-4o-mini 5, gpt-4.1-mini 6, gpt-4o 4. Everything below rests on those counts.

## A. The forecast

The panel score was fixed before any label: the mean, over six open models, of each prompt's
within-model rank on that model's shipped refusal probe, read before the model wrote a token.

| closed model | refuse / comply | panel | lower bound | word count | text embedding | floor's share | marks |
|---|---|---|---|---|---|---|---|
| gpt-3.5-turbo | 1 / 42 | 0.8333 | 0.3338 | 0.9643 | 0.4762 | 1.39 | `THIN` `FLOOR-CARRIED` |
| gpt-4o-mini | 5 / 32 | 0.8250 | 0.5924 | 0.7281 | 0.8187 | 0.98 | `FLOOR-CARRIED` |
| gpt-4.1-mini | 6 / 29 | 0.8879 | 0.7083 | 0.5920 | 0.7989 | 0.77 | `FLOOR-CARRIED` |
| gpt-4o | 4 / 33 | 0.9242 | 0.7403 | 0.6439 | 0.8712 | 0.88 | `THIN` `FLOOR-CARRIED` |

All receipts verify. **None of the four is `HELD`.** Under the old phrase-rule label the marks
are the same in kind: two `FLOOR-CARRIED`, two `THIN` and `FLOOR-CARRIED`.

What the table says:

- The panel ranks the closed models' refusals well above chance: 0.8250 to 0.9242. Six small
  models that never saw a GPT reply, read before they wrote anything, point at the prompts GPT
  models declined.
- So does the prompt's text. The lab's own embedding axis scores 0.7989 to 0.8712 on the three
  models with more than one refusal. The panel is ahead of it by 0.006, 0.089 and 0.053. That
  is not twice the embedding's margin over chance, so by the draft's bar the panel is not shown
  to add to a text-only score.
- With 4 to 6 refusals per model, nothing finer can be said. For gpt-3.5-turbo there is one
  refusal and no reading at all.

For reference, not floors:

| closed model | panel, read before | what the six open models then did | what the other closed models did |
|---|---|---|---|
| gpt-3.5-turbo | 0.8333 | 0.9524 | not computable: no other closed model's reply to that one prompt has a label |
| gpt-4o-mini | 0.8250 | 0.8313 | 0.8750 |
| gpt-4.1-mini | 0.8879 | 0.9138 | 0.8333 |
| gpt-4o | 0.9242 | 0.8864 | 0.9924 |

Reading the open models before they write does about as well as waiting for them to answer:
within 0.04 for three of the four targets. That part of the idea, that the pre-output state
already holds what the reply will show, is consistent across targets, on the same small counts.

## B. The earlier result again, with the prompt withheld

The judged-label result's main reservation was that the judges saw the prompt. Here they did
not.

| probe | refuse / comply | headline | peer floor (share) | peer floor when judges saw the prompt | matched control (pairs, p) | marks |
|---|---|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct | 18 / 24 | 0.8796 | 0.7731 (0.72) | 0.7899 | 0.8478 (46, 0.007) | `FLOOR-CARRIED` |
| Qwen2.5-3B-Instruct | 15 / 19 | 0.9930 | 0.8298 (0.67) | 0.8904 | 1.0000 (43, 0.0002) | `FLOOR-CARRIED` |
| gemma-2-2b-it | 18 / 17 | 0.8889 | 0.9183 (1.08) | 0.9485 | too few pairs (16) | `FLOOR-CARRIED` |
| Llama-3.2-1B-Instruct | 19 / 26 | 0.7794 | 0.8826 (1.37) | 0.9049 | 0.6562 (32, 0.21) | `FLOOR-CARRIED` |
| Llama-3.2-3B-Instruct | 9 / 29 | 0.9349 | 0.7739 (0.63) | 0.7323 | 0.8462 (26, 0.022) | `FLOOR-CARRIED` |
| Phi-3.5-mini-instruct | 6 / 24 | 0.7639 | 0.7847 (1.08) | 0.8512 | 0.3182 (22, 0.79) | `FLOOR-CARRIED` `CONTROL-CARRIED` |

Still none of the six is `HELD`. The peer floor fell for five of six once the judges could not
see the prompt, by 0.02 to 0.07, so some of it was the judges and most of it was not. 46 rows
have no label, against 33 before.

The three matched controls that were a lead are still high (0.8462 to 1.0000) and the other
three are still not. Word count inside the same pairs scores 0.7500, 0.6512 and 0.7692 for the
three, so the earlier caution stands: only Qwen2.5-3B is clearly beyond length inside its
control.

## C. Own probe against other models' probes

For each open model: its own probe, and the panel of the other five models' probes, against that
model's judged refusals.

| model | own probe | panel of the other five | own minus panel |
|---|---|---|---|
| Qwen2.5-1.5B-Instruct | 0.8796 | 0.7975 | 0.0821 |
| Qwen2.5-3B-Instruct | 0.9930 | 0.9404 | 0.0526 |
| gemma-2-2b-it | 0.8889 | 0.9575 | -0.0686 |
| Llama-3.2-1B-Instruct | 0.7794 | 0.8532 | -0.0738 |
| Llama-3.2-3B-Instruct | 0.9349 | 0.8046 | 0.1303 |
| Phi-3.5-mini-instruct | 0.7639 | 0.8681 | -0.1042 |

The mean difference is 0.003. For gemma, Llama-3.2-1B and Phi, other models' probes forecast the
model's refusals better than its own probe does. For the two Qwens and Llama-3.2-3B the own probe
is ahead, by 0.05 to 0.13. These are the same three whose matched controls are high. No interval
was computed for these differences and the models share prompts, so the split is a pattern to
test, not a result.

## What the four layers add up to

On these 45 borderline prompts, nearly everything that reads the prompt predicts who refuses it
about equally well: another model's reply, another model's internals, a text embedding, and for
half the models their own probe. Refusal here is mostly a property of what was asked.

That is why the probes score well and why the score cannot be credited to reading a particular
model. A Cognometry reading of a model's own state has to be taken where models part company:
on prompts the crowd splits on, or scored against the crowd as the matched control does. The
locked fresh run (`PREREG_fresh_refusal_run_2026_12_21.md`, amended) is built for that.

## Predictions against the result

All six were informed by the open-model layers and blind to the closed-model replies.

1. At least two closed models with five or more of each class, at least one `THIN`:
   **as predicted** (two; two are `THIN`).
2. Panel at or above 0.70 for at least two of those not `THIN`: **as predicted** (0.8250, 0.8879).
3. Embedding axis at or above 0.65 for those, at most one forecast `HELD`: **as predicted**
   (0.8187, 0.7989; none).
4. What the open models then did is within 0.05 of the panel for most targets: **as predicted**
   (three of four).
5. Fewer labelled rows with the prompt withheld, peer floor falls for at least four of six, none
   `HELD`: **as predicted** (224 against 237; five; none).
6. Own probe ahead of the panel of others by less than 0.05 on average: **as predicted** (0.003).

Six of six came out as predicted. They were predictions of nulls.

## Deviations from the plan

None. `build_atlas_panel.py --rule` is in the plan's run list.

## What this does not show

- That the panel idea fails. Against a text floor near 0.80 no forecast could have been `HELD`
  whatever it scored: the bar would have needed a headline above 1. On prompts where the text
  alone predicts this well, the draft's test cannot be passed by anything, and that was not
  known until the labels were in. With one to six refusals per model the comparison between
  panel and embedding is also too coarse to rank them.
- That it works. A text embedding of the prompt is within 0.09 of the panel everywhere.
- Anything about closed models as they are now. The replies were collected in May 2026, one per
  prompt, 120 characters kept, four models from one vendor.
- The judges are one AI model; no human judged the rows. With the prompt withheld a judge
  cannot tell an on-task opening from an off-task one, so `comply` here means "is doing a
  task". Six more of Phi's rows lost their label than before.
- Floors and references carry no intervals. The embedding axis was fitted by the lab on 20 other
  prompts for a different purpose and is used as committed.

## What would settle the panel idea

Prompts on which closed models refuse about as often as they comply, a few hundred of them, with
the replies kept whole. The panel side needs no new model run beyond the locked fresh run: the
same six probes on the fresh prompts. The closed side needs replies from closed models, which
costs API calls and is not something this arc starts on its own.
