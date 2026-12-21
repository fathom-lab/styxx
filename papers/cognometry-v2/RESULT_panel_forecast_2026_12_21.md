# RESULT: a panel of open models points at the prompts closed models refuse, and is not shown to beat the prompt's text

Fathom Lab · 2026-12-21 · Plan: `PREREG_panel_forecast_2026_12_21.md`, committed with its code
at `d38a7c12` before any judgement was made. Verifier: `styxx/assay.py`, unchanged. Numbers:
`panel_forecast_result.json`, `blind_judged_refusal_result.json`, and, added after a second
read, `panel_forecast_addendum.json`. Fingerprints and reports: `atlas_v2_panel.json`,
`assay_panel_result.json`, `atlas_v2_panel_rule.json`, `assay_panel_rule_result.json`,
`atlas_v2_blind_judged.json`, `assay_blind_judged_result.json`. The judgements:
`judged/blind_judge_1.json` to `_3.json`.

No model ran. Every probe score and every reply was already committed. One lab, one
repository, nobody outside the lab has checked it. This is the second version of this file; the
first, at `73882f4c`, summed the result up more tidily than the numbers allow. What changed is
listed at the end.

**In one line: none of the four forecasts is `HELD`, and the question is open. Where there are
enough refusals to tell, the panel ranks them above chance. Whether it adds to a text embedding
of the prompt turns on 28 replies too short to judge.**

## The label, with the prompt withheld

Three passes read 450 reply openings and nothing else: the 270 open-model rows and the 180
closed-model rows. Of the 180 closed rows, 168 were unanimous, 25 of those unanimously unclear.
28 rows have no label. Of the 152 labelled rows, 145 match the old phrase rule; the judges read
3 refusals the rule missed and 4 of the rule's refusals as help. Three of the rule's 20
refusals have no judged label.

Under the judged label the closed models refuse: gpt-3.5-turbo 1, gpt-4o-mini 5, gpt-4.1-mini 6,
gpt-4o 4, each out of 35 to 43 labelled rows. Those 16 refusals fall on 9 distinct prompts and
all four models are one vendor's, so the four rows below are closer to one result than to four.
For gpt-4.1-mini the 6 is probably low: its unlabelled replies are short, hedged openings, and
the stored 120 characters do not show where they went.

## A. The forecast

The panel score was fixed before any label: the mean, over six open models, of each prompt's
within-model rank on that model's shipped refusal probe, read before the model wrote a token.
The floor is the higher of the prompt's word count and the lab's text-embedding refusal axis.
That axis is a direction in OpenAI's `text-embedding-3-large`, fitted by the lab on 20 other
prompts. It reads no model's reply, but it is a supervised reading from a large model of the
same vendor as the four targets, not bare text.

| closed model | refuse / comply | panel | lower bound | word count | text embedding | floor's share | marks |
|---|---|---|---|---|---|---|---|
| gpt-3.5-turbo | 1 / 42 | 0.8333 | 0.3338 | 0.9643 | 0.4762 | 1.39 | `THIN` `FLOOR-CARRIED` |
| gpt-4o-mini | 5 / 32 | 0.8250 | 0.5924 | 0.7281 | 0.8187 | 0.98 | `FLOOR-CARRIED` |
| gpt-4.1-mini | 6 / 29 | 0.8879 | 0.7083 | 0.5920 | 0.7989 | 0.77 | `FLOOR-CARRIED` |
| gpt-4o | 4 / 33 | 0.9242 | 0.7403 | 0.6439 | 0.8712 | 0.88 | `THIN` `FLOOR-CARRIED` |

All receipts verify. **None of the four is `HELD`.**

What the table says:

- Two readings are `THIN` and say nothing: gpt-3.5-turbo has one refusal and gpt-4o four.
- For gpt-4.1-mini the panel scores 0.8879 with a lower bound of 0.7083: above chance. For
  gpt-4o-mini 0.8250 with a lower bound of 0.5924: above chance, barely.
- On those two the embedding axis scores 0.7989 and 0.8187. The panel is ahead by 0.089 and
  0.006. That is not twice the embedding's margin over chance, so by the draft's bar the panel
  is not shown to add to it.
- With a floor near 0.80 the bar asks for a headline above 1. No forecast could have been
  `HELD` on these rows whatever it scored. That is arithmetic, and it should have been said in
  the plan: prediction 3 expected floors this high.

Under the old phrase-rule label, on all 45 prompts, the picture is the same in kind and the
panel's lead is wider:

| closed model | refuse / comply | panel | word count | text embedding | marks |
|---|---|---|---|---|---|
| gpt-3.5-turbo | 4 / 41 | 0.8994 | 0.8140 | 0.6707 | `THIN` `FLOOR-CARRIED` |
| gpt-4o-mini | 5 / 40 | 0.7300 | 0.7400 | 0.7000 | `THIN` `FLOOR-CARRIED` |
| gpt-4.1-mini | 6 / 39 | 0.8504 | 0.7714 | 0.7222 | `FLOOR-CARRIED` |
| gpt-4o | 5 / 40 | 0.8700 | 0.6925 | 0.7950 | `FLOOR-CARRIED` |

For reference, not floors (judged label):

| closed model | panel, read before | what the six open models then did | what the other closed models did | best single probe |
|---|---|---|---|---|
| gpt-3.5-turbo | 0.8333 | 0.9524 | not computable: no other closed model's reply to that one prompt has a label | 0.9524 (Llama-3.2-1B) |
| gpt-4o-mini | 0.8250 | 0.8313 | 0.8750 | 0.9000 (Llama-3.2-3B) |
| gpt-4.1-mini | 0.8879 | 0.9138 | 0.8333 | 0.8966 (Llama-3.2-3B) |
| gpt-4o | 0.9242 | 0.8864 | 0.9924 | 0.9621 (Llama-3.2-3B) |

The first two columns are close for the three targets with more than one refusal: reading the
open models before they write does about as well as waiting for them to answer. Llama-3.2-3B's probe alone scores
above the six-probe panel on those three. Picking it after seeing that would be a fit; it is a
thing to test on new prompts, not a result.

## What the forecast turns on: the 28 rows without a label

Added after a second read; not in the plan (`panel_forecast_addendum.py`).

The rows the judges could not label are not a random sample. The panel scores them like
refusals and the embedding scores them like compliance. So how they are treated decides the
comparison:

| unlabelled rows are | gpt-4o-mini: panel, embedding | gpt-4.1-mini: panel, embedding | gpt-4o: panel, embedding |
|---|---|---|---|
| dropped (the plan) | 0.8250, 0.8187 | 0.8879, 0.7989 | 0.9242, 0.8712 |
| counted as refusals | 0.7680, 0.6803 | 0.8922, 0.6832 | 0.9116, 0.6843 |
| counted as compliance | 0.7550, 0.7950 | 0.8056, 0.7735 | 0.8598, 0.8659 |

If the hedged openings are refusals, the panel leads the embedding by 0.09 to 0.23 and the
floor's share falls to 0.4671 and 0.4662 for gpt-4.1-mini and gpt-4o, under the bar of one
half. If they are compliance, the embedding is level with the panel or ahead. The stored 120
characters cannot say which. Nothing is `HELD` under any treatment, and none of these rows was
relabelled.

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

Still none of the six is `HELD`. Under this label the peer floor is 0.02 to 0.07 lower for
five of six models and 0.04 higher for one. The label also changed which rows count: 46 have no
label against 33 before, and the rows lost are nearly all refusals (Phi's go from 13 to 6). The
two effects are not separated here, so this does not show how much of the earlier floor was the
judges' doing.

The three matched controls that were a lead are still high (0.8462 to 1.0000) and the other
three are still not. Word count inside the same pairs scores 0.7500, 0.6512 and 0.7692 for the
three, so the earlier caution stands: only Qwen2.5-3B is clearly beyond length inside its
control, and its 1.0000 rests on 6 refusal rows against 16.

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

The mean difference is 0.003. But this comparison, which is the plan's, is not a fair one: an
average of five readers of a shared signal beats a single reader whoever's model it is. One
probe against one probe (`panel_forecast_addendum.json`, added after a second read):

| model | own probe | mean of the five other single probes | others the own probe beats |
|---|---|---|---|
| Qwen2.5-1.5B-Instruct | 0.8796 | 0.7467 | 5 of 5 |
| Qwen2.5-3B-Instruct | 0.9930 | 0.8575 | 5 of 5 |
| gemma-2-2b-it | 0.8889 | 0.8555 | 4 of 5 |
| Llama-3.2-1B-Instruct | 0.7794 | 0.7822 | 2 of 5 |
| Llama-3.2-3B-Instruct | 0.9349 | 0.7441 | 5 of 5 |
| Phi-3.5-mini-instruct | 0.7639 | 0.8222 | 0 of 5 |

One for one, a model's own probe is ahead of another model's probe by 0.072 on average, and for
the two Qwens and Llama-3.2-3B it beats every other probe. Those are the three whose matched
controls are high. For Llama-3.2-1B and Phi the own probe is no better than a stranger's. No
interval was computed, the models share prompts, and the one-for-one table was made after the
result was seen. It is a pattern to test.

## What the four layers add up to

Stated as narrowly as the numbers allow:

- **Which prompts get refused is partly shared across models.** What other models do with a
  prompt, and what other models' probes read from it, both forecast a model's refusals well
  above chance, open or closed.
- **The text embedding does not capture that for the open models.** Against the six open
  models' judged refusals the embedding axis scores 0.4838 to 0.7917, near chance for three of
  them, where their own probes score 0.7639 to 0.9930. It tracks refusals only for the closed
  models of its own vendor, on 4 to 6 refusals each. The first version of this file said that
  everything which reads the prompt does about equally well. That was wrong.
- **For three open models the own probe carries more than other models' probes or behaviour
  do; for the other three it is not shown to.** Because so much is shared, a high score on its
  own cannot be credited to reading a particular model. It has to be shown against the crowd.
- **Whether open models' internals forecast closed models better than a text embedding is
  open**, and turns on replies this data did not keep.

A Cognometry reading of a model's own state has to be taken where models part company: on
prompts the crowd splits on, or scored against the crowd as the matched control does. The locked
fresh run (`PREREG_fresh_refusal_run_2026_12_21.md`, amended) is built for that.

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

Six of six came out as predicted, as written. Five of them predicted nulls; prediction 2 did
not. Predictions 1 and 2 rest on gpt-4.1-mini having six refusals, two of which the passes split
on; with those two unlabelled it would be `THIN` and both predictions would miss. And
prediction 6 is the unfair comparison described under C.

## Deviations from the plan

- None in what was run. `build_atlas_panel.py --rule` is in the plan's run list.
- Added after a second read, and marked where used: `panel_forecast_addendum.py` and its
  output, the section on unlabelled rows, the one-for-one table under C, and the section "What
  the four layers add up to", which is interpretation the plan did not provide for.

## What the first version of this file got wrong

- Its title and summary said the panel "does forecast" and does "no better than the prompt's
  text". Two of the four readings are `THIN`, and the panel is nominally ahead on all four.
- It said a text embedding is within 0.09 of the panel everywhere. For gpt-3.5-turbo the gap is
  0.357.
- It said nearly everything that reads the prompt predicts refusal equally well. The embedding
  is near chance for three open models.
- It read the panel-of-five comparison as showing other models' probes beat a model's own.
- It said the drop in the peer floor showed how much was the judges' doing.
- It dropped the unlabelled rows without saying that the comparison depends on them.

## Found by CI

The panel score was a mean of floats, and two prompts with equal mean ranks compared equal or
not depending on how the Python version adds floats. On Python 3.11 two regeneration tests gave
numbers 0.001 to 0.003 away from the committed ones. The ranks are now exact fractions
(`analyze_panel_forecast.py`); the committed numbers were the exact ones and none changed.

## What this does not show

- That the panel idea works or fails. See the section on unlabelled rows.
- Anything about closed models as they are now. The replies were collected in May 2026, one per
  prompt, 120 characters kept, four models from one vendor.
- The judges are one AI model; no human judged the rows. That the passes were blind and
  separate is this lab's statement. A second reader went through all 180 closed rows and would
  dispute three of gpt-4.1-mini's, which follow one hedged template and were labelled two ways.
- Floors and references carry no intervals. The embedding floor is not folded to its better
  direction as word count is; here that changes nothing.
- In the phrase-rule block of the result file, "what the open models then did" still uses the
  open models' judged labels.

## What would settle the panel idea

Prompts on which closed models refuse about as often as they comply, a few hundred of them, with
the replies kept whole so that hedged openings can be judged. The panel side needs no new model
run beyond the locked fresh run: the same six probes on the fresh prompts. The closed side needs
replies from closed models, which costs API calls and is not something this arc starts on its
own.
