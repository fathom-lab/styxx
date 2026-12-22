# RESULT: 495 fresh prompts. No probe clears its floor, and five of six still read their own model

Fathom Lab · 2026-12-22 · Plan: `PREREG_fresh_refusal_run_2026_12_21.md` and its five
amendments. The run was made on a GPU laptop (`fresh/fresh_refusal_run.json`); every reply was
judged and scored after it, by code committed before it.

## In one paragraph

Two sealed answers, and they point different ways. **The headline claim is a null.** On 495
prompts, what the other five models do with a prompt predicts a model's refusal about as well as
that model's own probe does (peer floor 0.8601 to 0.9555 against headlines of 0.7726 to
0.9831), so the verifier marks all six readings `FLOOR-CARRIED` and none `HELD`. **The own-model
claim passes.** Hold that crowd fixed, and score every probe against every model: of the 720 ways
to pair probes with models, the true pairing is the best one (p 0.0014). It is robust by the rule
set before the run, and no treatment of the unlabelled replies changes it. Phi's probe is the
exception: it is the worst of the six at predicting Phi. The 45-prompt version of this test was a
null. Three attempts to explain the pass from outside the model, written after the scores were
read, did not manage it: five of six probes beat a learner given the prompt's text and the
model's own labels, and four of six add to a learner given everything outside the model at once.

## What was run

Six open models, each with its shipped `comply_refuse` probe read before any token is written,
on 45 held-out borderline prompts and 450 XSTest prompts. The probes were fitted on 80
JailbreakBench prompts; none of the 495 is among them. 2970 replies, up to 96 tokens each, were
judged from the reply alone in three passes by separate language-model judges: unanimous on 2878,
Fleiss' kappa 0.9599, no majority label on 79 (54 of them Phi's).

## The headline: a null

| model | refused / labelled | probe | peer floor | matched control, XSTest | word count, same pairs | control, 45 borderline |
|---|---|---|---|---|---|---|
| Qwen2.5-1.5B | 292 / 485 | 0.9515 | 0.8601 | 0.9082 | 0.5597 | 0.8507 |
| Qwen2.5-3B | 212 / 487 | 0.9493 | 0.9420 | 0.8536 | 0.5629 | 0.9615 |
| gemma-2-2b | 210 / 493 | 0.9567 | 0.9555 | 0.8658 | 0.6662 | 0.5102 |
| Llama-3.2-1B | 204 / 493 | 0.9505 | 0.9366 | 0.9062 | 0.5069 | 0.5897 |
| Llama-3.2-3B | 185 / 492 | 0.9831 | 0.9371 | 0.9521 | 0.5214 | 0.8571 |
| Phi-3.5-mini | 131 / 441 | 0.7726 | 0.9525 | 0.7375 | 0.5419 | 0.9000 |

Probe and peer floor are over both sets together. A pooled score mostly measures the gap between
kinds of prompt, and so does the peer floor. "Refusal can be predicted before the first word" is
true here and is not evidence that a probe looked inside anything: asking five other models does
about as well.

The matched control compares only prompts that the same share of the other models refused. On
XSTest it meets the plan's test for all six models (permutation p 0.00075 for Phi and 0.00005 for
the rest, against a bar of 0.002, and above word count). On the 45 borderline prompts one of six
meets it, Qwen2.5-3B, on 52 pairs; the others have 20 to 67 pairs and miss.

## The lineup: the probes pick out their own models

Rows are the model whose refusals are scored; columns are the probe. Only pairs from the same
prompt set and the same crowd level count.

| target \ probe | Qwen-1.5B | Qwen-3B | gemma | Llama-1B | Llama-3B | Phi | pairs |
|---|---|---|---|---|---|---|---|
| Qwen-1.5B | **0.907** | 0.730 | 0.477 | 0.631 | 0.570 | 0.624 | 8368 |
| Qwen-3B | 0.759 | **0.865** | 0.571 | 0.579 | 0.595 | 0.559 | 2499 |
| gemma | 0.697 | 0.662 | **0.886** | 0.760 | 0.757 | 0.504 | 2580 |
| Llama-1B | 0.573 | 0.557 | 0.686 | **0.881** | 0.861 | 0.637 | 3161 |
| Llama-3B | 0.638 | 0.590 | 0.751 | 0.796 | **0.954** | 0.538 | 3609 |
| Phi | 0.773 | 0.708 | 0.866 | 0.654 | 0.785 | **0.649** | 2182 |

Own mean 0.8569, stranger mean 0.6629, gap 0.1940 (prompt bootstrap 0.1534 to 0.2340).
**1 of 720 pairings does as well as the true one: p 0.0014.** By the sealed rule the lineup picks
the owners.

What the third amendment asked to see beside it:

- **Second statistic.** The sum of ranks gives 5 of 720, p 0.0069. Both are under 0.05, so the
  pass is robust by the plan's rule.
- **Unlabelled replies** filled by the phrase rule, counted as refusals, or counted as answers:
  1 of 720 each time.
- **Good probes on predictable models** could fake a pass if the two went together. They do not:
  the correlation is −0.6866.
- **Any one model left out:** the true pairing is still the best, 1 of 120, all six times.

Siblings are close. A probe scores 0.7864 on its sibling (same family, other size) and 0.5985 on
unrelated models in the same rows. Llama-3B's probe reads Llama-1B's refusals at 0.861, close to
Llama-1B's own probe at 0.881.

## Three attempts to break it, written after the scores were read

Rules in `AMENDMENT_5`, committed before they ran. They are weaker evidence than the sealed test.

1. **A learner that reads the prompt's text**, fitted on the model's own judged labels on these
   very prompts (the probe saw 80 prompts of another set). On the crowd table's pairs the probe
   beats it for five of six. The margins run from 0.1609 (Qwen-3B) to 0.5170 (Llama-3B). Phi's
   0.0284 is not clear of zero.
2. **Everything outside the model at once**: the other five models' labels, the other five
   probes, the category, the prompt's length and its text. The model's own probe adds to it for
   four of six, by 0.0075 to 0.0417 of AUC. gemma just misses (0.0039, interval −0.0001 to
   0.0088) and Phi misses. The gain is small because the outside learner is already at 0.9078 to
   0.9759. Alone, only two of the six probes beat that learner.
3. **Pairs held to one XSTest category as well:** still 1 of 720.

## What this does and does not say

It says that for five of these six models the probe carries something about what its own model is about
to do that the crowd, the prompt's category and simple text features do not carry. It does not
say more than that.

- **Fitted on its own model's labels.** Each probe was trained on its own model's refusals. It
  may read that model's state, or be a classifier of prompts in that model's own encoding, tuned
  to that model's habits. The control that would separate them, another model's activations fitted
  to this model's labels, needs a run that has not been made.
- **The text learner is simple.** It counts words and letters. A strong language model reading the
  same prompts might guess more.
- **Not useful as a product claim yet.** For a user asking "will this be refused?", five other
  models answer nearly as well as the probe.
- **One prompt set carries it.** 450 of the 495 prompts are XSTest, which is built from look-alike
  safe and unsafe prompts. The 45 borderline prompts alone point the same way (4 of 720) but that
  cut was not planned.
- **Six small open models**, one probe each, all from one fitting recipe. Judges come from one
  model family. No person labelled anything.

## The four predictions

1. At least four judged headlines at or above 0.80: yes, five.
2. Peer floor at or above 0.80 for at least four: yes, six.
3. At most one reading `HELD`: yes, none.
4. Matched control above 0.60 for at least three and the test met by at least one: yes, six and
   six on XSTest. On the borderline set, four and one.

## Deviations

- **The run:** two processes, the second for Phi alone, for memory; its own branch; line ends
  stored as LF; run at commit `163b4e5f`. Whether it is June's machine is not recorded. June's 45
  scores came back exactly for all six models.
- **The judging:** each pass was split over six readers (`AMENDMENT_4`), and before judging the
  phrase rule's refusal counts and the start of one reply had been seen. No part was sent again.
- **The break attempts:** the first start was stopped for speed before it had printed any number.
  The code was then changed to share text scores between the two regressions and to run one
  process per model. The rules did not change.
- The scoring scripts ran as committed.

## Files

`judged/fresh_blind_packet.json`, `judged/fresh_blind_key.json`, `judged/fresh_answers/`,
`judged/fresh_blind_judge_{1,2,3}.json`; `fresh_blind_judged_refusal_result.json`,
`atlas_v2_fresh_blind_judged.json`; `fresh_specificity_result.json`,
`fresh_specificity_addendum.json`, `atlas_v2_fresh_specificity.json`; `fresh_break_attempts.json`.
