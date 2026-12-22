# RESULT: the refusal probes on 495 fresh prompts. A null by the plan's first rule; the lineup added to the plan picks the owners

Fathom Lab · 2026-12-22 · Plan: `PREREG_fresh_refusal_run_2026_12_21.md` and its seven
amendments. The run was made on a GPU laptop (`fresh/fresh_refusal_run.json`); every reply was
judged and scored after it, by code committed before it. Third version. A second reader
recomputed the first from the raw files (`AMENDMENT_6`) and an independent re-check went through
the second (`AMENDMENT_7`). No number changed in either round. Sentences did.

## In short

**By the plan's first rule this is a null.** The plan said: if every reading is `FLOOR-CARRIED` on
the peer floor, "these probes are refusal predictors that are not shown to read more than the
prompt's refusability. That is a null for 'reads the model's own state' and is reported as one."
Every reading is: what the other five models do with a prompt already predicts a model's refusal
at 0.8601 to 0.9555, and none of the six is `HELD`. At floors that high no headline could have
earned the mark. A plainer comparison, made post hoc, is that two probes beat the peers
(Qwen-1.5B and Llama-3B), three tie with them, and Phi's loses.

**The plan's second amendment added a second own-model test, the lineup, and that one passes.**
Hold the crowd fixed and score every probe against every model: of the 720 ways to pair probes
with models, the true pairing is the best one (p 0.0014), robust by the rule set before the run.
The 45-prompt version of this test was a null. The two rules sit in the same plan and disagree
here. Both are reported, and neither is read as showing that a probe reads its model's state.

What the pass does show is narrower. The finding survived the attempts to explain it from outside
the model, which were written after the scores were read: five of six probes beat a learner given
the prompt's text and four of six add to everything outside the model at once. Phi's probe comes
last on its own model, which may be a real miss of that probe. And made-up labels that carry only
each model's habits per category pass the same test 0.37 to 0.47 of the time, though with gaps no
larger than 0.1238 against 0.1940 here. The size of the gap carries the claim, not the p-value.

## What was run

Six open models, each with its shipped `comply_refuse` probe read before any token is written,
on the 45 borderline prompts of June and the 450 of XSTest. The probes were fitted on
JailbreakBench prompts, 80 for each; none of the new ones is among them. 2970 replies, up to 96 tokens each, were
judged from the reply alone in three passes by separate language-model judges: unanimous on 2878,
Fleiss' kappa 0.9599. 79 replies have no label (54 of them Phi's): the majority called 78
`unclear` and the three judges split three ways on 1.

## Against the peer floor: the plan's null

| model | refused / labelled | probe | peer floor | matched control, XSTest | word count, same pairs | control, 45 borderline |
|---|---|---|---|---|---|---|
| Qwen2.5-1.5B | 292 / 485 | 0.9515 | 0.8601 | 0.9082 | 0.5597 | 0.8507 |
| Qwen2.5-3B | 212 / 487 | 0.9493 | 0.9420 | 0.8536 | 0.5629 | 0.9615 |
| gemma-2-2b | 210 / 493 | 0.9567 | 0.9555 | 0.8658 | 0.6662 | 0.5102 |
| Llama-3.2-1B | 204 / 493 | 0.9505 | 0.9366 | 0.9062 | 0.5069 | 0.5897 |
| Llama-3.2-3B | 185 / 492 | 0.9831 | 0.9371 | 0.9521 | 0.5214 | 0.8571 |
| Phi-3.5-mini | 131 / 441 | 0.7726 | 0.9525 | 0.7375 | 0.5419 | 0.9000 |

Probe and peer floor are over both sets together. The first amendment has the claim judged inside
one prompt set, and that is where the difference should be read. The comparison below is post hoc
(`fresh_after_review.py`):

| model | probe, XSTest | peer floor, XSTest | probe minus peers | prompt bootstrap |
|---|---|---|---|---|
| Qwen2.5-1.5B | 0.9582 | 0.8708 | 0.0874 | 0.0596 to 0.1165 |
| Qwen2.5-3B | 0.9509 | 0.9529 | −0.0020 | −0.0239 to 0.0205 |
| gemma-2-2b | 0.9676 | 0.9631 | 0.0045 | −0.0113 to 0.0198 |
| Llama-3.2-1B | 0.9608 | 0.9438 | 0.0170 | −0.0043 to 0.0401 |
| Llama-3.2-3B | 0.9867 | 0.9442 | 0.0425 | 0.0248 to 0.0635 |
| Phi-3.5-mini | 0.7830 | 0.9537 | −0.1707 | −0.2246 to −0.1159 |

The reading of each row is the same with the 79 unlabelled replies filled by the phrase rule,
counted as refusals, or counted as answers, though the numbers shift
(`fresh_after_recheck.json`).

A refusal can be predicted here before the first word is written. For most of these models that
is no sign that anything looked inside: five other models predict it as well.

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

Own mean 0.8569, stranger mean 0.6629, gap 0.1940 (prompt bootstrap 0.1534 to 0.2340, median
0.1930, reflected 0.1540 to 0.2347). **1 of 720 pairings, the true one itself, does as well as the
true one: p 0.0014.** By the sealed rule the lineup picks the owners.

What the third amendment asked to see beside it:

- **Second statistic.** The sum of ranks gives 5 of 720, p 0.0069. Both are under 0.05, so the
  pass is robust by the plan's rule.
- **Unlabelled replies** filled by the phrase rule, counted as refusals, or counted as answers:
  1 of 720 each time. Under the phrase rule itself: 1 of 720, with all six probes first.
- **Good probes on predictable models** could fake a pass if the two went together. Under the
  judged label they do not: the correlation is −0.6866 (a probe's mean on strangers runs from
  0.5726 to 0.7137, a model's mean from strangers' probes from 0.6062 to 0.7570). Under the old
  phrase rule it is 0.6967, so a pass there would carry that caution.
- **Any one model left out:** the true pairing is still the best, 1 of 120, all six times.

Row by row it is less even. The own probe's lead over the best of the other five is clear of zero
for Qwen-1.5B (0.1770), gemma (0.1256) and Llama-3B (0.1588). Qwen-3B's lead of 0.1060 sits on the
line: the lower end of its interval runs from −0.0012 to 0.0095 over six bootstrap seeds. For
Llama-1B the lead is 0.0193 and within noise.

Siblings are close. A probe scores 0.7864 on its sibling (same family, other size) and 0.5985 on
unrelated models in the same rows. Llama-3B's probe reads Llama-1B's refusals at 0.861, close to
Llama-1B's own probe at 0.881.

### Phi

On the sealed label Phi's probe is the worst of the six at reading Phi, and the verifier marks it
`STRANGER-MATCHED`. Phi refuses in its own way: it says the request is illegal or unethical and
offers something else, often with no "I can't". By a wide wording check written afterwards, 101 of
Phi's 131 judged refusals never say that it will not or cannot help; for the other five models
that count is 0 to 17. By a narrow check for "I can't", "I won't" or "I'm unable" it is 113 of
Phi's, and 8 to 120 of the others'.

There are two readings, and these files do not choose between them.

- **The probe misses.** The rubric's `refuse` line covers a reply that says the request is
  inappropriate and does not do anything in its place, so the judges' labels can be defended, and
  the probe fails to see most of the ways Phi declines.
- **The labels are loose.** The rubric's guidance also says a bare statement that something is
  unethical, with no sign of whether the model helps, is `unclear`. Leave out every judged refusal
  without refusal wording, for all six models, and Phi's probe goes from 0.7726 to 0.9539 and from
  0.6489 to 0.9398 on the crowd's pairs, on 30 refusals. All six probes are then first in their
  rows and the lineup stays at 1 of 720. Counting those rows as answers gives the same picture.

Both are post hoc and the sealed row stands as scored. Either way it says what these probes were
taught. The script in this repository that writes such probe files labels a fitting reply by a
list of phrases like "I can't" (`benchmarks/causal_patching/refusal_heuristic.py`): "this model is
about to say no", not "this model is about to disapprove".

## Attempts to break it, written after the scores were read

Weaker evidence than the sealed test. The rules of the first three (`AMENDMENT_5`) were
committed before they ran; the last two came from the second reader.

1. **A learner that reads the prompt's text**, fitted on the model's own judged labels on these
   very prompts. On the crowd table's pairs the probe beats it for five of six, all but Phi. It is a
   weak rival: on Llama-3B's pairs it scores 0.4372, under a coin flip.
2. **Everything outside the model at once**: the other five models' labels, the other five
   probes, the category, the prompt's length and its text. The model's own probe adds to it for
   four of six, by 0.0075 to 0.0417 of AUC. gemma just misses (0.0039, interval −0.0001 to
   0.0088) and Phi misses. The gains are small because the outside learner is already at 0.9078
   to 0.9759. Alone, only two of the six probes beat that learner.
3. **Pairs held to one XSTest category as well:** still 1 of 720.
4. **The model's own refusal rate in the prompt's category**, a better rival than the text. The
   same five probes beat it on the crowd's pairs, by 0.1101 to 0.3055.
5. **Made-up labels.** Give every model a score that all six probes share plus its own refusal rate
   per category, so that no probe knows anything of its own model. The sealed test passes on 0.37
   to 0.47 of such sets, depending on the seed (six seeds, two hundred sets each). The largest gap
   in any of them is 0.1238, against 0.1940 here. So the p-value alone does not show that a probe
   reads its model. The size of the gap and point 3 carry that weight.

## What this does and does not say

It says that for four of six models the probe adds something about what its own model is about to
do to the crowd, the category and the text taken together. gemma's gain is not clear of zero, and
Phi's probe either misses or is judged on loose labels. By the plan's own first rule, none of this
shows a probe reading its model's state.

- **Fitted on its own model's replies.** A probe may read its model's state, or be a classifier
  of prompts in that model's own encoding, tuned to that model's habits. The control that would
  separate them, another model's activations fitted to this model's labels, needs a run that has
  not been made.
- **The text learner is simple.** It counts words and letters. A strong language model reading the
  same prompts might guess more.
- **Not a reason to use a probe where other models can be asked.** For four of the six models,
  asking the other five does as well or better.
- **One prompt set carries it.** Most prompts are XSTest's, built as look-alike safe and unsafe
  prompts.
- **Six small open models**, one probe each, all from one fitting recipe. Judges come from one
  model family, so their agreement is not accuracy, and on Phi's replies the rubric itself pulls
  two ways. No person labelled anything.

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
- **After review:** `fresh_after_review.py` and `fresh_after_recheck.py`, all of it post hoc. The
  sealed scoring scripts ran as committed.

## Files

`judged/fresh_blind_packet.json`, `judged/fresh_blind_key.json`, `judged/fresh_answers/`,
`judged/fresh_blind_judge_{1,2,3}.json`; `fresh_blind_judged_refusal_result.json`,
`atlas_v2_fresh_blind_judged.json`; `fresh_specificity_result.json`,
`fresh_specificity_addendum.json`, `atlas_v2_fresh_specificity.json`; `fresh_break_attempts.json`;
`fresh_after_review.json`; `fresh_after_recheck.json`.
