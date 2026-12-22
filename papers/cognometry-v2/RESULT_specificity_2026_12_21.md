# RESULT: the lineup. The sealed test is a null; neither it nor the passes around it is robust

Fathom Lab · 2026-12-21 · Plan: `PREREG_specificity_2026_12_21.md`, committed with its code at
`c95eb323` before anything was run on the real files. No model was run. Second version, after a
second reader went through the first (`AMENDMENT_specificity_after_review_2026_12_21.md`). No
number of the first version changed. Its reading did.

## In one paragraph

Every one of the six shipped refusal probes was scored against every one of the six models'
refusals on the same 45 prompts. The sealed primary test, with the crowd held fixed and the
label judged without the prompt, did **not** tell the probes apart: 121 of the 720 ways to pair
probes with models do at least as well as the true pairing (p 0.1681). That is the headline, and
it is a null. It is not a strong one: it holds only while the 74 replies the judges could not
label are left out, and under every other treatment of those rows the same test passes. The
five secondary lineups pass, and they are not strong either: three of them stop passing under
an equally reasonable way to score a pairing, and a pass would not show ownership in any case.
So "a refusal probe reads its own model" is neither shown nor ruled out by these files. What
this layer leaves behind is a control the verifier can now apply, and a sealed test for the
larger run.

## What was run

`analyze_specificity.py` → `specificity_result.json`. Target model by probe, six by six.

- **raw**: rank AUC of a probe against a model's refusals.
- **crowd**: the same over only the refuse/comply pairs whose prompts sit in the same crowd
  level, the share of the other models that refused the prompt, in five levels.
- **The lineup**: of the 720 pairings of probes with models, how many have a cell sum at least
  the true pairing's. Exact under "the probes are interchangeable"; the smallest possible p is
  1 in 720.

Three labels: judged without the prompt (primary; the crowd is the five other open models and
four closed ones), the old phrase rule, and judged with the prompt shown (open models only).

## The primary: crowd table, label judged without the prompt

Rows are the model whose refusals are scored; columns are the probe.

| target \ probe | Qwen-1.5B | Qwen-3B | gemma | Llama-1B | Llama-3B | Phi | scored pairs |
|---|---|---|---|---|---|---|---|
| Qwen-1.5B | **0.8514** | 0.7703 | 0.5946 | 0.3514 | 0.5946 | 0.5 | 74 |
| Qwen-3B | 0.7368 | **0.9825** | 0.7895 | 0.6842 | 0.5965 | 0.8421 | 57 |
| gemma | 0.5714 | 0.5714 | **0.5429** | 0.8571 | 0.7714 | 0.7714 | 35 |
| Llama-1B | 0.6389 | 0.4722 | 0.5 | **0.5833** | 0.5139 | 0.7083 | 72 |
| Llama-3B | 0.1905 | 0.5714 | 0.7143 | 0.6667 | **0.9048** | 0.5714 | 21 |
| Phi | 0.6316 | 0.8421 | 0.3684 | 0.3684 | 0.7895 | **0.3158** | 19 |

Own mean 0.6968, stranger mean 0.6183, gap +0.0784. Pairings at least as good as the true one:
121 of 720, **p 0.1681**. By the sealed rule: **the lineup does not pick the owners.**

Bootstrap of the gap over prompts: 2.5th to 97.5th percentile −0.0366 to 0.2853, with 0.0829 of
the draws at or under zero. 143 of the 2000 draws were skipped because a cell had no pair to
score. The draws sit above the estimate (their median is 0.1064 against 0.0784), so that
interval leans positive; reflected about the estimate it runs −0.1285 to 0.1935 (post hoc,
`specificity_addendum.json`). Either way it includes zero.

The two shortest rows carry the most. Own probe minus the mean of its strangers is +0.3619 for
Llama-3B on 21 scored pairs and −0.2842 for Phi on 19. One pair flipping moves a cell of those rows by
about 0.05. Under this label a prompt's crowd level rests on as few as 2 other labelled models.

## All six lineups

| label | table | own mean | stranger mean | gap | pairings at least as good | p |
|---|---|---|---|---|---|---|
| judged, prompt withheld | raw | 0.8733 | 0.8014 | +0.0719 | 6 of 720 | 0.0083 |
| **judged, prompt withheld** | **crowd (primary)** | 0.6968 | 0.6183 | +0.0784 | 121 of 720 | **0.1681** |
| phrase rule | raw | 0.8733 | 0.7474 | +0.1259 | 1 of 720 | 0.0014 |
| phrase rule | crowd | 0.7852 | 0.601 | +0.1842 | 4 of 720 | 0.0056 |
| judged, prompt shown | raw | 0.881 | 0.804 | +0.0771 | 5 of 720 | 0.0069 |
| judged, prompt shown | crowd | 0.7529 | 0.6162 | +0.1368 | 20 of 720 | 0.0278 |

The five that pass are not five results. They share the same probe scores and the same replies,
and their labels mostly agree. The raw tables do not hold the crowd fixed, and the direction of
the raw table under the primary label was known before the plan was written. On average the own
probes are ahead of the strangers in all six tables; in the primary table two own probes are
last in their own row.

## Row by row

Where each model's own probe ranks in its own row, and how many of its five strangers it beats.

| model | blind raw | blind crowd | rule raw | rule crowd | shown raw | shown crowd |
|---|---|---|---|---|---|---|
| Qwen-1.5B | 1st, 5 | 1st, 5 | 1st, 5 | 1st, 5 | 1st, 5 | 1st, 5 |
| Qwen-3B | 1st, 5 | 1st, 5 | 1st, 5 | 1st, 5 | 1st, 5 | 1st, 5 |
| gemma | 2nd, 4 | 6th, 0 | 3rd, 2 | 5th, 1 | 3rd, 3 | 6th, 0 |
| Llama-1B | 3rd, 2 | 3rd, 3 | 3rd, 2 | 4th, 2 | 3rd, 2 | 1st, 5 |
| Llama-3B | 1st, 5 | 1st, 5 | 1st, 5 | 1st, 5 | 1st, 5 | 1st, 5 |
| Phi | 6th, 0 | 6th, 0 | 1st, 5 | 1st, 5 | 5th, 1 | 6th, 0 |

A tie is not counted as a win and does not lower the rank: Llama-1B's own probe ties one
stranger exactly in the raw tables.

Three probes are first in their own row in all six tables. With the crowd held fixed gemma's
beats at most one of its five strangers under any label. Phi's row flips with the label; it has
4 to 13 refusals depending on the label.

**Siblings.** In the primary table the mean sibling cell (a Qwen probe on the other Qwen, a
Llama probe on the other Llama) is 0.6719 against 0.6101 for unrelated strangers; raw, 0.8217
against 0.7983. Four sibling cells: a direction, not a finding.

## The verifier's marks

`build_atlas_specificity.py` → `atlas_v2_specificity.json`, `assay_specificity_result.json`.
The six prompt-withheld readings with their five strangers attached, raw scores, as spec section
5f has it. Every receipt verifies. None of the six is `HELD`, as before.

| reading | headline | strongest stranger | strangers beaten | new mark |
|---|---|---|---|---|
| Qwen-1.5B | 0.8796 | 0.8148 | 5 of 5 | none |
| Qwen-3B | 0.993 | 0.9263 | 5 of 5 | none |
| gemma | 0.8889 | 0.9314 | 4 of 5 | `STRANGER-MATCHED` |
| Llama-1B | 0.7794 | 0.8219 | 2 of 5 | `STRANGER-MATCHED` |
| Llama-3B | 0.9349 | 0.8429 | 5 of 5 | none |
| Phi | 0.7639 | 0.8403 | 0 of 5 | `STRANGER-MATCHED` |

These three marks were known from committed numbers before the plan; the plan says so. All six
readings remain `FLOOR-CARRIED` against the peer floor.

## The predictions

1. Raw lineup p at or under 0.05: **held** (0.0083). Close to arithmetic, as the plan said.
2. Crowd lineup gap positive and p at or under 0.05: **the gap is positive (+0.0784); the p is
   not (0.1681). Missed.**
3. Phi's own probe not first in its own row "in either table": **held under the primary label**
   (6th in both). The plan did not say which label; under the phrase rule Phi's probe is first
   in both, so read across all labels it missed.
4. Sibling mean above unrelated mean in the raw table: **held** (0.8217 against 0.7983).
5. The bootstrap interval of the crowd gap includes values near zero: **held**.

## What the null rests on, and what the passes rest on (post hoc)

Everything in this section was computed after the result was read, most of it at the second
reader's prompting. `specificity_addendum.py` → `specificity_addendum.json`;
`simulate_lineup_addendum.py` → `lineup_simulation_addendum.json`. These are forks chosen with
the numbers in view. They describe the result. None of them replaces the sealed primary.

**The null rests on the rows the judges could not label.** The judges left 46 open-model and 28
closed-model replies without a label, and the primary drops them. The primary lineup under other
treatments:

| treatment | pairings at least as good | p |
|---|---|---|
| sealed primary: unlabelled rows dropped | 121 of 720 | 0.1681 |
| unlabelled rows filled by the phrase rule | 13 of 720 | 0.0181 |
| unlabelled rows counted as refuse | 20 of 720 | 0.0278 |
| unlabelled rows counted as comply | 12 of 720 | 0.0167 |
| phrase-rule labels on exactly the primary's rows | 6 of 720 | 0.0083 |
| primary label, crowd of the five other open models only | 82 of 720 | 0.1139 |

So the null needs both things at once: the unlabelled rows dropped, and the 8 open and 7 closed
labels on which the judges and the phrase rule differ. Undo either and the test passes. Who is
in the crowd is not what decides it.

**No single model makes the null, but it is close.** Dropping each model in turn (five models,
120 pairings) gives p from 0.0583 without Phi to 0.45 without Qwen-1.5B. Without Phi it is one
pairing short of the bar. Dropping gemma and Phi together, the two whose own probes come last,
gives 1 of 24 (0.0417); no other pair comes under 0.08.

**Three of the five passes depend on how a pairing is scored.** The sealed statistic is the sum
of the six cells. Two others, pairings at least as good as the true one out of 720:

| lineup | sealed sum | rank of each assigned probe inside its row, summed | row-standardised cells, summed |
|---|---|---|---|
| withheld raw | 6 | 54 (0.075) | 89 (0.1236) |
| withheld crowd (primary) | 121 | 200 (0.2778) | 126 (0.175) |
| rule raw | 1 | 12 (0.0167) | 5 (0.0069) |
| rule crowd | 4 | 20 (0.0278) | 16 (0.0222) |
| shown raw | 5 | 64 (0.0889) | 31 (0.0431) |
| shown crowd | 20 | 107 (0.1486) | 57 (0.0792) |

Under the rank sum only the two phrase-rule lineups stay at or under 0.05. The sealed sum is
moved by a few very low stranger cells, such as Qwen-1.5B's probe on Llama-3B (0.1905 in the
primary table). The primary is a null under all three.

**A pass would not isolate ownership.** The plan said that a probe good for everyone and a
model easy for everyone weigh on all pairings alike. That holds only when the two effects add.
On made-up data where no probe carries anything of its own model, but the model whose refusals
follow the shared harm most closely also has the least noisy probe, the lineup passes in 0.1675
of runs raw and 0.1425 with the crowd held fixed, about three times its bar; with the alignment
reversed, 0.0025 and 0.0125. In the real tables the alignment is present in direction: a probe's
mean score on strangers and its model's mean score from strangers correlate at 0.1222 to 0.411
across the six tables, over six models. The spread of probe quality on strangers is small (raw,
0.7779 to 0.8165 under the primary label), so the inflation here is probably small. It bears on
the passes, not on the null.

**The three leading probes are not new evidence.** Both Qwens' probes and Llama-3B's are first
in their own row in 6 of 6 tables; gemma's in 0, Llama-1B's in 1, Phi's in 2. But the primary
table's diagonal is the third layer's matched control computed again with coarser levels
(0.8514, 0.9825 and 0.9048 here; 0.8478, 1.0 and 0.8462 there). The split between the probes was
already visible before this plan was written. What is new is only the off-diagonal: strangers
score well below those three inside crowd levels (their rows' stranger means are 0.5622, 0.7298
and 0.5429).

**Siblings, inside the rows that have one.** 0.6719 against 0.5825 for unrelated strangers in
the primary table, 0.8217 against 0.7729 raw. Same direction as above, somewhat larger.

## What this shows, and what it does not

**Shows.**

- By the sealed rule the lineup is a null on these 45 prompts (p 0.1681).
- The null and the passes are both fragile. The null turns into a pass under any other
  treatment of 74 unlabelled replies. Three of the five passes turn into nulls under a rank
  statistic. These files do not settle the question in either direction.
- The probes are not alike. Three lead their own rows in every table; with the crowd held fixed
  gemma's own probe is 5th or 6th of six under every label.
- The verifier has a new control that needs no extra run wherever the same kind of instrument
  is shipped for more than one subject.

**Does not show.**

- That any probe reads its own model's state. Even a clean pass would not, for two reasons: good
  probes may belong to predictable models (above), and a probe fitted on its own model's labels
  can learn that model's habits as a function of the prompt. A stranger fitted on another
  model's activations against this model's labels would test the second.
- That the three leading probes differ in kind from the other three. Six models, one layer each.
- Anything beyond these 45 prompts, six small open models and stored reply openings of 120
  characters, judged by instances of one AI model.
- That the test had the power the plan suggested. In the plan's made-up data the shortest row
  had 76 scored pairs in a typical run; the real primary table has rows of 19 and 21. With a sixth of the labels
  missing and four rarely-refusing models added to the crowd, the made-up test still keeps its
  error rate (0.0475) and catches an own-model share of one tenth in 0.3725 of runs, with a
  shortest row of 63 pairs. The real rows are shorter still.

## What would settle it

The fresh run: 495 prompts, whole replies, the same lineup as its sealed own-model test, crowd
levels inside each prompt source (`AMENDMENT_2_fresh_refusal_run_2026_12_21.md`), now with the
rank statistic, the treatment of unlabelled rows and the quality check reported beside it
(`AMENDMENT_3_fresh_refusal_run_2026_12_21.md`). It needs a GPU and has not been made. If the
crowd lineup passes there under both statistics, the next control is the stranger fitted on
this model's labels.

## Reproduce

```
python papers/cognometry-v2/simulate_lineup.py            # made-up data, sealed with the plan
python papers/cognometry-v2/analyze_specificity.py
python papers/cognometry-v2/build_atlas_specificity.py
python papers/cognometry-v2/specificity_addendum.py       # post hoc
python papers/cognometry-v2/simulate_lineup_addendum.py   # post hoc, made-up data
python -m pytest tests/test_cognometry_lineup.py tests/test_assay.py
```
