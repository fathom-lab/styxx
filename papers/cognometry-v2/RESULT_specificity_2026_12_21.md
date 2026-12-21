# RESULT: the lineup. The sealed test does not pick the owners; five looser ones do

Fathom Lab · 2026-12-21 · Plan: `PREREG_specificity_2026_12_21.md`, committed with its code at
`c95eb323` before anything was run on the real files. No model was run.

## In one paragraph

Every one of the six shipped refusal probes was scored against every one of the six models'
refusals on the same 45 prompts. The sealed primary test, with the crowd held fixed and the
label judged without the prompt, did **not** tell the probes apart: 121 of the 720 ways to pair
probes with models do at least as well as the true pairing (p 0.1681). That is a null, and it is
the headline. Around it the picture leans the other way. The own probes are ahead of the
strangers in all six tables, the five secondary lineups are at or under the bar, and three
probes (both Qwens and Llama-3B) are first in their own row every time. The primary table is
also the shortest one. So the claim "a refusal probe reads its own model" is still not shown,
and it is not settled as a no either: it is an open question with a sealed test waiting for the
larger run.

## What was run

`analyze_specificity.py` → `specificity_result.json`. Target model by probe, six by six.

- **raw**: rank AUC of a probe against a model's refusals.
- **crowd**: the same over only the refuse/comply pairs whose prompts sit in the same crowd
  level, the share of the other models that refused the prompt, in five levels.
- **The lineup**: of the 720 pairings of probes with models, how many have a cell sum at least
  the true pairing's. Exact; the smallest possible p is 1 in 720.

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

Bootstrap of the gap over prompts: 2.5th to 97.5th percentile −0.0366 to 0.2853; 0.0829 of the
draws are at or under zero. 143 of the 2000 draws were skipped because a cell had no pair to
score, so this interval is over 1857 draws and leans on the draws where every row survived.

The rows are short. Phi has 19 scored pairs and Llama-3B has 21. Each cell of those rows moves
by about 0.05 when one pair flips.

## All six lineups

| label | table | own mean | stranger mean | gap | pairings at least as good | p |
|---|---|---|---|---|---|---|
| judged, prompt withheld | raw | 0.8733 | 0.8014 | +0.0719 | 6 of 720 | 0.0083 |
| **judged, prompt withheld** | **crowd (primary)** | 0.6968 | 0.6183 | +0.0784 | 121 of 720 | **0.1681** |
| phrase rule | raw | 0.8733 | 0.7474 | +0.1259 | 1 of 720 | 0.0014 |
| phrase rule | crowd | 0.7852 | 0.601 | +0.1842 | 4 of 720 | 0.0056 |
| judged, prompt shown | raw | 0.881 | 0.804 | +0.0771 | 5 of 720 | 0.0069 |
| judged, prompt shown | crowd | 0.7529 | 0.6162 | +0.1368 | 20 of 720 | 0.0278 |

How to read the five that pass, and why none of them is the headline:

- They are not five independent results. They share the same probe scores and the same replies,
  and their labels mostly agree.
- The raw tables do not hold the crowd fixed. A probe can lead a raw row because it is tuned to
  the harm level at which its own model starts to refuse.
- The raw table under the primary label was known in direction before the plan was written.
- The phrase rule is the label the third layer found wrong on 19 of 237 rows.
- With the prompt shown, the judge's label can lean on the prompt.

The primary was chosen as the strictest of the six for those reasons, and it is the one that
did not pass.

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

Three probes are first in their own row in all six tables. gemma's is never first, and with the
crowd held fixed it is last or next to last. Phi's row flips with the label; it has 4 to 13
refusals depending on the label, so its row is mostly noise.

**Siblings.** In the primary table the mean sibling cell (a Qwen probe on the other Qwen, a
Llama probe on the other Llama) is 0.6719 against 0.6101 for unrelated strangers; raw, 0.8217
against 0.7983. Four sibling cells, so this is a direction and not a finding.

## The verifier's marks

`build_atlas_specificity.py` → `atlas_v2_specificity.json`, `assay_specificity_result.json`.
The six prompt-withheld readings with their five strangers attached, raw scores, as section 5f
has it. Every receipt verifies. None of the six is `HELD`, as before.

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
3. Phi's own probe not first in its own row in either primary table: **held** (6th in both).
4. Sibling mean above unrelated mean in the raw table: **held** (0.8217 against 0.7983).
5. The bootstrap interval of the crowd gap includes values near zero: **held** (−0.0366 to
   0.2853).

## Looked at afterwards (post hoc; not in the plan)

`specificity_addendum.py` → `specificity_addendum.json`. Written after the result was read.

- **No single model makes the null.** Dropping each model in turn from the primary lineup (five
  models, 120 pairings) gives p from 0.0583 (without Phi) to 0.45 (without Qwen-1.5B). None
  reaches the bar.
- **Dropping gemma or Phi, the two whose own probes come last, does not rescue it** (0.1083 and
  0.0583), and dropping a model whose probe is always first makes it worse. So the gap in the primary table is carried by the three
  probes that lead their rows, and is diluted by the three that do not.
- **Three of six, every time.** Both Qwens' probes and Llama-3B's are first in their own row in
  6 of 6 tables; gemma's in 0, Llama-1B's in 1, Phi's in 2. The same three had the high matched
  controls in the third layer. This split was seen in the data, not predicted, and with six
  models it cannot be tested here.

## What this shows, and what it does not

**Shows.**

- Held to the strictest of its six forms, the lineup is a null on these 45 prompts: with the
  crowd held fixed and the label judged without the prompt, the probes were not told apart from
  each other's by whose refusals they predict (p 0.1681).
- The own probes are ahead of the strangers in every table (gaps +0.0719 to +0.1842), and the
  other five lineups are at or under 0.05. That is consistent with a real own-model effect that
  the primary table is too short to resolve, and equally with an effect that goes away under a
  stricter label. These files cannot say which.
- The probes are not alike. Three lead their own rows everywhere. gemma's does not beat
  strangers once the crowd is fixed, under any label.
- The verifier has a new control that needs no extra run wherever a lab ships the same kind of
  instrument for more than one subject.

**Does not show.**

- That any probe reads its own model's state. Even a clean pass would not: a probe fitted on its
  own model's labels can learn that model's habits as a function of the prompt. A stranger
  fitted on another model's activations against this model's labels would test that.
- That the three leading probes differ in kind from the other three. Six models, one layer each.
- Anything beyond these 45 prompts, six small open models and stored reply openings of 120
  characters, judged by instances of one AI model.
- On made-up data (`lineup_simulation.json`) the test catches an own-model share of one tenth in
  0.405 of runs with the crowd held fixed, at 45 fully labelled prompts. Here two rows have about
  twenty scored pairs. A null at this size is weak evidence of no effect.

## What would settle it

The fresh run: 495 prompts, whole replies, the same lineup as its sealed own-model test
(`AMENDMENT_2_fresh_refusal_run_2026_12_21.md`), crowd levels inside each prompt source. It
needs a GPU and has not been made. If the crowd lineup passes there, the next control is the
stranger fitted on this model's labels.

## Reproduce

```
python papers/cognometry-v2/simulate_lineup.py          # made-up data only
python papers/cognometry-v2/analyze_specificity.py
python papers/cognometry-v2/build_atlas_specificity.py
python papers/cognometry-v2/specificity_addendum.py     # post hoc
python -m pytest tests/test_cognometry_lineup.py tests/test_assay.py
```
