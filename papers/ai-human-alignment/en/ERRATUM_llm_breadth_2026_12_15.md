# ERRATUM: the 0.978 between DistilGPT-2 and GPT-2 measures mostly token count, not meaning

Fathom Lab, written 2026-12-15, published 2026-12-17. This corrects `RESULT_llm_breadth_2026_06_03.md` in this folder,
the line of `README.md` that repeated its headline, and the figure `../meaning_distillation.png`. The result file has
a certificate (`RESULT_llm_breadth_2026_06_03.certificate.json`), so it is left unedited. `README.md`, the README of
`ai-human-alignment` and `papers/INDEX.md` point here.

## what is withdrawn

The result gives DistilGPT-2 and GPT-2 a meaning agreement of 0.978 and calls this a real-world validation of checking
a distilled model. The score compares how far apart each model puts every pair of words: 1 means that both models
arrange the words in the same way, 0 that the two arrangements are unrelated. **The number and that validation are
withdrawn.** The number can be reproduced, but it shows mostly how many tokens (pieces of text) each word is split
into.

Whether the two models are close is a separate question. They may well be: with the first position left out, the pair
scores from 0.41 to 0.90, depending on how the words are given to the models and how the vectors are scaled.

## why

The study gives each model one bare word at a time and averages the last hidden layer over the word's tokens. GPT-2's
tokenizer adds no start token. So the vector of a one-token word is the state at position 0 alone, while a longer word
mixes that state with later ones. This sets the two kinds of words apart: in both models one direction, the first
principal component, holds most of the differences between the 434 word vectors (95% in GPT-2, 93% in DistilGPT-2),
and it alone sorts all of them correctly into one token or longer. With a start token in front it sorts 65% in GPT-2
and 70% in DistilGPT-2, where always guessing "longer" gives 64%. The cut is halfway between the averages of the two
groups.

The test: shuffle which GPT-2 vector belongs to which word, but only among words with the same number of tokens. That
breaks the link between a word and its vector and keeps the token count.

| DistilGPT-2 and GPT-2, 434 words | as published | start token in front | the same, standardized | "The word is" in front | the same, standardized |
|---|---|---|---|---|---|
| agreement | 0.978 | 0.511 | 0.840 | 0.410 | 0.902 |
| the same with the words shuffled, mean of 20 | 0.96 | 0.04 | 0.10 | 0.01 | 0.08 |
| highest pair from two different families | 0.37 | 0.29 | 0.52 | 0.64 | 0.71 |

The text in front is read by the model and left out of the average. "Standardized" means that every dimension is first
scaled to the same spread. That matters here. With a start token in front, five of the 768 dimensions hold 77% and 61%
of the variance in GPT-2 and DistilGPT-2, so the plain score mostly follows those five.

**With the words shuffled, the published method still reports 0.96.** In the four corrected columns the shuffled score
is 0.10 or less on average, so there the real pair shares something that depends on the words themselves. Word length
in letters explains little of it: shuffled among words of equal token count and equal letter count, the pair scores
0.15 or less on average. Spelling, shared word pieces and word frequency were not tested, so this is not proof of
shared meaning. How high the score is depends on the scaling, and this study does not settle which scaling is right.
Standardizing does not repair the published reading: 0.938 real, 0.875 shuffled.

## the claims of the result

Every number printed in the result was reproduced, to the decimals given there. This is how seven of its claims do in
the four corrected columns:

| claim | as published | start token | standardized | "The word is" | standardized | |
|---|---|---|---|---|---|---|
| GPT-2 and DistilGPT-2 are nearly identical | yes (0.98) | no (0.51) | no (0.84) | no (0.41) | yes (0.90) | holds in 1 of 4 |
| they are the pair that agrees most | yes (1st) | no (2nd) | yes (1st) | no (7th) | yes (1st) | holds in 2 of 4 |
| the two Pythia models agree moderately | yes (0.54) | yes (0.64) | yes (0.64) | no (0.78) | no (0.77) | holds in 2 of 4 |
| agreement across families is low | yes (up to 0.37) | yes (up to 0.29) | no (up to 0.52) | no (up to 0.64) | no (up to 0.71) | holds in 1 of 4 |
| BLOOM agrees least with the others | yes | yes | no (Qwen2.5-0.5B) | no (GPT-2) | no (Qwen2.5-0.5B) | holds in 1 of 4 |
| Pythia and Qwen are closest to the human ratings | yes | yes | no | yes | no | holds in 2 of 4 |
| Pythia-410m is closer to them than Pythia-160m | yes (by 0.055) | yes (by 0.054) | yes (by 0.105) | yes (by 0.005) | yes (by 0.047) | holds in 4 of 4 |

Only the last one holds everywhere, and in one column by too little to count on. The one "yes" among the corrected
columns of the first row is also a close call: 0.902 against a limit of 0.90. The result's summary, that "same-family
high, cross-family low, scale-within-family" is robust, is therefore not supported as a whole.

One more claim is not in the table, because it compares the columns. The result expected that reading the words in a
context would raise the alignment with the human ratings. That holds for all six models: their scores lie between 0.02
and 0.18 as published and between 0.15 and 0.38 with "The word is" in front. All six also rise when standardized.

"Nearly identical" was taken as 0.90 or more and the highest pair, "moderately" as within 0.15 of 0.541, and "low" as
no pair above 0.50. "Agrees least" means the lowest average agreement with the other five models, and "closest" means
that Pythia-160m, Pythia-410m and Qwen2.5-0.5B have the three highest scores against the human ratings. These limits
were written down before the rerun, for the two corrected columns that are not standardized. Standardizing raises the
scores of unrelated models too, so compare the pairs within one column, not across columns. The shuffle test was added
after the first results, and standardizing was added after an AI agent that the lab ran as a reviewer objected that
the first draft of this erratum was too hard on the pair. The check on reading the words in a context was added last,
with all scores known. The plan is not published, and this repository cannot show the order.

## for anyone who uses `meaning_agreement`

The function compares the vectors it is given. It cannot tell meaning from any other pattern that two models share.

- Put a start token or a short text in front of each word, and leave it out of the average.
- Shuffle the words among words of the same token count and score again. A plain shuffle of all words does not catch
  this fault: it gives 0.00 here, next to 0.978. If the two models split words differently, shuffle among words that
  have the same counts in both.
- Score an unrelated pair of models the same way, to see how high unrelated models score.
- Check whether a few dimensions hold most of the variance. If they do, report the standardized score too.

## what was known

`papers/mind-instrument/CENSUS_start_token_exposure_2026_11_10.md` listed `llm_breadth.py` (row 12) among the scripts
that can read position 0, and said that it did not test whether any result was wrong. The lab did not measure it until
now, and `README.md` kept the number for five more weeks. Row 11, `layer_meaning.py`, reads words the same way and has
not been rerun.

The result also had no data file. Its certificate says OATH-HELD and marks two numbers VERIFIED, both 0.03, matched to
a value from another study. It abstains on the 0.978 of line 33 and does not list the one in line 23.

## files

`llm_breadth_rerun.py` gives every measured number above, and `llm_breadth_rerun_result.json` holds them; the ranks,
gaps and averages follow from its values. Same six models, same 434 words, styxx 8.0.3. One machine, six small models,
one word list, English. Nobody outside the lab has repeated it.
