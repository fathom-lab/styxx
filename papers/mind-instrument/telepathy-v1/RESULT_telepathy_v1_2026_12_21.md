# RESULT: telepathy v1. The word crosses, the dictionary's words matter, the wall is the search, and a network of ten does not help

Fathom Lab, 2026-12-21. Scored against `PREREG_telepathy_v1_2026_12_21.md`, sealed at commit `f2ebd8f4`
(seal line 5 of `prereg-ci.seals.jsonl`) and pushed before the run. Receipt: `receipt.json`. One run, 75
seconds, one CPU core, numpy only, from the committed June arrays (`../telepathy_reps.npz`). No model was
loaded and nothing was collected. One lab, one machine, written by an AI agent working for the lab.
Outside reruns: 0.

## verdict: `WORD_CROSSES__dictionary_carries_words__SEARCH_LIMITED__NETWORK_NO_GAIN`

Computed by `styxx.prereg_ci.rescore` from the sealed table, not chosen. Both controls held: all 90 rows of
June's receipt were re-derived exactly, and every model decoded and matched itself at 1.0.

Every number below is a mean over the 80 cross-family ordered pairs of the ten June models, 96 probe words
each, unless marked.

| question | reading | value | against |
|---|---|---|---|
| does the word cross, once its kind is given? | within-kind, v0's dictionary | **0.2686** | chance 0.0833; bar 0.1667; broken channel at most 0.0882 in 1000 draws |
| do the words in v0's dictionary matter? | top-1, v0's dictionary | **0.1441** | the same dictionary, words scrambled inside their categories: mean 0.0551, at most 0.0634 in 1000 draws |
| is the wall the search or the criterion? | pairs where the true dictionary outscores the found one | **80 of 80** | 72 or more reads as the search; 8 or fewer as the criterion |
| does a network of ten agree on a better dictionary? | top-1, consensus minus pairwise | **-0.0009** | 20 pairs better, 17 worse, 3 tied; sign test p = 0.74 |

## what each part says

**The word crosses.** Handed the 12 candidates of the right category, the receiver picks the sent word
0.2686 of the time, 3.2 times chance, through a dictionary found with no labels. 75 of the 80 pairs are
above the bar on their own; the lowest is 0.1354. June's 0.1441 was not only the channel telling a tool
from a drink. The same reading with the true dictionary is 0.8512.

**The words in the dictionary do the work.** v0's dictionary pairs 0.1662 of anchors with the right word
and 0.3826 with the right category. Scramble its words inside their categories and top-1 falls from 0.1441
to 0.0551, and the within-kind reading from 0.2686 to 0.1583. Which word v0 pairs with which, inside the
category, carries most of what crosses.

**The wall is the search, in every pair.** v0's own criterion is 0.9585 at the true dictionary and 0.6925
at the dictionary v0 found; the smallest gap in any pair is 0.19. The raw agreement of the two models'
distance matrices is 0.8907 at the truth and 0.1542 at the found dictionary. And v0's refinement, started
at the true dictionary, stays there in 80 of 80 pairs (reported, not gated). So on these arrays the truth is
a resting point of June's own procedure and scores far above anything that procedure reaches from its own
start. June's sentence, that the limit at this scale is the interpreter's algorithm, stands here, now with
a number: a search that reached that resting point would decode 0.8322 where v0 decodes 0.1441.

**A network of ten does not help.** Stacking the 90 pairwise dictionaries and letting the ten models agree
moved top-1 by -0.0009 and the dictionary's accuracy from 0.1662 to 0.1685. On made-up data the consensus
helped where pairs were half right and not where they were this poor; the real pairs are this poor. The
author's prior was no gain.

## reported, gating nothing

- **A dictionary that knew only kinds.** The true dictionary with its words scrambled inside categories
  decodes top-1 at 0.1591 (mean of 1000 scrambles) and within-kind at 0.2559. v0's label-free dictionary
  (0.1441 and 0.2686) performs about as a dictionary that knew every anchor's category and no word. It gets
  there another way: fewer categories right, and some words.
- **By probe category** (top-1, then within-kind): building 0.2167, 0.2979; sport 0.1979, 0.2292; tool
  0.1885, 0.3354; drink 0.1292, 0.3177; emotion 0.1240, 0.1698; kitchen 0.1031, 0.2958; plant 0.1010,
  0.2219; clothing 0.0927, 0.2812. Emotion words are the hardest to tell apart from one another: 0.1698
  within-kind, just above the bar that the mean had to clear.
- **By tokenizer class** (top-1; within-kind; top-1 with the true dictionary): both models put a start
  token before the text, 4 ordered pairs: 0.4531; 0.5625; 0.9818. One does, 42 pairs: 0.1439; 0.2696;
  0.8606. Neither does, 34 pairs: 0.1081; 0.2328; 0.7794. The four pairs the November erratum's artifact
  cannot touch are the strongest by a wide margin. They are also Llama-3.2 with gemma-2-2b and nothing
  else, gemma's start token is assumed and not checked, and four pairs decide nothing. It is a reason to
  run the sealed re-extraction, not a result.
- **Same-family pairs** (10 ordered pairs): top-1 0.4625, within-kind 0.5656, dictionary accuracy 0.3500.

## what this does not show

- **Anything about arrays without the bare-word template.** Every number here is read from the June
  arrays, which the lab's own census lists as exposed for 7 of the 10 models. Whether June's gate holds on
  clean arrays is the question of `PREREG_telepathy_v1_clean_reps_2026_12_21.md`, sealed in the same commit
  and not yet run: it needs the ten models.
- **That the truth is the criterion's best dictionary.** It outscores the found one in 80 of 80 pairs and
  is a resting point of the refinement. A wrong dictionary that scores higher still was not looked for.
- **That a better search is easy.** Two other finders lost to v0's on made-up data before the seal
  (`dropped_arms.py`), the best of 33 starts picked by the criterion did not help there, and June's matcher
  v1 lost on these arrays. What is new is the target: a search can now be judged without labels by how
  close its criterion comes to 0.94, the lowest value the truth takes in any pair, where the highest value
  any found dictionary takes is 0.79.
- **Sentences, people, or models outside these ten.** Probes are single words in 8 hand-made categories,
  both models are read through the same seven sentence frames, and one hand wrote the plan, the code and
  this file.
- **Independence of the 80 pairs.** They are ordered pairs among ten models. The null distributions
  re-draw the dictionary, not the models.

## what it changes in the June documents

Nothing is edited. `FINDING_telepathy_v0_2026_06_10.md` reads the same after this run, with two additions a
reader should carry: its 0.1441 is word-level content and not only category (this RESULT), and its arrays
are still the exposed ones (the census). `FINDING_gavagai_scale` and `FINDING_matcher_v1` name the finder as
the bottleneck; this run measures that claim for the first time on these arrays and it holds.

## re-running

```
python papers/mind-instrument/telepathy-v1/run.py --out /tmp/receipt_again.json
python -m pytest tests/test_telepathy_v1.py -q
```
