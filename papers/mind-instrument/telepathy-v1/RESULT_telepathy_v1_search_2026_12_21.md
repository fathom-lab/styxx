# RESULT: telepathy v1, the search. A label-free search finds 0.89 of the cross-family dictionary and the receiver picks the sent word 0.795 of the time

Fathom Lab, 2026-12-21. Scored against `PREREG_telepathy_v1_search_2026_12_21.md`, sealed at commit
`e4c064ff` (seal line 7 of `prereg-ci.seals.jsonl`) and pushed before the run. Receipt:
`receipt_search.json`. One run, 341 seconds on 4 CPU cores, numpy only, from the committed June arrays
(`../telepathy_reps.npz`). No model was loaded and nothing was collected. One lab, one machine, written by
an AI agent working for the lab. Outside reruns: 0.

## verdict: `WALL_PASSED__search_reaches_half_of_the_true_dictionary`

Computed by `styxx.prereg_ci.rescore` from the sealed table, not chosen. Both controls held: June's 90 rows
were re-derived exactly, and the search recovered every model's anchors from its own copy at 1.0.

Means over the 80 cross-family ordered pairs of the ten June models, 96 probe words each:

| reading | June's dictionary | the search's dictionary | the true dictionary |
|---|---|---|---|
| the receiver picks the sent word (top-1; chance 0.0104) | 0.1441 | **0.7949** | 0.8322 |
| the word, among the 12 of its kind (chance 0.0833) | 0.2686 | 0.8207 | 0.8512 |
| anchors paired with the right word | 0.1662 | 0.8906 | 1 |
| anchors paired with the right kind | 0.3826 | 1.0000 | 1 |
| agreement of the two distance matrices at the dictionary | 0.1542 | 0.8829 | 0.8907 |

- **Gate.** Top-1 rose by 0.6508. All 40 unordered pairs are better than under June's dictionary, none
  worse, none tied. The bar for "passed the wall" was half of what the true dictionary delivers, 0.4161;
  the mean is 0.7949, which is 0.955 of what the true dictionary delivers, and 79 of the 80 pairs clear the
  bar on their own.
- **The weakest pair** is Phi-3.5-mini to gpt2: 0.2708, where June's dictionary gave 0.0417. The five
  lowest pairs all involve Phi-3.5-mini.
- **24 of 80 dictionaries are right in all 96 anchors.** The median pair has 0.906 of them right; the
  lowest 0.635.
- **Every model's anchors fall into the 8 true categories from its own distances alone**, in all ten
  models (group purity 1.0 everywhere; read for the report, never given to the search).
- **In 29 of 80 pairs the winning candidate did not come from the best-scored pairing of groups** but from
  the second to sixth. Keeping six mattered.

## what is left of the wall

The first study said the wall was the search. Most of it was. What is left is partly something else: in
**11 of 80 pairs the search returned a dictionary that scores above the true one** on the agreement of the
two distance matrices and is not the true one. There the score the search climbs prefers a slightly wrong
dictionary, and no better search of that score would fix it. In 24 pairs the search returned the truth; in
the other 45 it returned something scoring below the truth, so a better search could still gain there.

## reported, gating nothing

- **Same-family pairs** (the development set; not a result): top-1 0.9750 against June's 0.4625,
  dictionary 0.9740 against 0.3500.
- **By tokenizer class** (search top-1; June's): both models put a start token before the text, 4 pairs:
  0.9740; 0.4531. One does, 42 pairs: 0.8343; 0.1439. Neither does, 34 pairs: 0.7252; 0.1081. As in the
  first study this decides nothing; it is the pattern the sealed re-extraction is there to test.
- Top-5 0.9419; the picked word is of the right kind 0.9559 of the time.

## two checks after the run, outside the plan

`checks_after_run.py`, `checks_after_run.json`. They gate nothing and were written after the verdict.

- **The score is not an artifact of how it is scored.** Llama-3.2-3B to gemma-2-2b, searched again in new
  hidden orders: all 96 anchors right. The same dictionary scored with a wrong unscrambling: 0.0312
  (chance 0.0104).
- **A high agreement does not certify a dictionary.** The same sender searched against a made-up receiver
  that shares only the design of 8 groups of 12 reaches an agreement of 0.8226; the real pair reaches
  0.9513. Group structure alone buys most of the score, so the score cannot be read as proof that a
  dictionary is right. The first study's remark that a search "can be judged without labels" by its
  criterion needs this limit beside it.

## what this does not show

- **Anything about arrays without the bare-word template.** These are the June arrays, exposed for 7 of
  the 10 models by the lab's own census. `PREREG_telepathy_v1_clean_reps_2026_12_21.md` is sealed and not
  yet run; it scores June's finder, not this search, so the search on clean arrays would be reported there
  as a number outside its gate.
- **A search that knows nothing.** It is told that the anchors come in 8 groups of 12. It is told no word
  and no membership, and it found the groups itself, but on a word set with no such design, or with an
  unknown one, it has not been tried.
- **Independence from its development.** Its settings were fixed before it touched any model's arrays,
  and the only arrays it touched before the seal were the 10 same-family pairs. The first study's
  cross-family numbers for June's finder had been seen; the search's had not.
- **Sentences, people, or models outside these ten.** Single words in 8 hand-made categories; both models
  read through the same sentence frames; one hand wrote the plan, the code and this file.
- **A first.** Matching two sets of embeddings with no pairs is a studied problem (word translation
  without parallel data, Gromov-Wasserstein alignment, the methods in
  `../PRIOR_ART_structural_translation_2026_06_10.md`). This is a search fitted to one battery. What it
  adds here is the number on the lab's own protocol and the proof that the June gap was the search.

## what it changes in the June documents

Nothing is edited. `FINDING_gavagai_scale_2026_06_10.md` and `FINDING_matcher_v1_2026_06_10.md` call the
matcher the bottleneck and list rungs; a search that gets past it on these arrays now exists, and their
"status of the wall" sections would each take a dated back-pointer to this file. `FINDING_telepathy_v0`'s
sentence that alignment, not encoding, is where the channel grows is borne out: with a better dictionary
and nothing else changed, 0.1441 becomes 0.7949.

## re-running

```
python papers/mind-instrument/telepathy-v1/run_search.py --out /tmp/receipt_search_again.json
python -m pytest tests/test_telepathy_v1.py -q
```

About six minutes on four CPU cores. The draws are seeded per pair.
