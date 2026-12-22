# RESULT: telepathy v1, the forward test. Five models and two word sets this work had never read join the network as predicted: 0.881 on June's words with a new model in the pair, 0.668 on new kinds, 0.994 on words drawn at random. Seven gates of seven

Fathom Lab, 2026-12-22 (UTC). Scored against `PREREG_telepathy_v1_forward_2026_12_22.md`, sealed at commit
`7a084c6e` (seal line 12 of `prereg-ci.seals.jsonl`) and pushed **before any of the new models was loaded**.
Receipt: `receipt_forward.json`; the dictionaries: `dictionaries_forward.npz`.

Two steps, two machines. The extraction ran on the lab's laptop (`extract_reps_fresh.py`, locked) and its
two files, `reps_fresh.npz` and `extract_fresh_meta.json`, were committed as written by another session of
the lab. The scoring ran here: one run of `run_forward.py`, 2728 seconds on 4 CPU cores, numpy only. One
lab, written by an AI agent working for the lab. Outside reruns: 0.

## verdict: `FORWARD__holds_on_new_models_new_kinds_and_drawn_words__network_holds`

Computed by `styxx.prereg_ci.rescore` from the sealed table, not chosen. It is the table's top row. The
author's written odds that every gate would hold were 0.20.

| gate | reading | bar | |
|---|---|---|---|
| control: the extraction is the sealed one again, the inputs are the plan's | June tables of the ten old models differ from the clean run's by 0.0 at most; 20 of 20 self-recoveries at 1.000 | as written | **true** |
| new models, June's words: search over true dictionary | 0.962 (0.881 against 0.916) | 0.5 | **true** |
| new kinds, every cross-family pair: search over true dictionary | 0.908 (0.668 against 0.737) | 0.5 | **true** |
| drawn words, every cross-family pair: search over true dictionary | 1.000 (0.994 against 0.994) | 0.5 | **true** |
| the vote's gain over the search, forward cells | +0.043 (0.748 to 0.791) | above 0 | **true** |
| certified anchors paired right, forward cells | 0.998 on 0.624 of anchors | 0.95 on 0.2 | **true** |
| the fixed line 0.577 tells honest pairs from impostors | 320 of 320 honest at or above, 560 of 560 impostors below | balanced accuracy 0.95 | **true** |

What was predicted. Every earlier result of this folder was read on models and words the lab already
held. The plan said: if the handshake works because models hold a common geometry of word meanings, then
models nobody here has touched should join the same network, and words nobody chose should cross as well.
It named six models of other makers and two new word sets, fixed the pass lines, and was pushed before the
laptop downloaded anything.

## 1. five new models joined; one did not load

- Loaded: SmolLM2-1.7B, TinyLlama-1.1B, OLMo-2-1B, granite-3.1-2b and **mamba-790m, which is not a
  transformer**. The repository names had been written from memory and unchecked; these five were right.
- **deepseek-coder-1.3b did not load** on the laptop: its weights file needs a newer torch than the laptop
  has. As the plan requires, it was left out and not replaced. The plan needed at least four.
- On June's words the 120 ordered pairs with a new model in them read **0.881** through a dictionary found
  from distances alone, against 0.916 through the true dictionary. That is higher than the ten old models
  among themselves in the same run (0.847). The author expected "near 0.75".
- No new model is a weak partner on June's words: SmolLM2 0.927, OLMo-2 0.897, granite 0.880, mamba 0.859,
  TinyLlama 0.855. The author had named mamba as a likely weak one. The lowest single pair is gpt2 to
  TinyLlama at 0.563.

## 2. new kinds of words cross, lower than June's

- 16 hand-written categories that share no category and no word with June's: **0.668** over the 200
  cross-family ordered pairs, against 0.737 through the true dictionary. 189 of 200 pairs reach half of
  their true-dictionary reading.
- This is lower than the author expected (0.75 to 0.85). Most of the gap is not the search: with the true
  dictionary these words read 0.737, against 0.916 for June's. The new probe kinds are harder to tell
  apart, for every model.
- The worst pair is Phi-3.5-mini to pythia-410m at 0.104, where the search failed and the true dictionary
  reads 0.625. mamba is the weakest new model here (0.556, against 0.640 through the true dictionary).

## 3. words drawn at random cross almost perfectly

- 192 words drawn by seed from the lab's recorded pool, with no categories (scrap, colleague, phenomenon,
  diagnosed, concert, ...): **0.994**, and the search found **every one of the 200 dictionaries fully
  right**.
- The author gave this gate 0.45 and expected 0.4 to 0.7, because the search leans on groups and on
  made-up data without groups it half failed. Real words drawn at random turned out to be the easiest set,
  not the hardest. A likely reason: words in one category sit close together and are easy to confuse;
  words drawn at random sit far apart.
- A reading this clean could be a bug, so it was checked after the run, outside the plan
  (`checks_after_forward.py`, `.json`): six of these handshakes redone with the search called directly
  under other hidden orders and seeds. All six dictionaries came back fully right, and a random dictionary
  read chance (0.008 to 0.015). The neighbours of a drawn word are about meaning and are nearly the same
  in mamba, gpt2 and Qwen2.5-3B ("tough" sits by "harsh" and "uncomfortable"; "diagnosed" by "diagnosis"
  and "confessed").

## 4. the network readings hold on the new cells

The forward cells are June's words with a new model in the pair and the new kinds: 320 ordered pairs.

- **The vote** lifts the mean from 0.748 to 0.791. It is not better everywhere: among cross-family pairs it
  reads lower than the search in 20 of 200 on June's words and 24 of 200 on the new kinds.
- **The certificate**: 19,172 anchors have a vote share of 0.75 or more, 0.624 of all, and 19,142 of them
  are paired right (0.998). On the new kinds alone, all 10,706 certified anchors are right.
- **Impostors**: a model that holds other words in the anchors' place. The line was fixed at 0.577 from
  the clean run and applied unfitted. Every honest pair is at or above it (lowest 0.620) and every one of
  560 impostor pairs below (highest 0.323).

## the prior, scored

| gate | the author's chance | expected | what happened |
|---|---|---|---|
| new models | 0.85 | near 0.75; mamba and deepseek-coder likely weak | held; 0.881, above the old ten. mamba was not weak; deepseek-coder never loaded |
| new kinds | 0.80 | 0.75 to 0.85 | held on its ratio; the reading, 0.668, is under the expected range |
| drawn words | 0.45 | 0.4 to 0.7 where it works | held; 0.994. The author was wrong about which set would be hard |
| vote | 0.85 | a gain of 0.02 to 0.04 | held; 0.043 |
| certificate | 0.75 | 0.97 or more on June's words | held; 0.998 |
| line | 0.60 | weak new models the risk | held with no pair on the wrong side |
| every gate | 0.20 | | held |

## what this does and does not show

It shows that a prediction written and sealed before the data existed came true on five models from five
other makers, one of them not a transformer, and on two word sets this work had never read: the same
label-free handshake, the same search with its settings untouched, the same line.

It does not show:

- anything about large models. The new ones are all small, from 790 million to about 2 billion parameters
  by their names;
- an outside rerun. The lab extracted the arrays and the lab scored them. The extractor, the templates
  and the layer rule are the lab's own;
- the sixth model. deepseek-coder-1.3b, the one trained mostly on code, was never read;
- an open vocabulary. The receiver still picks from a closed list of 96 candidate words;
- that new kinds cross as well as June's. They read 0.668, and one pair in twenty misses half of its
  true-dictionary reading;
- other languages, phrases or sentences. Every item is one English word.

## files

`reps_fresh.npz` and `extract_fresh_meta.json` (the laptop's extraction, as written),
`receipt_forward.json` (every pair and every impostor pair), `dictionaries_forward.npz`,
`checks_after_forward.py` and `.json` (after the run, not sealed). To repeat the scoring, see the README.
