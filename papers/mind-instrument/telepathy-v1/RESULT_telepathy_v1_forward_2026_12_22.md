# RESULT: telepathy v1, the forward test. Five models and two word sets this work had never read join the network as predicted: 0.881 on June's words with a new model in the pair, 0.668 on new kinds, 0.994 on words drawn at random. Seven gates of seven

Fathom Lab, 2026-12-22 (UTC). Scored against `PREREG_telepathy_v1_forward_2026_12_22.md`, sealed at commit
`7a084c6e` (seal line 12 of `prereg-ci.seals.jsonl`) and pushed **before the arrays it scores existed**:
GitHub's activity log for the branch records the push that carried the seal at 2026-12-22T01:14:16Z and the
push of the extraction's files at 08:00:42Z. That no new model had been loaded at the seal rests on the
laptop session's own account; what that session did between the seal and the extraction is listed in
section 5. Receipt: `receipt_forward.json`; the dictionaries: `dictionaries_forward.npz`.

Two steps, two machines. The extraction ran on the lab's laptop (`extract_reps_fresh.py`, locked) and its
two files, `reps_fresh.npz` and `extract_fresh_meta.json`, were committed as written by another session of
the lab. The scoring ran here: one run of `run_forward.py`, 2728 seconds on 4 CPU cores, numpy only. One
lab, written by an AI agent working for the lab. Outside reruns: 0.

## verdict: `FORWARD__holds_on_new_models_new_kinds_and_drawn_words__network_holds`

Computed by `styxx.prereg_ci.rescore` from the sealed table, not chosen. It is the table's top row. The
author's written odds that every gate would hold were 0.20. **The pass is on five new models, not the six
the plan named**: the sixth, one of the two the plan called likely weak, never loaded (section 1).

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
- **Its absence is not neutral.** The plan's prior named mamba-790m and deepseek-coder as the likeliest weak
  partners, and weak new models as the risk to the impostor line. mamba was read and was not weak;
  deepseek-coder was never read, so the model the test was most likely to stumble on is the one missing.
  With it, the line gate would have had 380 honest pairs in place of 320, 60 of them deepseek-coder's. Had
  39 or more of those 60 fallen under the line, with every other pair where it is, that gate would have
  failed (balanced accuracy under 0.95). The two search gates could not have failed on it alone: with all
  30 of its pairs reading zero and the true-dictionary means unchanged, their ratios would be about 0.77
  and 0.79 against a bar of 0.5. A sixteenth model would also have changed every other pair's vote, so none
  of this says what would have happened.
- On June's words the 120 ordered pairs with a new model in them read **0.881** through a dictionary found
  from distances alone, against 0.916 through the true dictionary. That is higher than the ten old models
  among themselves in the same run (0.847). The author expected "near 0.75".
- No new model is a weak partner on June's words: SmolLM2 0.927, OLMo-2 0.897, granite 0.880, mamba 0.859,
  TinyLlama 0.855. The author had named mamba as a likely weak one. The lowest single pair is gpt2 to
  TinyLlama at 0.5625.

## 2. new kinds of words cross, lower than June's

- 16 hand-written categories that share no category and no word with June's: **0.668** over the 200
  cross-family ordered pairs, against 0.737 through the true dictionary. 197 of 200 pairs reach half of
  their own true-dictionary reading. (The receipt's `pairs_at_or_above_half_true`, 189, counts pairs at or
  above half of the cell's *mean* true-dictionary reading, 0.368.)
- This is lower than the author expected (0.75 to 0.85). Most of the gap is not the search: with the true
  dictionary these words read 0.737, against 0.916 for June's. The new probe kinds are harder to tell
  apart, for every model.
- The worst pair is Phi-3.5-mini to pythia-410m at 0.104, where the search failed and the true dictionary
  reads 0.625. mamba is the weakest new model here (0.556, against 0.640 through the true dictionary).

## 3. words drawn at random cross almost perfectly

- 192 words drawn by seed from the lab's recorded pool, with no categories (scrap, colleague, phenomenon,
  diagnosed, concert, ...): **0.994**, and the search found **every one of the 200 dictionaries fully
  right**.
- The author gave this gate 0.45 and expected 0.4 to 0.7, because the search leans on groups; the gate's
  basis in the plan cites the landmarks study's made-up data, where the search failed without them. (The
  forward runner's own made-up check, where the pair search half failed, was read after that table was
  written, as the plan says, and was not a reason for the 0.45.) Real words drawn at random turned out to be
  the easiest set, not the hardest. A likely reason: words in one category sit close together and are easy
  to confuse; words drawn at random sit far apart.
- A reading this clean could be a bug, so it was checked after the run, outside the plan
  (`checks_after_forward.py`, `.json`): six of these handshakes redone with the search called directly
  under other hidden orders and seeds. All six dictionaries came back fully right, and a random dictionary
  read chance (0.008 to 0.015). The neighbours of a drawn word are about meaning and largely shared
  between mamba, gpt2 and Qwen2.5-3B: "diagnosed" sits by "diagnosis" and "confessed" in all three; the
  nearest three to "tough" are harsh, uncomfortable, flexible in mamba, harsh, uncomfortable, controversial
  in gpt2, and harsh, huge, poor in Qwen2.5-3B.

## 4. the network readings hold on the new cells

The forward cells are June's words with a new model in the pair and the new kinds: 320 ordered pairs.

- **The vote** lifts the mean from 0.748 to 0.791. It is not better everywhere: it reads lower than the
  search in 15 of the 120 forward pairs on June's words and in 24 of the 200 on the new kinds.
- **The certificate**: 19,172 anchors have a vote share of 0.75 or more, 0.624 of all, and 19,142 of them
  are paired right (0.998). On the new kinds alone, all 10,706 certified anchors are right.
- **Impostors**: a model that holds other words in the anchors' place. The line was fixed at 0.577 from
  the clean run and applied unfitted. Every honest pair is at or above it (lowest 0.620) and every one of
  560 impostor pairs below (highest 0.323).

## 5. between the seal and the extraction

Added on 2026-12-22 after an independent re-check asked for it. Everything here is the laptop session's
own account, from the message of the extraction commit `89cc41fb`; none of it was checked from this
machine. The first write-up of this result left it out.

After the seal and before the extraction, on the laptop:

- **The six new repositories were downloaded before `--check`**, by the session's own helper, where the
  README expected `--check` to do it. Each file's size, and the large files' sha256, were checked against
  the hub. The session read the repositories' public file lists and small text files (config, tokenizer
  files, README), and its reviewing agents read copies of those.
- **The configs and tokenizers of all sixteen models were loaded** and the tokenizers run on one string,
  "hello world": once offline, where seven of them failed, and once online.
- **A rehearsal**: a second full run of the sealed *clean* extractor, over the ten old models and June's
  words. It is in no plan, went to a scratch folder, was not committed and not scored. Its rows matched the
  committed clean arrays at a cosine of 0.999 or more.
- `--check`, run once, passed one word ("river", which is in none of the three word sets) through each of
  the six that loaded.
- The extraction ran online, with the machine's saved hub login (three of the old repositories are gated).
- Another session of the lab used the same GPU in the hours before, on six of the ten old models with its
  own prompts. Whether any of its prompts held a word of the new sets was not checked.

By the same account: no weights of the six were loaded into a model before `--check`; no model was put
through a word of either new set before the run; and the session loaded no array of `reps_fresh.npz` and
looked at no value in it before committing the files.

**Mamba is read one block deeper than the other models.** The locked extractor reads index
`int(0.66 x layers)` of the library's hidden-state list: 31 of 48 for mamba-790m. For the other models that
index is the output of block 31. Mamba's list has no entry for the embeddings, so for it the same index is
the output of block 32 (0.667 of the depth, where the rule gives 0.646). The locked code was not changed.
The plan did not foresee this, and the reading for mamba is at that depth.

What this leaves of "sealed". The plan, the locked files and the pass lines are byte for byte what was
sealed. Nothing listed above reads a new model's state on a word of the test. But the six repositories
were fetched and their small files read before `--check`, a step the plan did not picture; the rehearsal is
outside every plan; and the claim that the six models were untouched at the seal is the laptop's word and
not an outside record.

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
- the sixth model. deepseek-coder-1.3b, the one trained mostly on code and one of the two the plan
  expected to be weak, was never read. The result is about five new models;
- an independently timed seal. GitHub's log dates the two pushes; nothing outside the lab dates the
  laptop's first contact with the six models;
- an open vocabulary. The receiver still picks from a closed list of 96 candidate words;
- that new kinds cross as well as June's. They read 0.668; 3 of 200 pairs miss half of their own
  true-dictionary reading and 11 of 200 are under half of the cell's mean;
- other languages, phrases or sentences. Every item is one English word.

## corrections, 2026-12-22

Made after an independent re-check of this result (ten read-only agents and spot checks, run for the lab).
The re-check reports that all seven gates reproduce from the arrays and the receipt. No number in the
receipt and no gate changed. Each point below was checked against the receipt, the arrays or the extraction
commit before it was applied; all four held. What changed in this write-up:

1. "189 of 200 pairs reach half of their true-dictionary reading" was wrong. 189 is the receipt's count
   against half of the cell's mean; against each pair's own reading it is 197 of 200. Both are now given.
   The limit that said "one pair in twenty" is corrected the same way.
2. Section 5 is new: what the laptop did between the seal and the extraction, and Mamba's layer. The
   opening paragraph no longer says the plan was pushed "before any of the new models was loaded" as a
   bare fact; it gives GitHub's times for the two pushes and says what rests on the laptop's account.
3. The verdict paragraph and section 1 now say the pass is on five new models, that the missing one was
   named in the plan as likely weak, and what its 60 pairs could and could not have changed.
4. Small ones: the neighbours of "tough" in Qwen2.5-3B are harsh, huge, poor, so the example is given per
   model; the vote's losses are counted on the forward pairs (15 of 120) and not on all cross-family pairs
   on June's words (20 of 200); 0.5625 is printed in full; the reason given for the 0.45 prior no longer
   cites a made-up check the plan says was read after the prior was written.

## files

`reps_fresh.npz` and `extract_fresh_meta.json` (the laptop's extraction, as written),
`receipt_forward.json` (every pair and every impostor pair), `dictionaries_forward.npz`,
`checks_after_forward.py` and `.json` (after the run, not sealed). To repeat the scoring, see the README.
