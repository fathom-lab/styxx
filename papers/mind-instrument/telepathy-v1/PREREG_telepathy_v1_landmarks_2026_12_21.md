# PREREG: telepathy v1, told nothing. Does a search that is given no design of the word set get past the wall, on the June words and on the lab's larger August bank?

status: frozen 2026-12-21, after the two studies beside it ran (`RESULT_telepathy_v1_2026_12_21.md`,
`RESULT_telepathy_v1_search_2026_12_21.md`) and before this search was run on any cross-family pair of
either word set. What was seen is listed under "what was seen before this seal". Every file the study runs
is listed under "locked files" with its sha256.

One lab, one machine (a cloud container: 4 CPU cores, 15 GB, no GPU, numpy 2.5.3, no scipy, no torch).
Written by an AI agent working for the lab. Outside reruns: 0.

## why

The search of `RESULT_telepathy_v1_search` lifted cross-family top-1 on the June arrays from 0.1441 to
0.7949. Two limits were written under it. It was told that the anchors come in 8 groups of 12. And every
number was read from the June arrays, which the lab's census lists as exposed to the bare-word template for
7 of 10 models. This study removes the first limit and tests the second from another side:

- **the search is told nothing** about the word set: not the number of groups, not their sizes, not
  whether there are groups;
- it is run on a **second word set whose extraction the November erratum cleared**: the August bank of
  `papers/disjoint-worlds` (462 hand-typed concepts, each read at the last token of whole sentences, so no
  word stands alone at position 0; the erratum, section "other documents", read the extractor behind the
  banks `run_b31v2.py` writes, and the fifth bank, Qwen2.5-3B, comes from the same function through
  `run_b35b.py`).
  That bank has five models, four times as many anchors, and no group design: its concepts were typed in
  blocks of unequal size.

The re-extraction of the June words without the bare-word template is a separate sealed plan
(`PREREG_telepathy_v1_clean_reps_2026_12_21.md`) that is being run on a machine with the models. Nothing
here touches it.

## the search (`telepathy_landmarks.py`)

It reads the two models' anchor distance matrices and nothing else.

1. For each group count k in 4, 6, 8, 12, 16, each model's anchors are split into k groups by plain
   k-means on coordinates rebuilt from that model's own distances. Groups may be of any size.
2. The two models' groups are paired by the agreement of their two k x k tables of mean distances between
   groups: every pairing for k up to 8, 200 restarts of swap hill-climbing above that. The best 2 pairings
   per k are kept.
3. The paired groups serve as landmarks. Every anchor is described by its mean distance to each landmark,
   and the two models' anchors are matched one to one on those descriptions, with no restriction to groups.
   Then June's refinement.
4. The 2 candidates with the highest agreement between the two distance matrices are annealed over swaps
   (300 sweeps) and refined again. The best-agreeing dictionary among all candidates and June's own is
   returned. No choice reads a label.

Both models' anchors are in hidden orders during the search. Every setting was written before the
development run below and none was changed after it.

## the two word sets (`run_landmarks.py`)

- **J, the June words.** `../telepathy_reps.npz`: ten models, 96 anchors, 96 probes, 80 cross-family
  ordered pairs. June's protocol and readings, as in the two studies beside this one.
- **A, the August bank.** `papers/disjoint-worlds/_b31v2_ptsA.npz` (Llama-3.2-3B),
  `_b31v2_pts_gemma_2b.npz`, `_b31v2_pts_llama_1b.npz`, `_b31v2_pts_qwen_1p5b.npz`,
  `_b35b_ptsA_qwen3b.npz`: five models, 462 concepts in one order. Anchors and probes are b34v3's split
  (`default_rng(343).permutation(462)`: the first 70 are the probes, the other 392 the anchors), so the
  probes are the 70 concepts the August reads were scored on. 16 of the 20 ordered pairs are cross-family.
  The message is June's: a probe's distances to the sender's 392 anchors, in June's frame (centred on the
  anchor mean, unit rows). The receiver picks among its 70 candidates; chance 1/70. June's finder is run on
  the same matrices as the baseline, the receiver's anchors hidden.

Self-pair control in both sets: the search on each model against its own copy in a hidden order. Seed
20261223.

## the decision

```gates
{"gates": {"G_recon": {"metric": "result.recon.ok", "op": ">=", "value": 1,
                       "power_basis": "the June baseline is June's only if June's 90 rows are re-derived exactly",
                       "metric_means": "1 if all 90 rows of telepathy_v0_result.json are re-derived exactly, else 0"},
           "G_pipe": {"metric": "result.pipe.ok", "op": ">=", "value": 1,
                      "power_basis": "June's VOID-PIPELINE bar of 0.99, for this search, on all ten June models and all five August models",
                      "metric_means": "1 if the search recovers >= 0.99 of every model's anchors from its own copy in a hidden order, in both word sets, else 0"},
           "G_J": {"metric": "result.J.top1", "op": ">=", "value": 0.4161,
                   "power_basis": "the bar the told search had to clear: half of 0.8322, what the true dictionary delivers on the June arrays",
                   "metric_means": "mean over the 80 cross-family ordered pairs of the June words of top1 through the told-nothing search's dictionary"},
           "G_A_half": {"metric": "result.A.top1_over_true_dictionary", "op": ">=", "value": 0.5,
                        "power_basis": "the same bar on the August bank, where the true dictionary's value is not known before the run: half of what it delivers there",
                        "metric_means": "mean cross-family top1 through the search's dictionary over mean cross-family top1 through the true dictionary, August bank, 16 ordered pairs"},
           "G_A_gain": {"metric": "result.A.top1_gain_over_june", "op": ">", "value": 0.0,
                        "power_basis": "the search must decode better than June's finder on the same matrices; with 8 unordered cross-family pairs a sign test is weak, so it is reported and the mean decides",
                        "metric_means": "mean cross-family top1 through the search's dictionary minus the same mean through June's finder's dictionary, August bank"},
           "G_A_null": {"metric": "result.A.p_broken", "op": "<", "value": 0.01,
                        "power_basis": "1000 draws of the broken channel; the smallest reachable p is 1/1001",
                        "metric_means": "p of the observed mean cross-family top1 on the August bank against means under dictionaries with no fixed point"}},
 "outcomes": [{"when": {"G_recon": false}, "verdict": "INVALID__v0_not_rederived"},
              {"when": {"G_pipe": false}, "verdict": "INVALID__pipeline"},
              {"when": {"G_J": true, "G_A_half": true, "G_A_gain": true, "G_A_null": true},
               "verdict": "TOLD_NOTHING__passes_on_both_word_sets"},
              {"when": {"G_J": true}, "verdict": "TOLD_NOTHING__passes_on_the_june_words_only"},
              {"when": {"G_A_half": true, "G_A_gain": true, "G_A_null": true},
               "verdict": "TOLD_NOTHING__passes_on_the_august_bank_only"},
              {"when": {}, "verdict": "TOLD_NOTHING__fails_on_both"}],
 "smoke_verdict": "INVALID__smoke"}
```

Rows are read in order and the earliest whose `when` holds is the verdict.

## what each row would and would not license

- **passes_on_both_word_sets**: a search given two distance matrices and no design finds cross-family
  dictionaries that carry June's message at half or more of what the true dictionary carries, on the June
  words and on a second, larger word set whose extraction has no bare-word template. The limit "it was
  told the groups" would come off the earlier result. It would not license: a claim about the June words on
  clean arrays (the sealed re-extraction answers that); word sets without any group structure (on made-up
  points with no groups the search did worse than June's finder, below); sentences; models outside these.
- **passes_on_the_june_words_only**: the hint was not needed on the June words; the August bank, with more
  anchors and no design, defeats the search or gains nothing over June's finder there.
- **passes_on_the_august_bank_only**: the search needs to be told the design on the June words.
- **fails_on_both**: the earlier result leaned on being told the design. The loss ships.
- **INVALID rows**: no other number is read.

Reported in full, gating nothing: per pair in both sets, the dictionary's accuracy, top-1 and top-5, the
agreement at the search's, June's and the true dictionary, which candidate and which k won; the sign test
over unordered pairs; the told search's numbers beside the told-nothing ones on the June words; and, for
the three pairs b34v3 scored (Llama-3.2-3B to Llama-3.2-1B, gemma-2-2b and Qwen2.5-1.5B), its committed
pairing accuracy and read beside this study's, with the note that its read was a trained map and this is a
relational message.

## the author's prior, written before the run

Passes on the June words: inside families the told-nothing search chose k = 8 by itself in every pair and
found 0.954 of the dictionary. The August bank is the open one. Inside families it found 0.834 of 392
anchors where June's finder found 0.387, but June's finder already decoded 0.779 there, so the room to gain
is smaller, and b34v3's discovery all but failed on Llama-3.2-3B to Qwen2.5-1.5B (0.0536). The author
expects the bank to pass and would not be surprised if the Qwen pairs drag the mean under the bar.

## what was seen before this seal

- Everything in `receipt.json`, `receipt_search.json` and their RESULTs.
- The committed August receipts (`b34v3_result.json` and the documents around it): pairing accuracies and
  reads for three pairs, by a different method.
- The search on made-up data (`made_up_landmarks.py`, output in `made_up_landmarks.txt`): dictionary
  accuracy 0.69 to 0.96 on made-up sets with even and uneven groups where June's finder gave 0.15 to 0.38;
  and **0.03 against June's 0.10 and 0.06 on made-up points with no groups at all**, where it returned a
  wrong dictionary that outscored June's.
- **The search on the same-family ordered pairs of both word sets** (`run_landmarks.py --dev`, once): June
  words, 10 pairs: dictionary 0.954 against June's 0.350, top-1 0.979 against 0.4625. August bank, 4 pairs
  (the two Llamas, the two Qwens): dictionary 0.834 against 0.387, top-1 0.914 against 0.779. No setting
  was changed after it. Those pairs are development and not part of any gate.
- Not seen: this search, or June's finder, on any cross-family pair of the August bank; this search on any
  cross-family pair of the June words; the true dictionary's top-1 on the August bank across families.

## known limits, written before the run

- The 70 August probes are the concepts the lab's August reads were scored on, several times
  (`ADDENDUM_battery_and_holdout_limits_2026_09_01.md`, limit 2). This search fits nothing on them, but
  they are not fresh.
- The August bank's selection is unrecorded (the same addendum, limit 1), and 35 of its 462 words are more
  than one token in some of these tokenizers.
- A high agreement score does not certify a dictionary (`checks_after_run.json`).

## rules for the run

- One run of `python papers/mind-instrument/telepathy-v1/run_landmarks.py`, unmodified, writes
  `receipt_landmarks.json`. A run that crashes is rerun whole. The receipt is committed whatever it says.
- Any change to a locked file, a setting, a bar or the arrays is an amendment, sealed with
  `prereg-ci seal --amends` and a `seen` level.

## locked files (sha256)

- `telepathy_landmarks.py` `0d02292e77d8119c459094d51c78b194025930ab66639a09c1be6af9e5d97830`
- `run_landmarks.py` `11c8c2b2d0f4499a004720b290646ec22d626d17766761a15fb007567723aff4`
- `telepathy_search.py` `e9e8cc7028944196ebc953d11ef6c76d6dafb947e4feccca3c0be4c41f6b376c`
- `telepathy_lib.py` `d914d0a63d7d29f105ae8e9ab2dcc52fe850ee137d368c53c5a0e0b2b4859e33`
- `run.py` `2e7bbcf0d93e8a4176403794d9fbe365b82c487cb98034724d92aa6ea068066c`

The smoke check behind this seal (`run_landmarks.py --smoke`: made-up "models" in both arenas, code check
only) wrote verdict `INVALID__smoke`; on those made-up worlds top-1 was 0.898 against June's finder's 0.458
with 96 anchors, and 1.000 against 0.967 with 200 anchors of uneven groups. Those numbers test the code
paths and say nothing about any real model.
