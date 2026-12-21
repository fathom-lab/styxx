# RESULT: telepathy v0's gate on clean arrays (telepathy v1, the second plan). June's gate holds without the bare-word template and the word crosses; top-1 is 0.2000 where June's arrays gave 0.1441

Fathom Lab, 2026-12-21. Scored against `PREREG_telepathy_v1_clean_reps_2026_12_21.md`, sealed at commit
`f2ebd8f4` (seal line 6 of `prereg-ci.seals.jsonl`) and pushed before the run. Receipt:
`receipt_clean_reps.json`, with `extract_meta.json` and `reps_clean.npz` beside it. One run of the plan's two
commands, unmodified, on all ten models: 763 seconds of extraction on one laptop GPU in float16, then 97
seconds of scoring on one CPU core. Before the day of the run `extract_reps_clean.py` had never been
executed against a model. On the run machine it was executed twice: on gpt2 alone, as the README's check,
and then on all ten for the receipt. One lab, one machine. Run and written up by an AI agent working for the
lab (the runner, below), in another session and on another machine than the one that wrote the plan and the
code. Outside reruns: 0.

Three names used below. June's arrays are `../telepathy_reps.npz`, the mean of 8 templates per word that
June's finding was read from. The clean arrays are `reps_clean.npz`, the same extraction with the bare-word
template left out of each mean. The sealed study is the one beside this one
(`PREREG_telepathy_v1_2026_12_21.md`, `RESULT_telepathy_v1_2026_12_21.md`, receipt `receipt.json`), which
read June's arrays.

## verdict: `V0_GATE_HOLDS__word_crosses`

Computed by `styxx.prereg_ci.rescore` from the sealed table, not chosen. All six gates read true. Neither
INVALID row applies: no model failed to load, no control failed, nothing was patched around and no amendment
was sealed. The controls held: all ten models were extracted, the 8-template mean reproduced June's stored row
for every word of every model (the smallest cosine in each model rounds to 1.000000, where the bar is 0.99),
no clean input was one token alone, and every model decoded and matched itself at 1.0.

Every number below is a mean over the 80 cross-family ordered pairs of the ten June models, 96 probe words
each, on the clean arrays, unless marked.

| question | reading | value | against |
|---|---|---|---|
| did this extraction reproduce June's arrays? | smallest cosine of an 8-template row with its stored June row, any model | **1.0000** | bar 0.99; rows under the bar: 0 of 1920 |
| does June's gate pass without the bare-word template? | top-1, v0's label-free dictionary | **0.2000** | June's bar 0.1042, ten times chance; broken channel at most 0.0125 in 1000 draws, p = 0.001 |
| does the word cross, once its kind is given? | within-kind, v0's dictionary | **0.3184** | chance 0.0833; bar 0.1667; broken channel at most 0.0882 in 1000 draws, p = 0.001 |
| how far is the clean number from June's? (reported, gates nothing) | top-1, clean arrays minus June's arrays | **+0.0559** | June's arrays 0.1441; the author's prior was a move of at most 0.03 |

p = 0.001 is 1/1001, the smallest value 1000 draws can give.

## what each part says

**The extraction reproduces June's stored rows.** June recorded no revisions and no library versions, so
the cosine control is the only link between the two extractions, and it held as tightly as six decimals can
show: for each of the ten models the smallest cosine between this run's 8-template row and June's stored
row rounds to 1.000000, and so does the median. A second reading, made after the run from the two committed
array files, agrees. A June row is the mean of 8 unit vectors and a clean row is the mean of the last 7 of
them, so 8 times the June row minus 7 times the clean row has to be one unit vector. For nine models its
norm departs from 1 by less than 0.000001 in every word, the size of float32 rounding. For Phi-3.5-mini it
runs from 0.9991 to 1.0008: that model's states differ from June's in the fourth decimal, and why was not
tested (the run loaded it without `trust_remote_code`, where June's loop passed it). So for nine models the
clean arrays are June's arrays with one unit vector taken out of each mean, and for Phi-3.5-mini the vector
taken out is of unit length to within 0.001. That the vector is the bare-word state is what the extractor's
code says; these two readings cannot tell which template it was.

**What was taken out, seen in the arrays** (reported, gates nothing). The erratum
(`papers/real-convergence/ERRATUM_real_convergence_2026_11_10.md`) found that where a tokenizer adds no
start token, a one-token word given alone sits at position 0, and that Qwen2.5 and Phi-3.5 carry a very
large activation there: the position-0 state. The lab's census
(`../CENSUS_start_token_exposure_2026_11_10.md`) listed June's telepathy arrays as exposed to it and
measured no number. The removed vectors fit that account (`checks_after_clean_run.json`). In each of the
seven models whose tokenizer adds no start token, a group of removed vectors lies within a cosine of 0.99
of one of them: 90, 92, 88, 74, 74, 68 and 90 vectors, where the extractor counted 90, 90, 88, 74, 74, 68
and 90 one-token inputs (Qwen2.5-1.5B, Qwen2.5-3B, Phi-3.5-mini, gpt2, gpt2-large, pythia-410m,
Qwen2.5-0.5B). The groups hold the same 90 rows in Qwen2.5-1.5B and Qwen2.5-0.5B, and the same 74 in gpt2
and gpt2-large. Qwen2.5-3B's 92 are those 90 and two more, so in that model at least two inputs of more than
one token lie in the group; that was not followed up. Which words are in each group was not matched against
which inputs were one token: the extractor saved counts only. In the two Llama-3.2 models no two removed
vectors are that close. In gemma-2-2b, which puts a start token before every input, 165 of the 192
removed vectors still lie within a cosine of 0.9 of one of them: its bare-word state is close to one
direction for most words too.

**June's gate passes on clean arrays.** With the bare-word template dropped, the receiver names the sent word
0.2000 of the time through a dictionary found with no labels. June's bar is 0.1042. The broken channel reaches
0.0085 on average and 0.0125 at most in 1000 draws. 60 of the 80 pairs are at ten times chance or above on
their own (56 above it); on June's arrays 44 were (40). In the plan's words: June's gate passes on arrays with
no bare-word template, and the exposure the census listed did not make the June result. The plan does not
license the June number itself: 0.2000 replaces 0.1441 wherever the result is quoted.

**The clean number is higher, and the author's prior missed its size** (reported, gates nothing). The plan
was written because a feature shared by the one-token words of several models could have raised June's
number. The reading on the clean arrays is 0.0559 higher than on June's arrays, not lower: 57 of the 80
pairs rose, 20 fell and 3 stayed (`checks_after_clean_run.json`). The prior had two halves. The gate holds:
it did. The clean number sits within 0.03 of 0.1441: it did not, 0.2000 is outside 0.1141 to 0.1741. Why
the reading rose is not tested here, and no null was drawn for the difference. It rose in all three
tokenizer classes. In the four pairs where both models put a start token on every input and no input was
ever one token alone (Llama-3.2 with gemma-2-2b) the mean went from 0.4531 to 0.5104: three pairs rose and
one fell (Llama-3.2-1B sending to gemma-2-2b, 0.4479 to 0.4167). Those four pairs are not a clean comparison
either: gemma's removed vectors are close to one direction and the Llamas' are not, so a state of that kind
left these pairs too, on gemma's side only. And four pairs decide nothing.

**The word crosses.** Handed the 12 candidates of the right category, the receiver picks the sent word 0.3184
of the time (0.2686 on June's arrays, a difference of +0.0497), 3.8 times chance. 78 of the 80 pairs are at
twice chance or above on their own (77 above it; 75 and 70 on June's arrays); the lowest is 0.1146. The same
reading with the true dictionary is 0.9085 (0.8512 on June's arrays).

## reported, gating nothing

The sealed study's readings, on the clean arrays; a bracket of bare values gives the same readings on June's
arrays.
The differences are taken from `receipt.json` and `receipt_clean_reps.json` by `checks_after_clean_run.py`,
outside the locked code: the 150 numeric entries of the seven summary blocks that both receipts hold
(`pipe`, `T1`, `K1`, `K2`, `I1`, `NET`, `descriptive`), bars and counts among them, are in
`checks_after_clean_run.json` with both values and their difference. The 90 per-pair rows are not in that
table; the same file holds counts and extremes of them. This plan's table has no gate on the next three
readings and they are not verdicts of this study.

- **The words in the dictionary (no gate here).** v0's dictionary pairs 0.2078 of anchors with the right word
  (0.1662) and 0.4242 with the right category (0.3826). Scramble its words inside their categories and top-1
  falls from 0.2000 to 0.0682 on average, at most 0.0779 in 1000 scrambles, p = 0.001; the within-kind
  reading falls from 0.3184 to 0.1749 on average.
- **The criterion at the two dictionaries (no gate here).** The true dictionary outscores the found one on
  v0's own criterion in 80 of 80 pairs: 0.9659 at the truth (0.9585), 0.7124 at the dictionary v0 found
  (0.6925). The smallest gap in any pair is 0.18 (0.19); the lowest value the truth takes in any pair is
  0.95 (0.94) and the highest any found dictionary takes is 0.80 (0.79). The raw agreement of the two
  models' distance matrices is 0.9079 at the truth (0.8907) and 0.1924 at the found dictionary (0.1542).
  v0's refinement, started at the true dictionary, stays there in 80 of 80 pairs, as on June's arrays. With
  the true dictionary top-1 is 0.8969 (0.8322), against 0.2000 with the dictionary v0 finds.
- **The network consensus (no gate here): no gain, as on June's arrays.** Consensus minus pairwise top-1 is
  -0.0126: of the 40 unordered pairs 16 are better, 23 worse and 1 tied, sign test p = 0.34 (on June's
  arrays -0.0009; 20, 17 and 3; p = 0.74). The consensus dictionary pairs 0.2026 of anchors with the right
  word, where the pairwise ones pair 0.2078 (0.1685 and 0.1662). A null on both sets of arrays.
- **The sealed study's own table**, read on this receipt as a description, lands on the row it landed on
  with June's arrays: `WORD_CROSSES__dictionary_carries_words__SEARCH_LIMITED__NETWORK_NO_GAIN`. Its
  reconciliation gate is true by construction here, because `run.py` skips the reconciliation when it is
  given other arrays.
- **A dictionary that knew only kinds.** The true dictionary with its words scrambled inside categories
  decodes top-1 at 0.1690 (mean of 1000 scrambles) and within-kind at 0.2667. On June's arrays v0's
  label-free dictionary was about level with that (0.1441 and 0.2686 against 0.1591 and 0.2559); on the clean
  arrays it is above it on both readings, at 0.2000 and 0.3184.
- **By probe category** (top-1, then within-kind; June's arrays in brackets): building 0.2708, 0.3510
  (0.2167, 0.2979); sport 0.2490, 0.2906 (0.1979, 0.2292); tool 0.2271, 0.3844 (0.1885, 0.3354); drink
  0.2156, 0.3750 (0.1292, 0.3177); kitchen 0.1865, 0.3708 (0.1031, 0.2958); emotion 0.1802, 0.2021 (0.1240,
  0.1698); clothing 0.1531, 0.3292 (0.0927, 0.2812); plant 0.1177, 0.2437 (0.1010, 0.2219). All eight rose
  on both readings; plant rose least.
- **By tokenizer class** (top-1; within-kind; top-1 with the true dictionary; June's arrays in brackets):
  both models put a start token before the text, 4 ordered pairs: 0.5104; 0.5990; 0.9870 (0.4531; 0.5625;
  0.9818). One does, 42 pairs: 0.2121; 0.3269; 0.9058 (0.1439; 0.2696; 0.8606). Neither does, 34 pairs:
  0.1486; 0.2748; 0.8753 (0.1081; 0.2328; 0.7794). The classes come from a fixed table in `run.py`, which
  still calls gemma-2-2b's start token assumed. The extractor measured it: Llama-3.2-1B, Llama-3.2-3B and
  gemma-2-2b put a start token on every input; the other seven do not (it kept a yes or no and no count, and
  68 to 90 of their 192 bare inputs were one token alone). The fixed table agrees with the measurement for
  all ten, and gemma-2-2b's entry, which `run.py` marks as assumed, is now measured.
- **Same-family pairs** (10 ordered pairs): top-1 0.4458 (0.4625), within-kind 0.5365 (0.5656), dictionary
  accuracy 0.3625 (0.3500). The two readings fell (by 0.0167 and 0.0292) where the cross-family ones rose;
  the dictionary's accuracy rose.
- **Top-5**: 0.4783 (0.3867).
- **The pairs that moved most** (top-1, from June's arrays to the clean ones): gpt2-large sending to
  pythia-410m, from 0.1146 to 0.5312; pythia-410m sending to gpt2-large, from 0.1458 to 0.4479; Llama-3.2-1B
  sending to Qwen2.5-1.5B, from 0.1771 to 0.4688. Down: Qwen2.5-3B sending to pythia-410m, from 0.2708 to
  0.1667; Llama-3.2-3B sending to Qwen2.5-3B, from 0.2604 to 0.1667.
- **How far the rows moved.** The cosine of a clean row with its June row is 0.9882 at the lowest (one word
  of Qwen2.5-0.5B), and the per-model medians run from 0.9947 to 0.9992. The scoring centres each model's
  rows on its anchor mean before it reads anything (`telepathy_lib.profiles`), so a raw cosine this close
  to 1 does not bound how far the scored profiles moved: top-1 moved from 0.1441 to 0.2000.

What the extraction recorded for each model (`extract_meta.json`; all ten on the GPU in float16; for all
ten the control's smallest and median cosine round to 1.000000, with 0 rows under the bar):

| model | repository | revision loaded (the snapshot's commit, as transformers reports it) | layer | start token on every input | one-token inputs, bare template (of 192) | one-token inputs, templates 1 to 7 (of 1344) | bare-template norm over the others (medians) |
|---|---|---|---|---|---|---|---|
| Qwen2.5-1.5B | `Qwen/Qwen2.5-1.5B-Instruct` | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` | 18 of 28 | no | 90 | 0 | 1.0828 |
| Qwen2.5-3B | `Qwen/Qwen2.5-3B-Instruct` | `aa8e72537993ba99e69dfaafa59ed015b17504d1` | 23 of 36 | no | 90 | 0 | 1.1760 |
| Llama-3.2-1B | `meta-llama/Llama-3.2-1B-Instruct` | `9213176726f574b556790deb65791e0c5aa438b6` | 10 of 16 | yes | 0 | 0 | 0.9421 |
| Llama-3.2-3B | `meta-llama/Llama-3.2-3B-Instruct` | `0cb88a4f764b7a12671c53f0838cd831a0843b95` | 18 of 28 | yes | 0 | 0 | 0.9396 |
| Phi-3.5-mini | `microsoft/Phi-3.5-mini-instruct` | `2fe192450127e6a83f7441aef6e3ca586c338b77` | 21 of 32 | no | 88 | 0 | 1.0385 |
| gemma-2-2b | `google/gemma-2-2b-it` | `299a8560bedf22ed1c72a8a11e7dce4a7f9f51f8` | 17 of 26 | yes | 0 | 0 | 1.8523 |
| gpt2 | `gpt2` | `607a30d783dfa663caf39e06633721c8d4cfcd7e` | 7 of 12 | no | 74 | 0 | 0.9235 |
| gpt2-large | `gpt2-large` | `32b71b12589c2f8d625668d2335a01cac3249519` | 23 of 36 | no | 74 | 0 | 0.9996 |
| pythia-410m | `EleutherAI/pythia-410m` | `9879c9b5f8bea9051dcb0e68dff21493d67e9d4f` | 15 of 24 | no | 68 | 0 | 0.9834 |
| Qwen2.5-0.5B | `Qwen/Qwen2.5-0.5B-Instruct` | `7ae557604adf67be50417f59c2c2f167def9a775` | 15 of 24 | no | 90 | 0 | 1.0908 |

The norm ratio is a ratio of medians over all 192 words and is not read alone. In no model were more
than 90 of the 192 bare inputs one token, so if the one-token inputs have the largest norms, the middle of
the 192 is an input of two or more tokens and the ratio does not show the size of the position-0 state.
Per-input norms were not saved. gemma-2-2b's 1.8523 is not the position-0 state: gemma puts a start token
before every input.

## how it was run

- **Checkout.** Commit `9e0f0661`, with LF line ends. Before the run the three locked files hashed to the
  plan's values and `../telepathy_reps.npz` to `ca7295cf...e614`. Neither output records the extractor's
  hash or the June file's; `checks_after_clean_run.json` holds both.
- **Machine.** Windows 11 (10.0.26300), one NVIDIA GeForce RTX 4070 Laptop GPU with 8 GB (driver 610.74).
  python 3.12.10, numpy 2.4.4, torch 2.5.1+cu121, transformers 4.57.3, tokenizers 0.22.2, safetensors 0.7.0,
  huggingface_hub 0.36.2, accelerate 1.13.0.
- **The commands**, from the repository root in Git Bash, with DIR set to this folder and the second command
  on one line, the same arguments in the same order:

  ```
  python papers/mind-instrument/telepathy-v1/extract_reps_clean.py --out papers/mind-instrument/telepathy-v1
  python papers/mind-instrument/telepathy-v1/run.py --reps papers/mind-instrument/telepathy-v1/reps_clean.npz --extract-meta papers/mind-instrument/telepathy-v1/extract_meta.json --prereg papers/mind-instrument/telepathy-v1/PREREG_telepathy_v1_clean_reps_2026_12_21.md --out papers/mind-instrument/telepathy-v1/receipt_clean_reps.json
  ```

  Started 2026-12-21 20:45:34 UTC, ended 21:00:02 UTC, both with exit code 0. The environment held
  `OPENBLAS_NUM_THREADS=1`, `PYTHONDONTWRITEBYTECODE=1` and `PYTHONIOENCODING=utf-8`. Each command ran as
  the child of a watchdog that read the machine's committed memory four times a second and its free disk
  every two seconds and would have stopped the command at a limit; it stopped nothing, passed no argument to
  either command and left their output as it was.
  Besides the scripts' own lines and the library's loading bars, the console showed one transformers
  notice, that `torch_dtype` is deprecated.
- **What differs from June's loop beyond the plan's own list.** `--trust-remote-code` was not passed, as
  the plan's command has it; June's loop passed `trust_remote_code=True`. The control rounds to 1.000000
  for every model all the same. The check made after the run finds Phi-3.5-mini's states differ from June's
  in the fourth decimal; whether that comes from this difference was not tested. Phi-3.5-mini in float16
  is about as large as the card's memory, and a test allocation made before the run, with no model loaded,
  showed that this driver lets an allocation run over into shared system memory, so that model may have
  been held partly there. Where it was held was not measured.
- **The models.** Nine came from this machine's cache; gemma-2-2b-it was downloaded the same day, before
  the run, and no state of it was computed before the run. The table above has the commit of each snapshot
  that was loaded; whether the hub was contacted for the cached models was not recorded.
- **Line ends.** The two JSON files were written on Windows and carry CRLF. They are committed byte for
  byte: the receipt's `meta_sha256` is the hash of `extract_meta.json` as written, and a conversion to LF
  would break it. `.gitattributes` pins both files.
- **Seen before the run.** The plan was sealed with no result of either study seen. As the plan foresaw,
  the runner had read the sealed study's receipt and RESULT. Of the later studies in this folder (the
  search, the told-nothing search, the vote plan) it had seen file names, the README's rows, the tests and
  commit titles, and had not read their receipts or RESULT files.
- **Checked before the run**, none of it part of the plan: the README's re-run of the sealed study on this
  machine gave `receipt.json` again apart from its timing and versions; `tests/test_telepathy_v1.py`
  passed; the README's check of the extractor on gpt2 alone (`--only gpt2`, written to a folder outside the
  repository and not committed) printed layer 7, a control cosine of 1.0, 74 one-token bare inputs and no
  start token; and a test allocation on the GPU beyond its free memory, with no model loaded, succeeded.
- **Checked after the run**, outside the plan and gating nothing (`checks_after_clean_run.py`,
  `checks_after_clean_run.json`): the differences above; the two array files against each other; every hash
  the receipt records against the file beside it; the plan's table read again from the receipt; and the two
  gate readings by another route: top-1 recomputed with June's own functions (`run_telepathy_v0.profiles` and
  `decode_acc`, `run_gavagai_v0.translate` with scipy's assignment solver), and within-kind on the same
  dictionaries with its last step written out in the check script. They gave 0.200004 and 0.318361 and
  differed from the receipt in 0 of the 90 ordered pairs. The same script finds that `run_telepathy_v0.py` in
  this checkout is the file whose hash June's own receipt records. Scoring the committed arrays again with the
  command under "re-running" gave the receipt again apart from its timing.

## what this does not show

- **Why the number rose.** The run measures that the reading is higher without the bare-word template and
  tests no account of it.
- **That the rise is more than the spread across pairs.** 0.0559 is the difference of two means over the
  same 80 pairs. The plan gates no difference and no null was drawn for it. Single pairs rose by as much as
  0.42 and fell by as much as 0.10, and 20 of the 80 fell. Words, frames and models were not resampled.
- **That 0.2000 belongs to the models and not to these seven frames.** The reading on the arrays without
  the bare-word template is 0.0559 above the reading on June's arrays, while every row stayed within a
  cosine of 0.988 of its June row. How far it would move under another choice of frames was not measured.
  The seven frames left are still one hand's choice, and another set could move it in either direction.
- **That June's revisions were these.** June recorded none. The cosine control says the stored rows are
  reproduced; it does not name what was loaded in June.
- **That the gate was tested against June's own null.** June compared its mean with the 95th percentile of
  100 single-pair null values. Here, as in the sealed study, the null is 1000 draws of the 80-pair mean and
  the bar is p < 0.01.
- **A way past the wall.** The label-free dictionary finds 0.2078 of the anchors. On the clean arrays the
  true dictionary decodes 0.8969 where the found one decodes 0.2000, and the consensus of ten was no better
  than the pairs. This plan gated neither reading.
- **Sentences, people, or models outside these ten.** Probes are single words in 8 hand-made categories and
  both models are read through the same seven sentence frames.
- **Independence of the 80 pairs.** They are ordered pairs among ten models. The null distributions re-draw
  the dictionary, not the models.
- **An outside rerun.** One run, on one machine, by the lab that wrote the plan.

## what it changes in the June documents

Nothing is edited. By the plan's HOLDS row: June's gate passes on arrays with no bare-word template, the
exposure the census listed did not make the June result, and the clean number, 0.2000, replaces 0.1441
wherever the result is quoted. `../FINDING_telepathy_v0_2026_06_10.md` and the documents that quote its number
still carry 0.1441; whether and when each gets a dated note is the lab's to decide, and this run writes
none. The RESULT of the sealed study reads June's arrays throughout; its counterparts on the clean arrays
are in `receipt_clean_reps.json` and under "reported, gating nothing" above, where each clean-array value
stands in front of the June's-arrays value in brackets.

## re-running

No model and no download for either command. The upper one repeats the checks made after the run and
rewrites `checks_after_clean_run.json` in place; it needs numpy, the repository's `styxx` package and, for
the recomputation with June's functions, scipy (1.17.1 on the run machine; without it that check is
recorded as skipped). The lower one scores the committed clean arrays again. On Windows the checkout has to
keep LF line ends (`git -c core.autocrlf=false`): the receipt's two code hashes are over the files' bytes.

```
python papers/mind-instrument/telepathy-v1/checks_after_clean_run.py
python papers/mind-instrument/telepathy-v1/run.py --reps papers/mind-instrument/telepathy-v1/reps_clean.npz \
    --extract-meta papers/mind-instrument/telepathy-v1/extract_meta.json \
    --prereg papers/mind-instrument/telepathy-v1/PREREG_telepathy_v1_clean_reps_2026_12_21.md \
    --out /tmp/receipt_clean_again.json
```

`run.py` refuses to write over a file that exists, and says so only at the end of the run, so `--out` names
a path that does not exist yet. Extracting again needs torch, transformers and the ten models, and another
DIR: the extractor overwrites `reps_clean.npz` and `extract_meta.json` wherever it is pointed.
