# RESULT: rows back (telepathy v1, the tenth plan). With every other row clean, June's values in the position-0 rows are enough to undo at least half of the difference between 0.1441 and 0.2000 (share 0.998), and June's values in all the other rows together are not (share 0.093); the two shares sum to 1.091

Fathom Lab, 2026-12-22. Scored against `PREREG_telepathy_v1_rows_back_2026_12_22.md`, frozen at commit
`97f3e387` and sealed at `73752f59`, both pushed before the run (line 14 of `prereg-ci.seals.jsonl` since this
branch was joined with the lab's other telepathy branch; "how it was run" says why it is not 13). Receipt:
`receipt_rows_back.json`, committed as the runner wrote it (`e716b132`), as the plan requires whatever it
says, before this file was written. One run of the plan's command, without flags, unmodified: 38 seconds, with
numpy held to one thread. No model was run and nothing was downloaded; every number here is a reading of two
committed array files. One lab, one machine. The plan, the code, the run and this write-up were made by one AI
agent working for the lab. Other agents of the lab reviewed the plan, the code and the tests before the seal,
and some of the tests were added at their proposal; others read this text against the receipt and the plan
before it was committed. Outside reruns: 0.

The plan was sealed at the level "results seen": both sets of arrays had been scored before it was written,
and its author had read both results pair by pair. What had not been scored by anyone before the seal was
pushed is a mixture of the two sets, and that is all this run scores.

Names used below. June's arrays are `../telepathy_reps.npz`, the mean of 8 templates per word. The clean
arrays are `reps_clean.npz`, the same extraction with the bare-word template left out of each mean. The rise
is the difference between the two under v0's label-free reader: top-1 0.1441 on June's arrays and 0.2000 on
the clean ones, over the 80 cross-family ordered pairs of the ten models. A position-0 row is a row whose
bare-word input is one token alone for that model's tokenizer, so that the state the clean average leaves out
was read at position 0: 574 of the 1920 rows, all of them in the seven models whose tokenizer puts no start
token before the text. The other rows are the 1346 others: every row of Llama-3.2-1B, Llama-3.2-3B and
gemma-2-2b, and the rows of the seven other models whose bare word is two tokens or more. A mixed set takes
June's row for some rows and the clean row for the rest; rows are copied and none is computed. H(X) is the
number of right decodings of a set X among the 7680 (80 pairs times 96 probe words), and its share is
(H(clean) - H(X)) / (H(clean) - H(june)): 0 for a set that reads as the clean one, 1 for a set that reads as
June's.

## verdict: `ONLY_POSITION0_ROWS_BACK__undoes_at_least_half`

Computed by `styxx.prereg_ci.rescore` from the sealed table, not chosen. The five gates read: `G_control`
true, `G_position0_half` true, `G_position0_settled` true, `G_others_half` false, `G_others_settled` true.
Neither the INVALID row nor a NOT_SETTLED row applies: the control held, and each of the two gated shares lies
on one side of one half in at least 0.975 of the draws of both kinds.

The sentence this row licenses, with the two gated shares and their sum beside it as the plan requires: with
every other row clean, June's values in the position-0 rows are enough to undo at least half of the difference
between 0.1441 and 0.2000 (share 0.998), and June's values in all the other rows together are not (share
0.093); the two shares sum to 1.091.

| question | reading | value | against |
|---|---|---|---|
| do the two known sets give their receipts back? | ordered pairs equal to the receipt's: June's set, the clean set | **90 and 90** of 90 | all 90; `result.control.ok` is 1 |
| June's values back in the position-0 rows alone: is at least half of the rise undone? | share of `position0_rows_back`, in whole hits | **0.998** | 0.5 |
| is that share on its side of one half in both draws? | the smaller of its two sides (probe words 1.0000, pairs of models 1.0000) | **1.0000** | 0.975 |
| June's values back in all the other rows: is at least half of the rise undone? | share of `other_rows_back`, in whole hits | **0.093** | 0.5 |
| is that share on its side of one half in both draws? | the smaller of its two sides (probe words 1.0000, pairs of models 0.9995) | **0.9995** | 0.975 |

A side is the fraction of 10000 draws with replacement that fall on the same side of that draw's midpoint as
the share itself. One kind of draw is of the 96 probe words (seed 20261221); the other is of the 40 pairs of
models, the two directions of a pair drawn together (seed 20261222). The dictionaries are held as found in
both. No draw of either kind was without a rise (`draws_with_no_rise` is 0 and 0).

What this row does not license, in the plan's words. It does not license "all of the rise". It does not
license an account of what in the position-0 state lowers the reading. It does not license "position 0 is what
matters about those rows": they are also a particular list of short words, nearly one list in the seven
models, and no other list of words was put back. It does not license a sentence about the four pairs between
Llama and gemma, which read as the clean set in `position0_rows_back` by construction. No row licenses a
sentence about where the rise is or about which rows or which words carry it, and none licenses a statement
about the models: no model is run here. The clean run's verdict and the number 0.2000 are not changed.

## the author's prior, scored

The plan named this row as the expected one, with about one chance in three of a NOT_SETTLED row. It expected
the share of the position-0 rows between 0.6 and 0.95; the share is 0.998, above that range. It expected the
share of the other rows between 0.05 and 0.3; the share is 0.093, inside it. It expected the two not to add to
exactly one; they sum to 1.091.

Two guesses were written down and not scored: that the position-0 rows among the anchors, back alone, undo
more than those among the probes, and that the start-token models' rows undo most of what the other rows undo.
They stay unscored. The shares of the four sets that split the two gated sets are, reported, not gated, under
the verdict `ONLY_POSITION0_ROWS_BACK__undoes_at_least_half`: 0.984 for the position-0 rows among the anchors,
0.089 for those among the probes, 0.009 for the start-token models' rows and 0.273 for the later-position
rows. The plan says that the two sets that split the rows of a gated set need not add up to it, and this
RESULT reads nothing into how the four compare.

## the control

`result.control.ok` is 1. The runner scored June's set and the clean set through its own path before it built
any other set, and each gave its receipt back: all 90 ordered pairs equal the receipt's on top-1, top-5, kind,
within-kind and dictionary accuracy (`receipt.json` for June's arrays, `receipt_clean_reps.json` for the clean
ones), and the means are 0.144141 and 0.200004 for top-1 and 0.268621 and 0.318361 for within-kind, as the two
receipts have them (control item 1). The two array files are the files those receipts name by sha256. The row
lists fit the extraction's record: the counts equal `extract_meta.json`'s, no start-token model has a
position-0 row, and the start-token models are the three `run.py` names. Every locked file was the bytes the
plan lists. In every set the per-word hits the draws use give each pair's top-1 back. In the six mixed sets,
each of the 78 ordered pairs whose two models were both left whole read exactly as in the known set those
models belong to (0 differ). The set that changes probe rows only kept the clean set's dictionary accuracy in
all 90 ordered pairs.

## reported, gating nothing

Every number in this section is reported, not gated, under the verdict
`ONLY_POSITION0_ROWS_BACK__undoes_at_least_half`. None of it is a finding of this run, none of it shows where
the rise sits, and none of it stands in for the verdict or for a sentence the row does not license. The plan
lists all of it as reported in full and gating nothing; each table below carries the same words.

**The eight sets**, reported, not gated, under the verdict `ONLY_POSITION0_ROWS_BACK__undoes_at_least_half`.
Top-1, within-kind, top-5 and kind are means over the 80 cross-family ordered pairs, each pair's value rounded
to four decimals before the mean, as `run.py` takes them; dictionary accuracy is the mean over the same pairs.
The two known sets have shares 0 and 1 by definition.

| set | June's rows | right decodings of 7680 | top-1 | share | within-kind | top-5 | kind | dictionary accuracy |
|---|---|---|---|---|---|---|---|---|
| `clean` | none | 1536 | 0.2000 | 0 | 0.3184 | 0.4783 | 0.5486 | 0.2078 |
| `june` | all | 1107 | 0.1441 | 1 | 0.2686 | 0.3867 | 0.4617 | 0.1661 |
| `position0_rows_back` | the position-0 rows (574) | 1108 | 0.1443 | 0.998 | 0.2681 | 0.3870 | 0.4676 | 0.1682 |
| `other_rows_back` | every other row (1346) | 1496 | 0.1948 | 0.093 | 0.3228 | 0.4775 | 0.5421 | 0.2016 |
| `position0_anchor_rows_back` | the position-0 rows among the anchors (309) | 1114 | 0.1451 | 0.984 | 0.2637 | 0.3866 | 0.4754 | 0.1682 |
| `position0_probe_rows_back` | the position-0 rows among the probes (265) | 1498 | 0.1951 | 0.089 | 0.3130 | 0.4686 | 0.5419 | 0.2078 |
| `start_token_model_rows_back` | every row of the three start-token models (576) | 1532 | 0.1995 | 0.009 | 0.3227 | 0.4849 | 0.5482 | 0.2065 |
| `later_position_rows_back` | the other rows of the seven other models (770) | 1419 | 0.1848 | 0.273 | 0.3137 | 0.4686 | 0.5318 | 0.2000 |

**The two draws.** With the words reported, not gated, under the verdict
`ONLY_POSITION0_ROWS_BACK__undoes_at_least_half`: the rise itself, as top-1, at the 2.5th, 50th and 97.5th
percentile of the draws is 0.0417, 0.0559 and 0.0703 over the probe words and 0.0301, 0.0552 and 0.0837 over
the pairs of models, and the table gives, for each mixed set, the number of the 10000 draws in which the set
was at or below that draw's midpoint and the same three percentiles of its share. For a set that is not gated
the count is given as a count and is not called settled. An end of a share's interval above 1 is a draw in
which that set reads below June's, and an end below 0 a draw in which it reads above the clean set.

| set | share | draws at or below the midpoint, of 10000: probe words | pairs of models | share over probe words, 2.5 / 50 / 97.5 | share over pairs of models, 2.5 / 50 / 97.5 |
|---|---|---|---|---|---|
| `position0_rows_back` (gated) | 0.998 | 10000 | 10000 | 0.848 / 0.998 / 1.188 | 0.798 / 0.998 / 1.326 |
| `other_rows_back` (gated) | 0.093 | 0 | 5 | -0.113 / 0.093 / 0.249 | -0.306 / 0.092 / 0.336 |
| `position0_anchor_rows_back` | 0.984 | 10000 | 10000 | 0.828 / 0.984 / 1.177 | 0.788 / 0.984 / 1.320 |
| `position0_probe_rows_back` | 0.089 | 0 | 2 | 0.018 / 0.088 / 0.165 | 0.026 / 0.088 / 0.178 |
| `start_token_model_rows_back` | 0.009 | 0 | 1 | -0.138 / 0.008 / 0.127 | -0.259 / 0.005 / 0.243 |
| `later_position_rows_back` | 0.273 | 21 | 349 | 0.103 / 0.275 / 0.427 | -0.010 / 0.272 / 0.519 |

**By start-token class**, reported, not gated, under the verdict
`ONLY_POSITION0_ROWS_BACK__undoes_at_least_half`: top-1 over the cross-family ordered pairs whose two models
both put a start token before the text (4 pairs, the ones between Llama and gemma), one of whose models does
(42 pairs), and neither of whose models does (34 pairs); and over the 10 same-family ordered pairs, which are
in no share. In `position0_rows_back` the three start-token models are clean in every row and in
`other_rows_back` they are June's in every row, so the leftmost column of numbers of those two sets is the
clean set's and June's by construction.

| set | both models (4 pairs) | one model (42) | neither (34) | same family (10) |
|---|---|---|---|---|
| `clean` | 0.5104 | 0.2121 | 0.1486 | 0.4458 |
| `june` | 0.4531 | 0.1439 | 0.1081 | 0.4625 |
| `position0_rows_back` | 0.5104 | 0.1478 | 0.0968 | 0.4219 |
| `other_rows_back` | 0.4531 | 0.2103 | 0.1452 | 0.4802 |
| `position0_anchor_rows_back` | 0.5104 | 0.1493 | 0.0968 | 0.4073 |
| `position0_probe_rows_back` | 0.5104 | 0.2078 | 0.1422 | 0.4323 |
| `start_token_model_rows_back` | 0.4531 | 0.2165 | 0.1486 | 0.4479 |
| `later_position_rows_back` | 0.5104 | 0.1858 | 0.1452 | 0.4781 |

**Pair by pair against the clean set**, reported, not gated, under the verdict
`ONLY_POSITION0_ROWS_BACK__undoes_at_least_half`: of the 80 cross-family ordered pairs, how many read lower,
higher and the same as in the clean set, and the largest move each way in top-1. The counts are not tested:
the two directions of a pair of models are not two independent pairs.

| set | pairs that fell | rose | stayed | largest fall | largest rise |
|---|---|---|---|---|---|
| `position0_rows_back` | 58 | 14 | 8 | 0.3646 | 0.0938 |
| `other_rows_back` | 42 | 32 | 6 | 0.1562 | 0.1562 |
| `position0_anchor_rows_back` | 56 | 16 | 8 | 0.3854 | 0.0938 |
| `position0_probe_rows_back` | 32 | 17 | 31 | 0.0938 | 0.0312 |
| `start_token_model_rows_back` | 19 | 24 | 37 | 0.1667 | 0.1146 |
| `later_position_rows_back` | 46 | 21 | 13 | 0.1875 | 0.1562 |
| `june` | 57 | 20 | 3 | 0.4167 | 0.1042 |

**One family or one model left out.** With the words reported, not gated, under the verdict
`ONLY_POSITION0_ROWS_BACK__undoes_at_least_half`: when the two gated shares are taken again over the ordered
pairs that remain, leaving a family out puts the share of the position-0 rows between 0.804 and 1.209 and the
share of the other rows between 0.007 and 0.209, and leaving a model out puts them between 0.884 and 1.116 and
between 0.007 and 0.199. A share above 1 here is a set that reads below June's on the pairs that remain.

| left out | ordered pairs that remain | clean hits | June's hits | share, `position0_rows_back` | share, `other_rows_back` |
|---|---|---|---|---|---|
| family gemma | 62 | 1016 | 711 | 1.030 | 0.007 |
| family gpt2 | 48 | 1120 | 833 | 0.986 | 0.209 |
| family llama | 48 | 809 | 575 | 1.209 | 0.115 |
| family phi | 62 | 1295 | 948 | 0.968 | 0.012 |
| family pythia | 62 | 1134 | 826 | 0.997 | 0.091 |
| family qwen | 38 | 770 | 535 | 0.804 | 0.166 |
| model Llama-3.2-1B | 64 | 1095 | 811 | 1.014 | 0.067 |
| model Llama-3.2-3B | 64 | 1250 | 871 | 1.116 | 0.127 |
| model Phi-3.5-mini | 62 | 1295 | 948 | 0.968 | 0.012 |
| model Qwen2.5-0.5B | 66 | 1308 | 970 | 1.012 | 0.036 |
| model Qwen2.5-1.5B | 66 | 1253 | 936 | 0.997 | 0.063 |
| model Qwen2.5-3B | 66 | 1281 | 843 | 0.884 | 0.199 |
| model gemma-2-2b | 62 | 1016 | 711 | 1.030 | 0.007 |
| model gpt2 | 64 | 1369 | 965 | 0.965 | 0.153 |
| model gpt2-large | 64 | 1287 | 975 | 1.029 | 0.122 |
| model pythia-410m | 62 | 1134 | 826 | 0.997 | 0.091 |

**By the kind of row the sent word has**, reported, not gated, under the verdict
`ONLY_POSITION0_ROWS_BACK__undoes_at_least_half`: top-1 over the decodings in which the sent word's row is a
position-0 row in neither model, in the sender only, in the receiver only, and in both (n is the number of
decodings). The table compares different words in different pairs and cannot place a fall.

| set | neither | sender only | receiver only | both |
|---|---|---|---|---|
| `clean` | 0.2047 (n 4504) | 0.2141 (n 1107) | 0.1915 (n 1107) | 0.1715 (n 962) |
| `june` | 0.1601 (n 4504) | 0.1373 (n 1107) | 0.1165 (n 1107) | 0.1091 (n 962) |
| `position0_rows_back` | 0.1659 (n 4504) | 0.1192 (n 1107) | 0.1084 (n 1107) | 0.1133 (n 962) |
| `other_rows_back` | 0.1945 (n 4504) | 0.2267 (n 1107) | 0.1816 (n 1107) | 0.1746 (n 962) |
| `position0_anchor_rows_back` | 0.1619 (n 4504) | 0.1274 (n 1107) | 0.1283 (n 1107) | 0.1060 (n 962) |
| `position0_probe_rows_back` | 0.2043 (n 4504) | 0.2069 (n 1107) | 0.1834 (n 1107) | 0.1518 (n 962) |
| `start_token_model_rows_back` | 0.2016 (n 4504) | 0.2150 (n 1107) | 0.1996 (n 1107) | 0.1715 (n 962) |
| `later_position_rows_back` | 0.1892 (n 4504) | 0.1969 (n 1107) | 0.1635 (n 1107) | 0.1746 (n 962) |

The receipt also holds the hits of every probe word and of every ordered pair in every set, from which both
draws can be made again, and all 90 pair rows of every set.

## how it was run

- **Checkout.** Commit `7457bb49`, the tip of this branch after the plan (`97f3e387`), its seal (`73752f59`)
  and the rebuilt ledger, with LF line ends. That tip was on the lab's remote before the run began. The runner
  checked every locked file against the plan's list before it scored anything, and the receipt records the
  hashes.
- **Machine.** Windows 11 (10.0.26300), python 3.12.10, numpy 2.4.4, with numpy held to one thread
  (`OPENBLAS_NUM_THREADS=1`). The runner loads no model and no tokenizer, and its code uses no GPU and no
  network.
- **The command**, from the repository root in Git Bash:

  ```
  python papers/mind-instrument/telepathy-v1/run_rows_back.py
  ```

  Started 2026-12-22 03:27:08 UTC, ended 03:27:50 UTC, exit code 0; the runner records 38.4 seconds. The
  environment held `OPENBLAS_NUM_THREADS=1`, `PYTHONDONTWRITEBYTECODE=1` and `PYTHONIOENCODING=utf-8`. The
  command ran as the child of a watchdog that read the machine's committed memory and free disk and would have
  stopped it at a limit; it stopped nothing and passed no argument. Nothing was written to the error stream.
- **The receipt** was written with LF line ends and is committed byte for byte (`e716b132`; sha256
  `5c9c74de38e57edb124b4ab805da299551ed8ea131b4927e599baa3370c30372`), before this RESULT was written.
  `.gitattributes` pins it.
- **The seal line's number, and the plan's.** The seal line was appended as line 13 (`73752f59`), and the
  README called this plan the ninth. Shortly before, the lab's other telepathy branch had sealed another plan
  of this folder (`PREREG_telepathy_v1_contact_2026_12_22.md`, the contact plan) under the same number; this
  branch had last been brought up to date with that one before then. When that branch was joined to this one
  (`000fc0a0`), the contact plan kept line 13 and the name ninth; this plan's line was renumbered 14, with
  every other field of the line unchanged, and the README calls it the tenth. No sealed plan, receipt or
  locked file changed in the join, and the lab's `prereg_ci check`, run on the joined branch before this file
  was committed, read this run against line 14 and passed. The contact plan and its result were fetched after
  this run's receipt was committed; before the run the author had seen that the other branch had moved, and
  nothing of what it held.
- **Seen before the run.** The plan's section on what had been seen says it in full. In short: both known
  results and what `rows_back_before_the_seal.txt` records of them; the plan's table on made-up arrays
  (`rows_back_rule_on_made_up_worlds.txt`); and, of two other plans of this folder that were run while this
  one was being written, the commit titles, three readings the author was told and the README's rows. No
  mixture of the two array files had been scored by the author or by a reviewing agent: the agents' briefs
  forbade it, and the commands they ran were read afterwards.
- **Checked before the run**, none of it part of the plan: the runner with `--prefreeze` gave both receipts
  back and wrote nothing; with `--smoke`, on made-up arrays, it wrote a smoke receipt that the table read as
  `INVALID__smoke`, as it must, and that file was deleted and not committed; the tests in
  `tests/test_telepathy_v1_rows_back.py` passed; and the lab's `prereg_ci check` passed on the three commits
  of the plan.
- **Checked after the run**, outside the plan and gating nothing (`checks_after_rows_back_run.py`,
  `checks_after_rows_back_run.json`). (1) The gated numbers again from the receipt's own hit tables, by code
  that shares nothing with the runner but numpy's generator call: whole hits, the two shares, both draws and
  the side of each share; no difference. (2) The two gated sets built again from the two array files by
  another route (one row mask per model and `numpy.where`, where the runner copies rows by index) and read
  with the sealed study's own functions; they agree with the receipt pair by pair. (3) The verdict again from
  the plan's table, and the hashes the receipt names; they agree, and no locked file differed. (4) Added after
  the receipt had been read, as a description and not a check: each gated set beside the known set it reads
  nearest to, pair by pair and word by word; the bullet "a share is a net" below quotes it. Scoring the
  committed arrays again with the middle command under "re-running" gave the receipt again apart from its
  timing. With the receipt committed, the test that reads it against the plan's table and makes its control
  again runs and passes.

## what this does not show

- **Why.** The run reads arrays. A mixed set is a set no extraction produced: rows averaged over 8 templates
  stand beside rows averaged over 7. A fall in a mixed set shows that those rows, as June had them, are enough
  to lower the reading. It does not show what in them does it.
- **Position 0 against these words.** The position-0 rows are particular words, nearly one list of short words
  in the seven models. The same words' rows in the three start-token models are other rows. No other list of
  words was put back, so the run cannot tell "position 0" from "these words".
- **A row list does not fix what a model does.** Models that share one list of position-0 rows did not move
  alike between the two known sets: over their cross-family pairs the three Qwens moved by +0.083, -0.007 and
  +0.068 (the plan's figures, from before the run).
- **Where the rise is.** The reader centres every row of a model on the mean of its 96 anchor rows and finds
  each dictionary from the anchors alone. One changed anchor row moves the reading of every word of that
  model, and a changed probe row enters the choice among 96 for every other word. No number here places the
  rise in rows or in words.
- **A share is a net.** Worked out from the receipt's hit tables after the receipt had been read
  (`checks_after_rows_back_run.json`, part 4), and reported, not gated, under the verdict
  `ONLY_POSITION0_ROWS_BACK__undoes_at_least_half`: of the 80 cross-family ordered pairs, 9 have June's number
  of right decodings in the set with the position-0 rows back, 35 have fewer and 36 have more, and the
  differences come to 265 decodings in all and net to 1; the set with the other rows back stands to the clean
  set in the same way, with 6 pairs the same, 42 with fewer and 32 with more, 334 decodings of difference in
  all and a net of -40. Also reported, not gated, under the verdict
  `ONLY_POSITION0_ROWS_BACK__undoes_at_least_half`, and worked out after the receipt had been read: each gated
  share is what is left when moves in both directions cancel, and in most of the 80 pairs (71 and 74) a gated
  set does not have the number of right decodings that the known set nearest it has.
- **The two shares are not parts of one whole.** They sum to 1.091. What lies beyond 1 is reported and not
  interpreted.
- **Not "all of the rise".** The verdict is about one half. The intervals of the position-0 share, which are
  reported, not gated, under the verdict `ONLY_POSITION0_ROWS_BACK__undoes_at_least_half`, run from 0.848 to
  1.188 over the probe words and from 0.798 to 1.326 over the pairs of models; an end above 1 is a draw in
  which that set reads below June's.
- **The other rows are not one kind.** In `other_rows_back` the three start-token models are June's in every
  row: each of the 42 ordered pairs between one of them and another model has one whole side changed there,
  and the four cross-family ordered pairs among them read exactly as in June's set. The position-0 rows are
  the tokenizer's, so the same set also holds two rows of Qwen2.5-3B that sit with the position-0 group in the
  arrays, and the 23 rows of gemma-2-2b whose removed states lie within cosine 0.99 of one direction although
  every input of that model starts with a start token.
- **The rise that is shared out was never tested against a null** (the clean RESULT says so). With one model
  left out it runs from 0.046 to 0.069, and 5 of the 40 pairs of models hold half of it.
- **"On its side in both draws" is not a statement about other words or other models.** The draws are of 96
  probe words and of 40 pairs of models, with the dictionaries held as found; pairs share models, so the draw
  over pairs is not a draw of models. A share can pass both and still turn on a few pairs, which is why the
  shares with a family or a model left out are reported.
- **Scale.** Rows are mixed as stored, as averages. The reader cannot see a scale that is the same for a whole
  model, so June's file times 8/7 would give the same 0.1441 and other mixtures. Every share is a share at the
  stored scale.
- **One reader, one reading.** v0's label-free dictionary and top-1 over the cross-family pairs. The ten
  same-family ordered pairs read 0.4625 on June's arrays and 0.4458 on the clean ones, a fall, and are in no
  share. The other readers of this folder are not scored. Within-kind is reported and not gated.
- **One stream of hidden orders.** Every dictionary is found from one fixed stream (`run.V0_SEED`). A share is
  a share under that stream.
- **Phi-3.5-mini.** For that model a June row beside a clean row also carries a fourth-decimal difference
  between the two extractions. Its effect on a mixed set was not measured.
- **One battery, one lab, one author.** 192 words, eight templates, ten models of six families, one layer
  rule. The plan, the code, the run and this text come from one agent; the reviews before the seal and the
  checks of this text were made by other agents of the same lab. Outside reruns: 0.

## what it changes in the other documents

Nothing is edited. No row of this plan changes the clean run's verdict or the number 0.2000. The clean RESULT
reports the difference between 0.1441 and 0.2000 and does not explain it; this run adds the one sentence its
row licenses and no explanation. The clean RESULT's sentence that the removed vectors fit the erratum's
account of the state read at position 0 stays what it is, a description of the arrays.

## re-running

No model and no download: numpy and the repository's `styxx` package. On the run machine the upper two
commands took under a minute each and the tests a minute or two. On Windows the checkout has to keep LF line
ends (`git -c core.autocrlf=false`): the plan locks its files by the sha256 of their bytes. The upper command
repeats the checks made after the run and rewrites `checks_after_rows_back_run.json` in place. The middle one
scores the committed arrays again; `--out` has to name a file that does not exist yet, and without it the
runner refuses to start, because the receipt exists. The lowest runs the tests, the receipt test among them.

```
python papers/mind-instrument/telepathy-v1/checks_after_rows_back_run.py
python papers/mind-instrument/telepathy-v1/run_rows_back.py --out /tmp/receipt_rows_back_again.json
python -m pytest tests/test_telepathy_v1_rows_back.py -q
```
