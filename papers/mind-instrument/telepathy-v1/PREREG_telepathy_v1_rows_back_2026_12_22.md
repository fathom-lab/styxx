# PREREG: rows back. Which of June's rows, put back alone, are enough to undo at least half of the rise from June's arrays to the clean ones?

status: frozen 2026-12-22 (UTC), after the clean re-extraction ran and its receipt was read
(`RESULT_telepathy_v1_clean_reps_2026_12_21.md`). The two sets of arrays this plan mixes are committed and
each has been scored. No mixture of them has been scored. The run needs numpy and this checkout's styxx
package (for the plan's table): no model, no tokenizer, no download.

One lab. Written by an AI agent working for the lab. Outside reruns: 0.

## why

On June's arrays v0's label-free channel reads top-1 0.1441 across the 80 cross-family ordered pairs. On the
clean arrays, which leave the bare-word template out of every row's average, it reads 0.2000. The clean
run's RESULT reports that difference and does not explain it. What it could say from the arrays alone
(`checks_after_clean_run.json`) is this: in each of the seven models whose tokenizer puts no start token
before the text, a group of 68 to 92 of the 192 removed states lies within cosine 0.99 of one of them, and
in six of the seven the group is as large as the extractor's count of one-token inputs. Which rows those
are was matched to the tokenizers for this plan and not before (see below). That fits the erratum's
account of the state read at position 0 (`papers/real-convergence/ERRATUM_real_convergence_2026_11_10.md`:
measured as a very large activation in Qwen2.5 and Phi-3.5, not measured in GPT-2 and Pythia), the exposure
the census listed (`papers/mind-instrument/CENSUS_start_token_exposure_2026_11_10.md`). Whether those rows
are what moved the number was not tested. The four ordered pairs between Llama and gemma have no such row
on either side, and their mean rose too (0.4531 to 0.5104; three of the four rose and one fell). The clean
RESULT does not treat those four as a clean comparison, because gemma's removed states also lie near one
direction, and four pairs decide nothing.

This plan tests one thing, by arithmetic on the two committed files. A row of June's arrays is seven eighths
of the same clean row plus one eighth of the bare-word state: 8 times the June row minus 7 times the clean
row is a unit vector, to within float32 rounding in nine of the ten models and to within 0.0009 in
Phi-3.5-mini, whose two extractions also differ in the fourth decimal (the clean RESULT). So June's rows
can be put back for some rows only, and the same reading taken again. Putting a June row back does two
things to that row: the bare-word state comes in at one eighth, and one eighth of the row's own average
goes out.

What such a run can say is narrow. It can say whether June's values in a set of rows are enough, with
every other row clean, to undo at least half of the rise. It cannot say where in the arrays the rise is;
the section on limits says why.

## the sets of arrays

Each array has 192 rows, one per word. Rows 0 to 95 are the anchors: a sent word is described by its
distances to them. Rows 96 to 191 are the probes, the words that are sent. v0's dictionary between two
models is found without labels, from the anchors' distances alone
(`../PREREG_telepathy_v0_2026_06_10.md`). Top-1 is the share of the 96 probe words decoded as themselves.
Kind is a probe word's group of twelve; within-kind is top-1 among the twelve words of its group.

Every set is a choice, row by row and model by model, between June's row
(`../telepathy_reps.npz`, the mean of 8 templates) and the clean row (`reps_clean.npz`, the mean of 7).
Rows are copied. No row is computed.

A **position-0 row** is a row whose bare-word input is one token alone for that model's tokenizer. For
such a row the state the clean average leaves out was read at position 0. A model whose tokenizer puts a
start token before the text has no position-0 row.

| set | June's rows | the clean rows |
|---|---|---|
| `clean` | none | all (the arrays `receipt_clean_reps.json` scored) |
| `june` | all (the arrays `receipt.json` scored, under `PREREG_telepathy_v1_2026_12_21.md`) | none |
| `position0_rows_back` | the position-0 rows | every other row |
| `other_rows_back` | every other row | the position-0 rows |
| `position0_anchor_rows_back` | the position-0 rows among the 96 anchors | every other row |
| `position0_probe_rows_back` | the position-0 rows among the 96 probes | every other row |
| `start_token_model_rows_back` | every row of Llama-3.2-1B, Llama-3.2-3B and gemma-2-2b | every row of the seven other models |
| `later_position_rows_back` | the rows of the seven other models that are not position-0 rows | every other row |

`clean` and `june` are the two known sets. The other six are mixed sets. `position0_rows_back` and
`other_rows_back` are complementary: every row is June's in exactly one of them. They are
the two sets the decision reads. The next two split the rows of the one, the last two split the rows of
the other, and those four gate nothing.

## which rows are position-0 rows

The tokenizers say. `build_one_token_masks.py` was run once, before this plan was sealed, with the hub
switched off and the ten tokenizers read from the local cache at the revisions `extract_meta.json` records.
It tokenizes each of the 192 bare words as `extract_reps_clean.py` tokenizes its inputs and writes
`one_token_masks.json`. It refuses to write unless its counts equal the counts the extraction recorded for
every model, and they do:

| model | position-0 rows | of them anchors | the tokenizer puts a start token first |
|---|---|---|---|
| Qwen2.5-1.5B | 90 | 50 | no |
| Qwen2.5-3B | 90 | 50 | no |
| Llama-3.2-1B | 0 | 0 | yes |
| Llama-3.2-3B | 0 | 0 | yes |
| Phi-3.5-mini | 88 | 49 | no |
| gemma-2-2b | 0 | 0 | yes |
| gpt2 | 74 | 36 | no |
| gpt2-large | 74 | 36 | no |
| pythia-410m | 68 | 38 | no |
| Qwen2.5-0.5B | 90 | 50 | no |

574 of the 1920 rows are position-0 rows (0.30). Of the 1346 others (0.70), 576 are the rows of the three
start-token models and 770 are rows of the seven other models whose bare word is two tokens or more. The
three Qwen models share one list and the two GPT-2 models share one list. Between families the lists
overlap in 58 to 68 rows.

The position-0 rows are also particular words. The four distinct lists have 52 rows in common and cover
116 rows between them, and they are not spread evenly over the battery: of the fifth block of twelve
anchors 11 or 12 are position-0 rows in every list, and of the eighth block 1 (4 in Phi's); of the twelve
"building" probes 9 to 11 are, and of the twelve "sport" probes 0 to 5.

The lists were compared with the groups the arrays show (`checks_after_clean_run.json`, the rows whose
removed state lies within cosine 0.99 of the commonest one). In six of the seven models the list and the
group are the same rows. In Qwen2.5-3B the group has two rows more, rows 40 and 53, whose bare words are
two tokens in that tokenizer. This plan goes by the tokenizer, so those two rows count as other rows.
gemma-2-2b also shows a group (23 rows by cosine 0.99) although every one of its inputs starts with a start
token; those are other rows too, in a start-token model.

The same rows go by three names in the files: `one_token_rows` in `one_token_masks.json`; counted as
`one_token_inputs_bare_template` in `extract_meta.json`; and counted again, model by model, as
`result.rows.position0_rows` in the receipt, which holds no list of rows.

## the readings

Each set is scored as `run.py` scores arrays: v0's label-free dictionary for each ordered pair
(`run.v0_dictionaries`), then `telepathy_lib.read_scores`. Pair values are rounded to four decimals and
averaged over the 80 cross-family ordered pairs, as `run.py` does. Each reading is a fixed function of the
arrays. No null is drawn: the two known sets were tested against their nulls by the two receipts, and this
run asks only what putting rows back does to the difference between them.

Write H(X) for the whole hits of set X: of the 7680 decodings (80 cross-family ordered pairs times 96 probe
words), the number that were right. H(june) = 1107 and H(clean) = 1536, a rise of 429 hits
(`rows_back_before_the_seal.txt`). As `run.py` takes it, with each pair's value rounded before the mean,
top-1 is 0.144141 and 0.200004 by the two receipts; from whole hits it is 0.144141 and 0.200000.

    share(X) = (H(clean) - H(X)) / (H(clean) - H(june))

share(X) is the part of the rise that is gone when June's rows are back in the rows of X. It is 0 for a
set with the clean set's hits and 1 for a set with June's. It can fall below 0 or go above 1.
share(X) >= 0.5 says the same as H(X) <= 1321: X is at or below the midpoint of the two known sets. Shares
are taken in whole hits so that a share and the draws below are one statistic. A share worked out from the
rounded readings can differ from it in the third decimal.

**Two draws.** Whether a share is on one side of one half is asked of two draws with replacement, each of
10000 draws, each counted in whole hits with the dictionaries as found:

- the 96 probe words, seed 20261221. One draw of words serves every pair and every set.
- the 40 pairs of models, seed 20261222: the 80 cross-family ordered pairs without their direction, the
  two directions of a pair drawn together. One draw of pairs serves every set, with all 96 probe words.

For a set X and one of the two draws, f(X) is the fraction of draws in which X's hits are at most the mean
of the clean set's and June's hits in that draw (that draw's own midpoint; a tie counts as at the
midpoint), and

    side(X) = f(X) where share(X) >= 0.5, and 1 - f(X) where share(X) < 0.5

side(X) is the fraction of draws that fall on the side of one half where share(X) itself is. A share is
**settled** when side(X) is at least 0.975 under both draws. The table reads the smaller of the two sides.

Neither draw finds a dictionary again, and anchors and templates are not resampled. Pairs of models share
models, so the draw over pairs is not a draw of models and says nothing about other models. An earlier
draft of this plan drew the probe words only. The draw over pairs was added before the seal, on a
reviewing agent's finding that the known rise spreads more widely over pairs than over words; both spreads
had been seen by then (`rows_back_before_the_seal.txt`), and requiring both makes each of the four rows
that give an answer harder to reach, the author's expected row included: a result can only move from one
of them to a NOT_SETTLED row, or from the NOT_SETTLED row of one share to `NOT_SETTLED__neither_share`.

For each draw the receipt also counts the draws in which June's hits are not below the clean set's
(`draws_with_no_rise`). If a count is above zero the RESULT says so beside every number of that draw.

**How far from one half a share has to lie.** By the two known sets the rise is 7.68 standard errors over
the probe words and 4.02 over the pairs of models, and a set that reads as either known set lies as many
standard errors from the midpoint. No trial draw of 4000, of words or of pairs, put the rise at or below
zero. So a set that reads as either known set, word for word and pair for pair, settles. A mixed set need
not, whatever its share, a share of 0 or of 1 included: that depends on how its hits scatter around the
known sets', pair by pair and word by word, which is not known before the run. As a guide and not a bar:
if a mixed set spreads as the known sets do, a share has to lie about 0.13 from one half to settle over
words and about 0.24 to settle over pairs. One planted world of the next section had a share 0.34 from one
half and did not settle over pairs. A NOT_SETTLED row therefore does not show that a share lay near one
half.

## what the rule does on made-up arrays

`rows_back_rule_on_made_up_worlds.py` makes arrays up from a seed, built as the lab's rows are built: a
clean row is the mean of 7 unit states of a word, and a "June" row is the mean of those 7 and one more.
There are ten made-up models with this study's families and start-token models. Each world is scored with
the runner's own functions, the two known sets and the two gated sets, and read by the table below with
the control taken as passed. What the eighth state is decides the kind of world:

- **planted**: in the made-up position-0 rows it is one fixed unit vector per model; in every other row
  it is one more ordinary state of the word. The row a reader should reach is
  `ONLY_POSITION0_ROWS_BACK__undoes_at_least_half`.
- **even**: in every row it is a much noisier state of the word. No kind of row is special, and the
  made-up position-0 rows are 0.29 of all rows.
- **mixed**: the fixed vector in the position-0 rows and the noisier state in every other row.

Its output is `rows_back_rule_on_made_up_worlds.txt`. Of the 12 planted worlds the table gave the
planted row in 10 and a NOT_SETTLED row in 2. Of the 12 even worlds it gave a NOT_SETTLED row in all 12.
Of the 12 mixed worlds it gave `ONLY_POSITION0_ROWS_BACK__undoes_at_least_half` in 3 and a NOT_SETTLED row
in 9. Read with the draw of the probe words alone, the earlier draft's rule, the same worlds gave: planted,
the planted row in all 12; even, the row for the other rows in 5, the row for each set alone in 1 and no
settled answer in 6; mixed, the row for the position-0 rows in 5, the row for each set alone in 1 and no
settled answer in 6. So the second draw costs two of the twelve planted worlds, and in the even and the
mixed worlds it mostly gives no answer where the words alone gave one. In the even worlds the other rows
are 0.71 of all rows, so the row for the other rows is not a wrong answer there; the two draws together
give none.

These arrays are made up. The counts say how the rule behaves where the answer is known; they say nothing
about the two array files. The generator follows one a reviewing agent wrote. That agent ran it on seeds
1 to 24 and counted the verdicts under the earlier draft's rule and under four other rules, a rule with
both draws among them. Those counts had been seen when the draw over pairs was added, so the script uses
other seeds, 101 to 112 for each kind.

## the control

The runner scores `june` and `clean` through its own path before it builds any other set.
`result.control.ok` is 1 only if all of these hold:

1. each of the two known sets gives its receipt back: all 90 ordered pairs equal the receipt's on top-1,
   top-5, kind, within-kind and dictionary accuracy, and the means equal `T1.top1` and `K1.within_kind`
   (`receipt.json` for June's arrays, `receipt_clean_reps.json` for the clean ones);
2. the two array files are the files the two receipts name by sha256;
3. the row lists fit the extraction's record: the counts equal `extract_meta.json`'s, no start-token model
   has a position-0 row, and the start-token models are the three `run.py` names;
4. every locked file is the bytes listed at the foot of this plan;
5. in every set, the per-word hits the draws use give each pair's top-1 back;
6. in every mixed set, an ordered pair whose two models both carry clean arrays reads exactly as in the
   clean set, and a pair whose two models both carry June's arrays reads exactly as in June's set (78
   ordered pairs over the six mixed sets);
7. the set that changes probe rows only, `position0_probe_rows_back`, keeps the clean set's dictionary
   accuracy in all 90 ordered pairs. A dictionary is found from the anchor rows alone, so a runner that
   changed an anchor row in this set would be expected to show here. This item does not test the row
   lists: whatever rows a list names, this set changes rows 96 to 191 only. That the lists are laid as the
   arrays are rests on
   their match with the groups the arrays show (the section on which rows are position-0 rows) and on the
   lock on `one_token_masks.json`.

Items 1 to 4, and item 5 for the two known sets, are read before any mixed set exists. If one of them
fails there, the runner stops: it builds and scores no mixed set and writes nothing. It also refuses to start,
and scores nothing, if the receipt already exists, if a locked file is not the listed bytes, if the row
lists do not fit the extraction's record or lack a model, if an array file lacks a model or does not hold
192 finite rows for it, or if the table below cannot read a receipt of the runner's shape. A stop or a
refusal of that kind is not a run: no reading of a mixed set exists after it.

## the commands

```
python papers/mind-instrument/telepathy-v1/run_rows_back.py
```

It is run without flags and writes `receipt_rows_back.json`. `--prefreeze` scores the two known sets only
and writes nothing. `--smoke` scores all eight sets of made-up arrays, takes the two draws, reads the table
and writes `receipt_rows_back_smoke.json`, which is not committed. It does not hold the two known sets to
the receipts and does not check the row lists or the locked bytes. `--out` and `--prereg` are for reruns
after the receipt is committed. `--prefreeze` and `--smoke` are not given together: with `--smoke` the
arrays are made up, `--prefreeze` changes nothing, and a smoke receipt is written unless the runner
refuses. With `--smoke`, `--out` is never pointed at `receipt_rows_back.json`: a smoke receipt under that
name would make the run refuse to start.
`build_one_token_masks.py` is not part of the run; it and its output are locked below.

## the decision

```gates
{"gates": {"G_control": {"metric": "result.control.ok", "op": ">=", "value": 1,
                         "power_basis": "a mixture of the two files answers a question about the two receipts only if this runner gives both receipts back from the unmixed files, pair for pair",
                         "metric_means": "1 if every item of the section 'the control' holds, else 0"},
           "G_position0_half": {"metric": "result.shares.top1.position0_rows_back", "op": ">=", "value": 0.5,
                                "power_basis": "by construction a set with June's hits has share 1 and a set with the clean set's hits has share 0; the rise is 429 whole hits of 7680 decodings (rows_back_before_the_seal.txt)",
                                "metric_means": "share(position0_rows_back), in whole hits: the part of the rise in cross-family top-1 that is gone when June's rows are back in the position-0 rows only"},
           "G_position0_settled": {"metric": "result.side_of_the_share.position0_rows_back.the_smaller", "op": ">=", "value": 0.975,
                                   "power_basis": "two draws of 10000, of the 96 probe words and of the 40 pairs of models. By the two known sets the rise is 7.68 standard errors over words and 4.02 over pairs, and no trial draw of 4000 of either kind put it at or below zero (rows_back_before_the_seal.txt), so a set that reads as either known set, word for word and pair for pair, settles. How far from one half any other set's share has to lie is not known before the run; the sections 'the readings' and 'what the rule does on made-up arrays' give a guide and the rule's record on arrays with a known answer",
                                   "metric_means": "the smaller, over the two draws, of side(position0_rows_back): the fraction of draws that fall on the side of one half where the share itself is"},
           "G_others_half": {"metric": "result.shares.top1.other_rows_back", "op": ">=", "value": 0.5,
                             "power_basis": "as G_position0_half; the four ordered pairs between Llama and gemma read here exactly as in June's set, which puts 0.0513 of the rise into this set by construction",
                             "metric_means": "share(other_rows_back), in whole hits: the part of the rise in cross-family top-1 that is gone when June's rows are back in every row that is not a position-0 row"},
           "G_others_settled": {"metric": "result.side_of_the_share.other_rows_back.the_smaller", "op": ">=", "value": 0.975,
                                "power_basis": "as G_position0_settled",
                                "metric_means": "the smaller, over the two draws, of side(other_rows_back)"}},
 "outcomes": [{"when": {"G_control": false}, "verdict": "INVALID__control"},
              {"when": {"G_position0_settled": false, "G_others_settled": false},
               "verdict": "NOT_SETTLED__neither_share"},
              {"when": {"G_position0_settled": false}, "verdict": "NOT_SETTLED__position0_rows_back"},
              {"when": {"G_others_settled": false}, "verdict": "NOT_SETTLED__other_rows_back"},
              {"when": {"G_position0_half": true, "G_others_half": false},
               "verdict": "ONLY_POSITION0_ROWS_BACK__undoes_at_least_half"},
              {"when": {"G_position0_half": false, "G_others_half": true},
               "verdict": "ONLY_OTHER_ROWS_BACK__undoes_at_least_half"},
              {"when": {"G_position0_half": true, "G_others_half": true},
               "verdict": "EACH_SET_ALONE__undoes_at_least_half"},
              {"when": {}, "verdict": "NEITHER_SET_ALONE__undoes_half"}],
 "smoke_verdict": "INVALID__smoke"}
```

Rows are read in order and the earliest whose `when` holds is the verdict.

## what each row would and would not license

Every sentence a row licenses is about these arrays as stored and v0's reader, and its verb is "is enough
to undo": with every other row clean, June's values in a set of rows are enough to undo at least half of
the rise, or they are not. No row licenses a sentence about where the rise is, or about which rows or
which words carry it.

- **ONLY_POSITION0_ROWS_BACK__undoes_at_least_half**: share(position0_rows_back) is at least 0.5 and
  share(other_rows_back) is below 0.5, and each of the two is settled, over the probe words and over the
  pairs of models. It licenses this sentence: with
  every other row clean, June's values in the position-0 rows are enough to undo at least half of the
  difference between 0.1441 and 0.2000, and June's values in all the other rows together are not. It would
  not license "all of the rise". It would not license an account of what in the position-0 state lowers
  the reading. It would not license "position 0 is what matters about those rows": they are also a
  particular list of short words, nearly one list in the seven models, and no other list of words was put
  back. It would not license a sentence about the four pairs between Llama and gemma, which read as the
  clean set in this set by construction.
- **ONLY_OTHER_ROWS_BACK__undoes_at_least_half**: the reverse, each of the two settled over the probe
  words and over the pairs of models. It licenses this sentence: with every other row clean, June's values
  in all the other rows together are enough to undo at least half of the difference between 0.1441 and
  0.2000, and June's values in the position-0 rows alone are not. The other rows are 1346 of the 1920 and
  hold three whole models, so rows that differ in nothing but their number would land here too, and a
  sentence that quotes this row says so. It would not license "the position-0 state plays no part": the
  position-0 share is quoted in the same sentence. It would not license a sentence about how much of the
  rise the position-0 rows account for; if 0.30 is put beside their share, it is named as what it is, the
  position-0 rows' part of all rows (574 of 1920), and not as a part of the rise. It says nothing about
  which kind of other row does it, the rows of the
  three start-token models or the rows of two tokens or more; the two sets that split them are reported
  and gate nothing. The clean RESULT's sentence that the removed vectors fit the erratum's account stays
  what it is, a description of the arrays.
- **EACH_SET_ALONE__undoes_at_least_half**: it licenses this sentence: with every other row clean, June's
  values in the position-0 rows are enough to undo at least half of the difference between 0.1441 and
  0.2000, and so are June's values in all the other rows. The two shares are not parts of one whole and
  are not read as adding up, and neither set is said to hold a part of the rise. This is also what a
  reader that any large mixture of 8-template and 7-template rows
  throws off would show, whatever the rows hold. This run cannot tell the two apart, and a sentence that
  quotes this row says so.
- **NEITHER_SET_ALONE__undoes_half**: it licenses this sentence: with every other row clean, neither
  June's values in the position-0 rows nor June's values in all the other rows are enough to undo half of
  the difference between 0.1441 and 0.2000. Neither set is said to hold a part of the rise. It would not
  license "both
  kinds of rows are needed": only these two sets were gated, and a part of one of them, back alone, could
  read lower than the whole of it.

In each of these four rows both gated shares and their sum are quoted in the same sentence as the verdict.
In every row, where a gated share is above 1 or below 0 the sentence says so in plain words, "that set
reads below June's" or "that set reads above the clean one", and does not call it a share of the rise.

- **NOT_SETTLED rows**: for each share the row names, the two draws do not both put it on one side of one
  half. It lies near one half, or its spread is wide. None of the four sentences above is claimed, and no
  reported-only number stands in for them. A share that is not settled is quoted only with its two sides
  and the words "not settled", and never as what a set undoes or is enough to undo. Under
  `NOT_SETTLED__position0_rows_back` the other share is settled, and under `NOT_SETTLED__other_rows_back`
  the position-0 share is. One sentence about that one set alone is then allowed: "with every other row
  clean, June's values in those rows alone are enough to undo at least half of the difference", or "are
  not enough to undo half of the difference". Where that set is the other rows, the sentence adds that they
  are 1346 of the 1920 rows and hold three whole models. Under `NOT_SETTLED__neither_share` no such
  sentence is allowed. The question stays open; a NOT_SETTLED row is not a finding that the two sets
  weigh the same.
- **INVALID__control**: no number of the run is read as a finding. A receipt the runner writes is committed
  all the same.

No row licenses a statement about the models. No model is run here; every number is a reading of stored
arrays. No row changes the clean run's verdict or the number 0.2000.

Reported in full and gating nothing: top-1, top-5, kind, within-kind and dictionary accuracy of all eight
sets, and each set's whole hits; the shares of all six mixed sets and the sum of the two gated shares;
each set by start-token class and for the same-family pairs; pair by pair against the clean set, the
counts of pairs that fell, rose and stayed, and the largest moves; for each of the two draws, the
intervals for the rise, for each fall and each share, and the fraction of draws at or below the midpoint
for each mixed set; the two gated shares with each of the six families and each of the ten models left out
in turn; top-1 by whether the sent word's row is a position-0 row in the sender and in the receiver; the
hits of every probe word and of every ordered pair in every set, from which both draws can be made again;
and all 90 pair rows of every set.

Apart from the two gated shares and their sum, which a row quotes with its verdict, none of these is a
finding of this run, the gated sets' own readings by start-token class, their pair moves and their
intervals included. No RESULT, README or post says that any number of the paragraph above shows where the
rise sits, and none is quoted in place of a verdict or of a sentence a row does not license. Where one of
the others is quoted it carries the words "reported, not gated" and the verdict in the same sentence. For
a set that is not gated, the fraction of draws at or below the midpoint is not
called settled. The two sets that split the rows of a gated set need not add up to it. The row-kind table
compares different words in different pairs and cannot place a fall. The counts of pairs are not tested:
the two directions of a pair of models are not two independent pairs.

## the author's prior, written before the run

ONLY_POSITION0_ROWS_BACK__undoes_at_least_half, with about one chance in three of a NOT_SETTLED row now
that the draw over pairs has to agree. The author expects the share of the position-0 rows between 0.6 and
0.95 and the share of the other rows between 0.05 and 0.3, the two not adding to exactly one. Of the
splits the author guesses that the anchor rows, back alone, undo more than the probe rows, and that the
start-token models' rows undo most of what the other rows undo, both with low confidence; these two
guesses are not scored. The author's prior in the clean plan, written by another agent of the lab, was
that the number would move by less than 0.03, and it moved by 0.056; the size of that miss is why this is
a sealed test and not a sentence in a RESULT.

## what this run cannot show

- It reads arrays. A mixed set is a set no extraction produced: rows averaged over 8 templates stand beside
  rows averaged over 7. A fall in a mixed set shows that those rows, as June had them, are enough to lower
  the reading. It does not show why.
- It cannot place the rise. The reader centres every row of a model on the mean of its 96 anchor rows and
  finds each dictionary from the anchors alone. So one changed anchor row moves the reading of every word
  of that model, and a changed probe row enters the choice among 96 for every other word.
- Rows are mixed as stored, as averages. The reader cannot see a scale that is the same for a whole model,
  so June's file times 8/7 would give the same 0.1441 and other mixtures. Every share here is a share at
  the stored scale.
- The two gated shares need not add to one. Where they do not, the remainder is reported and not
  interpreted.
- The position-0 rows are particular words (the section on which rows they are). The same words' rows in
  the three start-token models are other rows. The run cannot tell "position 0" from "these words".
- In `other_rows_back` the three start-token models are June's in every row. Each of the 42 ordered pairs
  between one of them and another model has one whole side changed there, and the four cross-family
  ordered pairs among them read exactly as in June's set (so do the two between the Llamas, which are in
  no share). In `position0_rows_back` those three models are clean in every
  row. The receipt gives every set by start-token class.
- The rise that is shared out was itself never tested against a null (the clean RESULT says so). With one
  model left out it runs from 0.046 to 0.069, and 5 of the 40 pairs of models hold half of it.
- A share that is settled over the probe words and over the pairs can still turn on a few pairs: the draw
  over pairs is not a draw of models. The shares with each family and each model left out are reported for
  that reason, and gate nothing.
- The reading is the cross-family one. The ten same-family ordered pairs read 0.4625 on June's arrays and
  0.4458 on the clean ones, a fall, and are in no share.
- Models that share one list of position-0 rows did not move alike between the two known sets: over their
  cross-family pairs the three Qwens moved by +0.083, -0.007 and +0.068. A row list does not fix what a
  model does.
- For Phi-3.5-mini a June row beside a clean row also carries a fourth-decimal difference between the two
  extractions. Its effect on a mixed set was not measured.
- Every dictionary is found from one fixed stream of hidden orders (`run.V0_SEED`). A share is a share
  under that stream.
- One battery of 192 words, eight templates, ten models of six families, one layer rule, v0's reader. The
  other readers of this folder are not scored.
- The position-0 rows are the tokenizer's. Two rows of Qwen2.5-3B that sit with the position-0 group in the
  arrays are counted as other rows. So are the 23 rows of gemma-2-2b whose removed states lie within cosine
  0.99 of one direction, although every input of that model starts with a start token. `other_rows_back`
  therefore also holds rows whose removed state lies near one direction.
- "Settled" is settled against two draws, of 96 probe words and of 40 pairs of models, with the
  dictionaries held as found. It is not a statement about other words, other anchors or other models.
- Within-kind is reported and not gated.

## rules for the run

- One run of the command above, without flags, unmodified. The receipt is committed whatever it says.
- The checkout keeps the committed bytes (on Windows, `git -c core.autocrlf=false`); otherwise the runner
  refuses to start.
- A run that stops before a whole receipt is written (a refusal, a stop at the known sets, a crash, or the
  table refusing the run's numbers) is not a run. It prints no reading of a mixed set. It is reported in
  the RESULT. If the cause lies in the checkout or the machine it is put right and the command is run
  again, whole and unmodified; if it needs a change to a locked file, that is an amendment.
- A control that fails after the mixed sets are scored is not patched around: the run is INVALID, its
  receipt is committed, and an amendment names the remedy and says that the mixed readings had been seen.
- Any change to a locked file, to the row lists, to a reading or to a bar is an amendment, sealed with
  `prereg-ci seal --amends` and a `seen` level.

## what had been seen when this was sealed

Sealed with `seen`: results seen. The author had read both receipts and wrote the clean run's RESULT,
with its tables by start-token class and by pair.

From the two known sets the author had also seen everything `rows_back_before_the_seal.py` prints
(`rows_back_before_the_seal.txt` is its output): the tokenizers' row lists against the groups of removed
states in the arrays, and how many position-0 rows fall in each block of twelve words; the control of the
runner as locked on the two known sets, which gave both receipts back pair for pair; the known rise in
whole hits; its spread over the 96 probe words (standard error 0.0073), over the 80 ordered pairs (standard
deviation 0.0904; 57 rose, 20 fell, 3 stayed) and over the 40 pairs of models (standard error 0.0139; the
two directions of a pair correlate at 0.870, each pair entered in both orders); trial draws of both
kinds, none with the rise at or below zero; that 5 of the 40 pairs hold half of the rise and one pair 0.16
of it; the rise by start-token class, by model and with each model left out; and the fall of the
same-family pairs.

The author had also seen arrays that are made up. The runner's `--smoke` world carries a planted answer of
the kind the author expects: one fixed direction mixed into a made-up list of rows, and a little noise in
every other row. The runner as locked gave shares 1.006 and 0.065 for the two gated sets there and wrote
`INVALID__smoke`. The worlds of `rows_back_rule_on_made_up_worlds.py` and its output are described above,
and so are a reviewing agent's runs of the same generator.

The draft was read by reviewing agents before the seal, in two rounds. They were told not to open the two
array files and not to score any mixture of them, and their commands and scratch scripts were checked for
it: every mixture they scored was of arrays they had made up. On the findings of the earlier round: the
draw over pairs of models was added and the table reads the smaller side; shares are taken in whole hits;
the verdict names and the licences were narrowed to "is enough to undo"; the two known sets are checked
before any mixed set is built; and the difference of the two gated falls and the sign tests of the pair
counts were taken out of the receipt. On the findings of the later round, which changed no gate's metric
or bar, no verdict and nothing the runner computes (only its opening text was reworded, so the sha256
listed below is the reworded file's): every row that licenses a sentence licenses one, with that verb; the
fence around the
reported-only numbers was closed; and what settles, what control item 7 tests and what `--smoke` covers
were put as they are. In the later round agents also took the runner's draw over pairs, under its sealed
seed, over tables they had made up from the two receipts: the two known sets' hits per pair, and a third
set made of a known set's hits plus made-up noise. On the two known sets no draw was without a rise, the
middle 95 draws of 100 put the rise between 0.030 and 0.084, and a set equal to June's lay at or below the
midpoint in every draw, a set equal to the clean one in none. Of the third sets at a share of exactly 0 or
1, between a third and a half (14 to 22 of 40 in each count) failed to settle over pairs when their noise
was as wide as the known rise's own spread over pairs, and nearly all (39 or 40 of 40) when it was half as
wide again. That is why the plan no longer says that a share of 0 or of 1 settles.

While this plan was being written, two other plans of this folder were run on the branch it starts from:
the hub plan, and `PREREG_telepathy_v1_clean_searches_2026_12_21.md`, which reads the clean arrays with
the study's other decoders. The author saw the subjects of the two commits (the hub: one gate of three
passed; the clean arrays: all six gates passed), was told three of the second plan's readings of the clean
arrays (0.857, 0.845 and 0.878) and saw the rows this folder's README gives the two runs. The author
opened neither receipt and neither RESULT. They are readings of the clean set by other decoders, not of a
mixed set. The edits made to this plan after those runs answer the reviews' findings; none was made for
those readings.

Not seen: any reading of any mixed set of the two array files. An early `--prefreeze` run of a draft of
the runner copied the rows of two mixed sets in memory and dropped them without scoring them; the runner
as locked builds a mixed set only after the two known sets have given their receipts back, and under
`--prefreeze` it builds none.

## locked files (sha256)

- `run_rows_back.py` `7a2d48ff9c54d65310c9ee3456976dd5c4d992283f8b579ae2eee9e8f93af3f8`
- `telepathy_lib.py` `d914d0a63d7d29f105ae8e9ab2dcc52fe850ee137d368c53c5a0e0b2b4859e33`
- `run.py` `2e7bbcf0d93e8a4176403794d9fbe365b82c487cb98034724d92aa6ea068066c`
- `one_token_masks.json` `f2282fff5441cc88ffdcd037e7abb1260b4f8a3628202f9d7731bc6ac1142108`
- `build_one_token_masks.py` `7b92ac61aa706446dfe58cafa930533257135073873ae99a62370acde70312b4`
- `reps_clean.npz` `31969be7220dcceca56146f080100fc09cc65de2bc165cfe2635cb0614336e91`
- `../telepathy_reps.npz` `ca7295cf96bff6f13ca4e8cd59265e93981b8047eba9e657af60c3e01c03e614`
- `extract_meta.json` `e6c67a2ea03c43767dd92a5cc55d98080e984c0e7fa04b7ef15fc84d0d182233`
- `receipt.json` `ccc4e4774f9a65fd16efb8b630379946c98e01e8ee18f609dc641f528f701d65`
- `receipt_clean_reps.json` `f27bc6c854d444ee4a8db4b729fd25349d065751af9d46c3a8a907092c80250a`
