# RESULT: telepathy v1, first contact with a cloud fit. On the August bank a word crosses for every pair of models that hold no anchor word in common: 0.689 (chance 0.014), against 0.304 for the old handshake on the same splits. On the fifteen-model arrays the method had never seen it does not hold: 0.071 against a bar of 0.25. Four pass lines of five

Fathom Lab, 2026-12-22 (UTC). Scored against `PREREG_telepathy_v1_cloud_2026_12_22.md`, sealed at commit
`b03f9966` (seal line 16 of `prereg-ci.seals.jsonl`). The sealed plan was pushed before the run: GitHub's
activity log for the branch gives the push at 2026-12-22T19:21:42Z, and the run was started on this machine
at 19:21:46Z by its own clock. Receipt: `receipt_cloud.json`. One run, 813 seconds on 4 CPU cores, numpy
only, from committed arrays. No model was loaded. One lab, one machine, written by an AI agent working for
the lab. Outside reruns: 0.

## verdict: `CLOUD_FIT__a_word_crosses_for_every_pair_with_no_shared_anchor__beats_the_old_search__bank_only`

Computed by `styxx.prereg_ci.rescore` from the sealed table, not chosen. The control held: with one model
on both sides, the same anchors and the rotation that changes nothing, every word came back in all 20 rows,
and no scored row's two sides share an anchor word. Of the four result gates, three are true:

| gate | reading | bar | |
|---|---|---|---|
| most words cross, August bank | 0.6887 | 0.5 | **true** |
| the lowest bank row is at least ten times chance | 0.400 | 0.1429 | **true** |
| the gain over the old handshake on the same bank splits | 0.3848 | 0.15 | **true** |
| the same code on arrays it never saw (fresh arrays) | 0.0714 | 0.25 | **false** |

**The pass is on the arrays the method was built on, cut differently. The one test on new data failed.**
Section 2 gives the failure in full.

What was run. Two models each hold a seeded half of the anchor words, with no word in common. The old
handshake for that case (first contact, on main) searches for a one-to-one pairing of the two sides'
anchors. This one (`telepathy_cloud.py`) turns each side's distance table into coordinates and looks for a
rotation of the sender's coordinates onto the receiver's that lays the two clouds of anchors on each
other, with nothing paired one to one. A word is sent as its distances to the sender's anchors; the
receiver places it in the sender's coordinates, rotates it, and picks its own candidate in the nearest
direction. Both sides hold the candidate words.

## 1. the August bank: 48 rows, 196 anchors a side, 70 candidates

| | cloud fit | old handshake, same splits |
|---|---|---|
| mean top-1 over 48 cross-family rows | **0.6887** | 0.3039 |
| rows at or above ten times chance (0.1429) | 48 of 48 | 25 of 48 |
| lowest row | 0.400 | 0.000; six rows under 0.02 |
| rows where it is the higher of the two | 48 | 0 |
| right candidate among the top five | 0.949 | |

Beside it, gating nothing:

- **A rotation chosen with sight of both vocabularies** (the sender pairs each of its anchors with the
  receiver's nearest in its own space, and the rotation is fitted on those pairs): 0.871. The cloud fit
  reaches 0.79 of that. June's decoder through the same sighted pairing reads 0.692, so the cloud fit,
  which is label-free, is level with the old sighted ceiling and the rotation raises the ceiling.
- **Random rotations**: 0.016 (chance 0.014).
- **June's decoder through the one-to-one pairing the rotation implies**: 0.587.
- **The same model on both sides**, different halves: 0.969 (15 rows, lowest 0.914; old first contact read
  0.803 there).
- **Pair by pair** (three splits each, `checks_after_cloud.json`): the 16 ordered pairs run from 0.471
  (Qwen2.5-3B to Llama-3.2-3B, where the old handshake read 0.014) to 0.929 (Llama-3.2-3B to gemma-2-2b,
  old 0.738). Six of the 48 rows are under 0.5.

Checked after the run, not gated: twelve seeded rows run again return the receipt's numbers exactly. With
the receiver's anchors put in a new random order and a new seed, those twelve read 0.676 against 0.727, the
lowest 0.414. So nothing rides on the order of the anchors, and the choice of seed moves a row by about
0.05.

**What this pass is and is not.** The method's settings were chosen on 16 practice splits of these same
bank arrays (the plan lists what was seen). The 48 rows here are new splits under a seed the practice never
used, so the pass says the practice reading (0.682) was not luck of the split. It does not say the method
works on other arrays. Section 2 is the only evidence on that, and it is against.

## 2. the fresh arrays: 200 rows, 144 anchors a side, 288 candidates. A null

Fifteen models, each side holding 144 of the 288 anchors (June's, the new kinds', the drawn words', about
48 of each a side), none in common. The same code, unchanged.

| | reading |
|---|---|
| mean top-1 over 200 cross-family rows (the gate) | **0.0714**, bar 0.25, chance 0.0035 |
| rows at or above 0.25 | 3 of 200; the highest row is 0.323 |
| rows under ten times chance (0.0347) | 79 of 200 |
| median row | 0.054 |
| right candidate among the top five | 0.207 |
| the old handshake on a seeded 40 of the rows | 0.058; the cloud fit on the same 40 is 0.073, higher in 21 and lower in 16 |
| a rotation chosen with sight of both vocabularies | 0.439 |
| random rotations | 0.0037 |

The cloud fit is above chance here (about twenty times) and it is **not better than the old handshake**:
0.073 against 0.058 on the rows that ran both, with the old one ahead in 16 of 40. It reaches 0.16 of the
sighted rotation, where on the bank it reached 0.79.

Two things the receipt shows about where it fails:

- **The fit fails on these clouds even with one model on both sides.** Same model, different halves: 0.204
  (15 rows, from 0.017 to 0.455), where a sighted rotation reads 0.701. On the bank the same reading is
  0.969. So the failure is in finding the rotation, before any difference between models comes in.
- **The frame is weaker too.** Even the sighted rotation reads 0.439 across families and 0.701 for one
  model, against 0.871 and 0.996 on the bank. Two halves of these 288 anchors pin a word down less well
  than two halves of the bank's 392.

Old models and new read alike (0.063 over 80 rows of two old models, 0.077 over 120 with a new one). On 24
seeded rows, by word set of the candidate: June's words 0.067, the new kinds 0.045, the drawn words 0.088.

**What is not shown: why.** The fresh arrays differ from the bank in several ways at once: fewer anchors a
side (144 against 196), four times the candidates (288 against 70), states read at a single word instead of
at the end of a sentence about a concept, anchors that are three unlike sets mixed together, and a method
whose group counts and dimensions were set on the bank. This run does not separate them. The plan's own code
check had read chance on a made-up world of equal lumps, and said so.

## 3. the author's prior, scored

| gate | chance given | expected | came out |
|---|---|---|---|
| G_bank | 0.85 | 0.6 to 0.7 | true; 0.689 |
| G_every | 0.60 | a miss would be a row near zero | true; lowest 0.400 |
| G_beats | 0.90 | a gain of 0.3 to 0.4 | true; 0.385 |
| G_fresh | 0.35 | 0.1 to 0.5 | **false**; 0.071, under the range |
| the top row | 0.22 | | not reached |

The author expected the cloud fit to stay well under the sighted rotation (0.89 on the practice splits). It
did: 0.689 against 0.871.

## between the seal and the run

Nothing that touches the arrays. The plan, method, runner and tests were committed (`b03f9966`), the seal
line and the ledger added (`da2c8987`, `fbb6c6d8`), the branch pushed, and the run started four seconds
after the push. The run was given a cache directory for finished rows (`--cache`, so a crash could resume;
it did not crash) and its linear-algebra library was held to one thread per worker by environment
variables. Neither changes a number: the twelve rows run again after the receipt, without either, match it
exactly. Before the seal, the method had been run on practice splits of the bank and on made-up data, as
the plan lists. `checks_after_cloud.py` was written and run after the receipt existed.

## what this shows

- On the August bank, two models that hold no anchor word in common get most words across (0.689) for
  every one of 16 ordered pairs, with a label-free handshake. The old handshake on the same splits reads
  0.304 and is under ten times chance in 23 of 48 rows.
- The gap first contact reported on the bank (0.267 found, 0.679 sighted) was mostly the old search's
  score, which pairs anchors one to one and can prefer a wrong pairing. A fit that pairs nothing closes
  most of it.
- A rotation read by direction is a better decoder than June's through a pairing when the anchors differ:
  the sighted ceiling moves from 0.692 to 0.871.

## what this does not show

- **That the cloud fit works beyond the bank.** On the only arrays it had never seen it reads 0.071 and is
  no better than the old handshake. Until that changes, this is a result about the August bank.
- **Why it fails there.** Section 2 lists what differs; nothing here picks among them.
- **Independence from the practice splits.** Same five models, same 392 anchors, cut differently.
- **Contact without candidates or without a shared pool of anchors.** Both sides hold the candidate words,
  each side shows its whole anchor table, and the two anchor lists are halves of one lab-chosen list.
- **Anything about large models or another lab's arrays.** Five and fifteen small models, one extraction of
  each array, one lab, no outside rerun.

## files

`PREREG_telepathy_v1_cloud_2026_12_22.md` (sealed), `telepathy_cloud.py` and `run_cloud.py` (locked),
`receipt_cloud.json`, `checks_after_cloud.py` and `checks_after_cloud.json` (after the run, not gated).
