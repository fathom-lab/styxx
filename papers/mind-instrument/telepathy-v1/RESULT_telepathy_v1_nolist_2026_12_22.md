# RESULT: telepathy v1, no agreed candidate list. Picking from all 288 words it holds, the receiver names 0.922 of them (chance 0.0035) across fifteen models; it ranks a word it holds above one it lacks at 0.820, gets the kind of a missing word 0.714 of the time, and recognises a taught word from a third model 0.864 of the time. Six pass lines of six, two of them narrowly, and the older word bank is weaker

Fathom Lab, 2026-12-22 (UTC). Scored against `PREREG_telepathy_v1_nolist_2026_12_22.md`, sealed at commit
`6675e7e9` (seal line 15 of `prereg-ci.seals.jsonl`). The sealed plan was pushed before the run: GitHub's
activity log for the branch gives the push at 2026-12-22T14:37:11Z, and the run was started on this
machine at 14:37:20Z by its own clock. Receipt: `receipt_nolist.json`. One run, 427 seconds on 4 CPU
cores, numpy only, from committed arrays. No model was loaded. One lab, one machine, written by an AI
agent working for the lab. Outside reruns: 0.

## verdict: `NO_LIST__names_from_its_own_vocabulary__knows_what_it_lacks__gets_the_gist__learns_a_word__bank_too`

Computed by `styxx.prereg_ci.rescore` from the sealed table, not chosen. The control held: a model sending
to itself through the true dictionary named every word in all 25 rows. All five result gates are true:

| gate | reading | bar | chance | |
|---|---|---|---|---|
| names a word among everything it holds, fresh arrays | 0.9219 | 0.5 | 0.0035 | **true** |
| a held word's best score is above a missing word's, fresh arrays | 0.8200 | 0.8 | 0.5 | **true**, by 0.02 |
| the best-fitting held word is of the missing word's kind, fresh arrays | 0.7144 | 0.5 | 0.038 | **true** |
| a taught word is picked right when a third model says it, fresh arrays | 0.8644 | 0.5 | 0.0035 | **true** |
| names a concept among everything it holds, August bank | 0.5713 | 0.5 | 0.0038 | **true**, by 0.07 |

The verdict's label is the sealed one. Two of its phrases say more than the numbers do, and sections 2 and
5 say exactly how much: "knows what it lacks" is a ranking of 0.82, not a working yes or no, and "bank too"
covers naming only.

What was run. Every earlier result in this folder gave sender and receiver the same short list of
candidate words (96, or 70 on the bank). Here there is no agreed list. Two models share anchor words,
paired by a dictionary found without labels, and nothing else. A word is sent as its distances to the
sender's anchors, and the receiver scores it against **every word it holds beyond the anchors**.

- **Fresh arrays**: the fifteen models of the forward test, each holding 576 words (June's 192, the 192 of
  new kinds, the 192 drawn at random). 288 are anchors, paired by the dictionaries the forward test's
  sealed run found (0.90 right on average here). The other 288 are the vocabulary. 200 ordered pairs of
  models from different families.
- **August bank**: five models, 462 concepts. A seeded 196 of the 392 anchors are shared and paired here
  by the told-nothing search; the other 266 concepts are the vocabulary. 16 ordered cross-family pairs on
  each of two draws of the anchors, 32 rows.

## 1. naming with no list (fresh arrays)

| | found dictionaries | true dictionaries |
|---|---|---|
| all 288 words | **0.9219** | 0.9356 |
| June's 96 | 0.9276 | |
| the 96 of new kinds | 0.8531 | |
| the 96 drawn words | 0.9849 | |
| right word among the top five | 0.9792 | |

Every one of the 200 pairs names more than half: the lowest is Phi-3.5-mini to gpt2 at 0.708, and the five
lowest all have gpt2 or pythia-410m receiving. Pairs of two old models read 0.916 (80 pairs), old to new
0.932 (50), new to old 0.918 (50), new to new 0.929 (20). The receiver's other way to name, rebuilding the
sent word as a point in its own space and taking its nearest word, reads 0.950 and is higher than June's
decoder in 167 of the 200 pairs. It gates nothing.

**Why this is higher than the forward test's 96-way readings (0.88, 0.67, 0.99), with three times the
candidates.** Three times the anchors. Checked after the run (`checks_after_nolist.py`): with the anchors
of one set only and the same 288 candidates, naming is 0.816 (June's anchors), 0.720 (the new kinds') or
0.910 (the drawn words'); with all 288 it is 0.922. The larger candidate list costs less than the larger
reference frame gives. So this result does **not** say a longer list is free. It says the short agreed
list was not what made the handshake work.

Other checks after the run, none of them a pass line:

- **The count is right.** The 200 naming rates counted again with separate arithmetic match the receipt
  pair by pair (largest difference 0.0000).
- **No word is named for free.** The 576 fresh words are 576 different strings.
- **The dictionary carries it.** Through a random dictionary, naming is 0.0037 (chance 0.0035). Through a
  dictionary that keeps every anchor in its own word set but shuffles it inside the set, naming is 0.016
  and the pick is in the right set 0.57 of the time. Knowing which of the three sets a word is from is
  worth little by itself.
- **Where the misses land.** Of 4,501 wrong picks in 57,600, 0.85 are in the sent word's own set, and for
  words that have a kind, 0.73 of the wrong picks are of the same kind.

## 2. telling a word it holds from a word it lacks

The receiver holds a random half of the 288 words; the sender sends all of them. Three halvings per pair,
600 in all.

| | reading |
|---|---|
| a held word's best score is above a missing word's (the gate) | **0.8200**, bar 0.8 |
| halvings at or over 0.8 | 381 of 600 |
| halvings under 0.7 | 18 of 600; the lowest is 0.617 |
| held words named right among the 144 held | 0.941 |
| a yes or no at the cut the receiver sets from the handshake alone: balanced accuracy | 0.705 |
| held words both kept at that cut and named right | 0.536 |

This gate passed by 0.02, and 219 of the 600 halvings are under the bar. With gpt2 receiving the mean is
0.735 and with gpt2-large 0.779; every other receiver is at 0.80 or over, the lowest of them mamba-790m at 0.800. By the
set of the sent word (after the run): June's words 0.842, the new kinds 0.768, the drawn words 0.860.

What it licenses is small. The best score carries real information about whether the word is in the
receiver's vocabulary. A receiver that has to answer yes or no with a cut it can set itself is right 0.705
of the time, and it then keeps and names only 0.536 of the words it does hold. The plan said in advance
that this cut was expected to be poor and did not gate it. It is poor. "Knows what it lacks" in the
verdict means the ranking, not this.

## 3. the gist of a word it lacks

For a sent word of June's or the new kinds that the receiver does not hold (about 95 per halving), the
held word that fits best is of the **same kind** 0.7144 of the time. A held word picked at random is of
the same kind 0.038 of the time. No halving of the 600 is under 0.547. The kinds are the lab's sixteen
categories, twelve words each, so this is "which of sixteen kinds", not meaning in any finer sense, and
the 96 drawn words have no kind and are left out.

## 4. a taught word

Three models of three families: a teacher, a learner, a speaker; 2,352 ordered triples. The learner holds
half of the words. The teacher sends the other 144 and the learner keeps each message, read through the
teacher-learner dictionary, as its entry for that word. Later the speaker sends every word and the learner
picks among all 288 entries.

| | reading |
|---|---|
| taught words picked right when the speaker says them (the gate) | **0.8644**, bar 0.5 |
| the learner's own words picked right in the same test | 0.8940 |
| for a taught word, the pick is one of the taught entries | 0.8940 |
| triples under 0.5 | 37 of 2,352; the lowest is 0.308 (gpt2 teaching TinyLlama-1.1B, Phi-3.5-mini speaking) |

By teacher, the mean runs from 0.599 (gpt2) to 0.957 (OLMo-2-1B). After the run, on 60 seeded triples with
fresh halvings: 0.874, and 0.000 when the teacher's messages are put through a random dictionary.

What this is and is not. A taught entry is the teacher's message, kept. So the reading is whether a second
model's message for a word finds a first model's message for it, with the learner supplying the two
dictionaries and 144 words of its own as distractors. Nothing is changed inside the learner, and nothing
shows the learner could use the word for anything but recognising it.

## 5. the August bank

| | found dictionaries | true dictionaries |
|---|---|---|
| names a concept among all 266 (the gate) | **0.5713**, bar 0.5 | 0.6518 |
| right concept among the top five | 0.8410 | |
| by rebuilding the word | 0.7172 | |

Only naming was gated on the bank, and it passed by 0.07. It is a mean: **12 of the 32 rows are under
0.5**, the lowest 0.226, and the two draws of the anchors read 0.541 and 0.602. The low rows are where the
search found a poor dictionary (0.31 to 0.47 right in the five lowest); the dictionaries are 0.730 right
on average. The 70 August probes and the 196 former anchors used as words read alike through the true
dictionary (0.663 and 0.648).

The other readings on the bank were not gated and **would not have cleared the bars used on the fresh
arrays**: a held concept's best score is above a missing one's at 0.638 (3 of 96 halvings at 0.8 or over),
and a taught concept is picked right 0.393 of the time (33 of 48 triples under 0.5; the learner's own
concepts 0.600). The bank has no kinds, so there is no gist reading. "Bank too" in the verdict is naming
and nothing else.

## 6. the author's prior, scored

| gate | chance given | expected | came out |
|---|---|---|---|
| G_name | 0.90 | 0.8 to 0.9, new kinds lowest | true; 0.922, above the range; new kinds lowest |
| G_open | 0.60 | 0.8 to 0.9 pooled; new kinds about 0.7, drawn words near 1 | true; 0.820; new kinds 0.77; drawn words 0.86, not near 1 |
| G_gist | 0.80 | 0.6 to 0.9 | true; 0.714 |
| G_teach | 0.75 | 0.6 to 0.8 | true; 0.864, above the range |
| G_bank | 0.55 | 0.5 to 0.7 | true; 0.571 |
| the top row | 0.25 | | reached |

The author gave the row that came true one chance in four. Two expectations were wrong in the direction
of too low (naming, teaching) and one was wrong about the drawn words in the open reading. The handshake
cut was expected to be poor and was (0.705 balanced, 0.536 kept and right; made-up data had read 0.77 and
0.56).

## between the seal and the run

Nothing that touches the arrays. The plan, runner and tests were committed (`6675e7e9`), the seal line and
the ledger added (`d1615be4`, `aef67ce4`), the branch pushed, and the run started nine seconds after the
push. Before the seal, this runner had been run on made-up data only (the plan's code check).
`checks_after_nolist.py` was written and run after the receipt existed.

## what this shows

- With no list shorter than everything it holds, a receiver names most words another model sends, on
  fifteen models and on words of three unlike sets. The short agreed candidate list was not what made the
  handshake work.
- The receiver's best score ranks a word it holds above a word it lacks at 0.82 on the fresh arrays.
- For a word it lacks, its best guess is usually a word of the same one of sixteen kinds.
- An entry made only of what one model said is enough for a learner to recognise the word when a model of
  another family says it, on the fresh arrays.

## what this does not show

- **An open vocabulary.** The receiver's vocabulary is 288 or 266 words that the lab chose and extracted,
  and in the naming arm it is the same set of words the sender draws from. Nothing here speaks to a
  vocabulary of thousands.
- **A receiver that produces a word.** It points at an array it holds. Having a model say a word it was
  sent means writing a rebuilt state into the running model; that needs the models and a GPU and was not
  run.
- **A working "I do not have this word".** Section 2: 0.705 at the cut it can set itself.
- **The same strength on the bank.** Section 5: naming 0.571 with 12 of 32 rows under half; the open and
  taught readings there are under the fresh arrays' bars.
- **Agreement from nothing.** The anchors are agreed in advance, and on the fresh arrays their dictionaries
  come from an earlier run on the same arrays.
- **Anything about large models or another lab's arrays.** Fifteen and five small models, one extraction of
  each array, one lab, no outside rerun.

## files

`PREREG_telepathy_v1_nolist_2026_12_22.md` (sealed), `run_nolist.py` (locked), `receipt_nolist.json`,
`checks_after_nolist.py` and `checks_after_nolist.json` (after the run, not gated).
