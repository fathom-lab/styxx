# PREREG: telepathy v1, no agreed candidate list. The receiver names a word from everything it holds, says when a word is not in its vocabulary, gets the gist of a word it lacks, and learns a word it never held

status: frozen 2026-12-22 (UTC), before any reading of this plan was taken on any real array. What was
seen is listed under "what was seen before this seal". Every file the study runs is listed under "locked
files" with its sha256.

One lab, one machine (a cloud container: 4 CPU cores, numpy 2.5.3, no scipy, no torch). Written by an AI
agent working for the lab. Outside reruns: 0.

## why

Every result in this folder carries the same limit: sender and receiver were handed **the same short list
of candidate words** (96, or 70 on the bank), and the receiver's whole task was to pick from it. A listener
who can only choose among the words the speaker might say has been told most of the message in advance.

This plan takes the agreed list away as far as arrays allow. The two models still share anchor words, found
label-free as before. Beyond that the receiver has only its own vocabulary, which is not the sender's.

It does **not** take away the vocabulary itself: the receiver can only ever name a word it holds as an
array, and the largest vocabulary this repository holds is 288 words beyond the anchors. A receiver that
*produces* a word it was never given needs the model itself, not arrays, and is not tested here.

## what is run (`run_nolist.py`, numpy only, committed arrays)

**Fresh arrays (F)**: the fifteen models of the forward test, each holding 576 words: June's 192, the 192
new kinds and the 192 drawn words (`reps_clean.npz`, `reps_fresh.npz`). The shared anchors are the three
96-word anchor lists, 288 anchors, paired by **the dictionaries the forward test's sealed run found**
(`dictionaries_forward.npz`, the pair search's, committed; 0.88, 0.82 and 1.00 right on average). The
receiver's vocabulary beyond the anchors is the other 288 words: 96 of June's in 8 kinds, 96 in 8 new
kinds, 96 drawn at random. Distances are taken in one frame centred on the 288 anchors.

**August bank (A)**: five models, 462 concepts. A seeded draw makes 196 of the lab's 392 anchors the shared
anchors, paired here by the told-nothing search (`telepathy_landmarks.search`, unchanged, hidden orders).
The receiver's vocabulary is the other 266 concepts. Two seeded draws.

For every ordered pair of models, a word is sent as its distances to the sender's anchors and scored
against the receiver's words by June's correlation (`telepathy_lib.decode_scores`, unchanged), through the
found dictionary.

Four readings:

- **name.** The receiver holds all 288 (266) words and picks the best fit among all of them. Chance is 1
  in 288 (1 in 266). In this arm every word sent is one the receiver holds.
- **open.** The receiver holds a seeded random half of the words; the sender sends all of them. For each
  message the receiver's best score among the words it holds is taken. The reading is how well that best
  score tells words it holds from words it does not (the area under the curve: the chance that a held
  word's best score is above a missing word's). Three halvings per pair.
- **gist** (F only). For a sent word the receiver does not hold, from June's words or the new kinds: is
  the word it holds that fits best **of the same kind**? A receiver holds about six words of the sent
  word's kind among 144, so picking at random is right about 0.04 of the time; the run computes that chance
  exactly.
- **teach.** Three models of three different families: a teacher, a learner, a speaker. The learner holds
  half of the words. The teacher sends the other half, and the learner keeps each message, read through
  the teacher-learner dictionary, as its entry for that word. It now has 144 entries of its own and 144
  it was told. Later the speaker sends every word, and the learner picks among all 288 entries. The
  reading is the share of **taught** words the learner picks right when a model it never learned them from
  says them.

Also read, gating nothing:

- each reading with the true dictionary in place of the found one, and June's words, the new kinds and the
  drawn words apart;
- another way to name: the receiver rebuilds the sent word as a point in its own space
  (`run_interpreter`'s arithmetic) and picks its nearest word;
- a cut for "is this word in my vocabulary" that the receiver sets **from the handshake alone**: half of
  the anchors stand in for words, a stand-in with its own entry taken away plays the missing word, and the
  cut is the one that splits the two best. The run reads the balanced accuracy at that cut on the real
  words, and how many held words are both kept and named right;
- teaching's effect on the learner's own words, and the same model on both sides.

## the decision

Means over cross-family ordered pairs (200 on F, 16 on A); for teach, over triples of three different
families.

```gates
{"gates": {"G_ctrl": {"metric": "result.control.ok", "op": ">=", "value": 1,
                      "power_basis": "June's VOID-PIPELINE bar of 0.99: a model sending to itself through the true dictionary sends each word's own profile, so it must name every word; 15 rows on F and 10 on A",
                      "metric_means": "1 if every model, sending to itself through the true dictionary, names at least 0.99 of the words among its whole vocabulary; else 0"},
           "G_name": {"metric": "result.F.name.top1", "op": ">=", "value": 0.5,
                      "power_basis": "chance is 1 in 288, 0.0035; the bar asks that most words are named right with no list shorter than the receiver's whole vocabulary, about 144 times chance; 200 cross-family ordered pairs of 288 words each",
                      "metric_means": "fresh arrays: mean share of the 288 words the receiver names right among all 288 it holds, through the found dictionaries"},
           "G_open": {"metric": "result.F.open.auc", "op": ">=", "value": 0.8,
                      "power_basis": "0.5 is a receiver that cannot tell a word it holds from one it lacks and 1.0 one that always can; 0.8 is fixed here as the least that would let a receiver say 'I do not have this word' with any use; 600 pair-halvings of 144 held and 144 missing words",
                      "metric_means": "fresh arrays, the receiver holding a random half of the words: mean over pairs and halvings of the chance that a held word's best score is above a missing word's best score"},
           "G_gist": {"metric": "result.F.gist.same_kind", "op": ">=", "value": 0.5,
                      "power_basis": "picking a held word at random is right about 0.04 of the time; the bar asks for the right kind more often than not; about 96 missing words with a kind per halving, 600 halvings",
                      "metric_means": "fresh arrays: for sent words of June's or the new kinds that the receiver does not hold, the share whose best-fitting held word is of the same kind"},
           "G_teach": {"metric": "result.F.teach.taught_top1", "op": ">=", "value": 0.5,
                       "power_basis": "chance is 1 in 288; the bar asks that most taught words are recognised from a model the learner never learned them from, through two found dictionaries; every ordered triple of three families among fifteen models",
                       "metric_means": "fresh arrays: mean share of taught words the learner picks right, among its 144 own entries and its 144 taught ones, when a third model of another family sends them"},
           "G_bank": {"metric": "result.A.name.top1", "op": ">=", "value": 0.5,
                      "power_basis": "the same bar on a second kind of array (sentence-final states, concepts, five models), chance 1 in 266; 16 cross-family ordered pairs on each of two draws of the anchors",
                      "metric_means": "August bank: mean share of the 266 concepts the receiver names right among all 266 it holds, through dictionaries found by the told-nothing search over 196 shared anchors"}},
 "outcomes": [{"when": {"G_ctrl": false}, "verdict": "INVALID__pipeline"},
              {"when": {"G_name": true, "G_open": true, "G_gist": true, "G_teach": true, "G_bank": true},
               "verdict": "NO_LIST__names_from_its_own_vocabulary__knows_what_it_lacks__gets_the_gist__learns_a_word__bank_too"},
              {"when": {"G_name": true, "G_open": true, "G_gist": true, "G_teach": true},
               "verdict": "NO_LIST__names_from_its_own_vocabulary__knows_what_it_lacks__gets_the_gist__learns_a_word__fresh_arrays_only"},
              {"when": {"G_name": true, "G_open": true, "G_teach": true},
               "verdict": "NO_LIST__names__knows_what_it_lacks__learns_a_word__gist_falls_short"},
              {"when": {"G_name": true, "G_teach": true},
               "verdict": "NO_LIST__names_and_learns_a_word__cannot_tell_what_it_lacks"},
              {"when": {"G_name": true, "G_open": true},
               "verdict": "NO_LIST__names__knows_what_it_lacks__does_not_learn_a_word"},
              {"when": {"G_name": true},
               "verdict": "NO_LIST__names_from_its_own_vocabulary_only"},
              {"when": {}, "verdict": "NO_LIST__does_not_name_without_an_agreed_list"}],
 "smoke_verdict": "INVALID__smoke"}
```

Rows are read in order and the earliest whose `when` holds is the verdict. The receipt's `gates` give every
gate, whichever row is reached.

## what each row would and would not license

- **names_from_its_own_vocabulary**: with no list shorter than everything it holds, the receiver still
  names most words. It licenses "the short agreed list was not what made the handshake work". It does
  **not** license: an open vocabulary (288 or 266 words, all extracted by the lab, the same words the
  sender draws from); a receiver that produces a word; anything about a vocabulary of thousands.
- **knows_what_it_lacks**: the best score separates held words from missing ones at 0.8 or better. It does
  not say the receiver has a working cut: the cut it can set from the handshake is read and reported, and
  is not gated.
- **gets_the_gist**: for a word it lacks, the receiver's best guess is usually a word of the same kind. The
  kinds are the lab's 16 categories; a word outside them (the drawn words) has no kind to get.
- **learns_a_word**: an entry made only of what one model said is enough for the learner to recognise the
  word when a model of another family says it. It does not say the learner can *use* the word for anything
  else, and the entry is a list of distances, not a state inside the learner.
- **bank_too / fresh_arrays_only**: whether naming from the whole vocabulary also clears the bar on the
  bank's concepts.
- **does_not_name_without_an_agreed_list**: a loss, shipped as one. The earlier results then lean on the
  short list more than their write-ups said.
- **INVALID**: no other number is read.

## the author's prior, written before the run

| gate | chance it holds | what the author expects |
|---|---|---|
| G_name | 0.90 | 0.8 to 0.9. Three times the anchors of the forward test help; words from other sets are rarely confused. The new kinds will be lowest |
| G_open | 0.60 | 0.8 to 0.9 pooled. A missing word with close siblings in the vocabulary scores nearly as high as a held one, so the new kinds may read 0.7 and the drawn words near 1 |
| G_gist | 0.80 | 0.6 to 0.9 |
| G_teach | 0.75 | 0.6 to 0.8. Two found dictionaries stand between the speaker's message and a taught entry, and each is wrong in one anchor of six to eight on June's words and the new kinds |
| G_bank | 0.55 | 0.5 to 0.7. At 196 anchors the found dictionaries were 0.73 right in first contact, and the vocabulary here holds 196 former anchors, concepts with close neighbours |
| the top row | 0.25 | |

The handshake cut is expected to be poor: on made-up data it kept and named right only 0.56 of held words
(balanced accuracy 0.77) while the best score itself separated held from missing at 0.99.

## what was seen before this seal

- Everything on main in this folder, on these same arrays. In particular the forward test's receipt and
  its dictionaries: with 96 anchors and the 96 candidate words of one set, pairs read 0.85 to 0.88 on
  June's words, 0.67 on the new kinds and 0.99 on the drawn words. The dictionaries this plan reuses are
  that run's output, so how right they are was known (0.88, 0.82, 1.00). On the bank: first contact's
  full-overlap reading at 196 anchors (0.778 among the 70 candidates) and the interpreter's readings.
- An independent re-check of the forward test, read today, and the corrections it led to.
- Made-up data only: the code check of this runner, described at the end.
- Not seen: any reading with more candidates than one set's 96 (or the bank's 70); any reading in the frame
  of 288 anchors; any open, gist or teach reading; the bank with these 196 anchors or its 266-word
  vocabulary.

## known limits, written before the run

- The receiver's vocabulary is a few hundred words that the lab chose and extracted. In the name arm it is
  the same set of words the sender draws from. Only the open arm gives the two sides different vocabularies,
  and it does so by hiding half of one list.
- No word is produced. The receiver points at an array it holds or says it holds none. Having a model
  *say* a word it was sent, with no list at all, means writing a rebuilt state into the running model; that
  needs the models and a GPU and is not part of this plan.
- The anchors are agreed (three lists on F), and on F their dictionaries come from an earlier run on the
  same arrays.
- A taught entry is the teacher's message, kept. Nothing is changed inside the learner.
- Five and fifteen small models, one lab, one extraction of each array. The drawn words carry most of the
  easy cases; the RESULT gives each word set apart.

## rules for the run

- One run of `python papers/mind-instrument/telepathy-v1/run_nolist.py`, unmodified, writes
  `receipt_nolist.json`. A run that crashes is rerun whole; every draw is seeded. The receipt is committed
  whatever it says.
- Any change to a locked file, a bar, a seed or a split rule is an amendment, sealed with
  `prereg-ci seal --amends` and a `seen` level.
- Anything done between this seal and the run that touches these arrays is written into the RESULT.

## locked files (sha256)

- `run_nolist.py` `80163c0700ef3c4388a7e66aab93aed90ed634f50e1e13cf277ce56b18a0a150`
- `run_interpreter.py` `402a8317c6867fe6be5ed5d83bb41e89807f34ef4340766ff943289da995b829`
- `run_forward.py` `f72a64f00d71cf501e68dab55d3a4e37c82ea2347263903b5c4c32616009fb15`
- `telepathy_landmarks.py` `0d02292e77d8119c459094d51c78b194025930ab66639a09c1be6af9e5d97830`
- `run_landmarks.py` `11c8c2b2d0f4499a004720b290646ec22d626d17766761a15fb007567723aff4`
- `telepathy_search.py` `e9e8cc7028944196ebc953d11ef6c76d6dafb947e4feccca3c0be4c41f6b376c`
- `telepathy_lib.py` `d914d0a63d7d29f105ae8e9ab2dcc52fe850ee137d368c53c5a0e0b2b4859e33`
- `run.py` `2e7bbcf0d93e8a4176403794d9fbe365b82c487cb98034724d92aa6ea068066c`

The arrays: `reps_fresh.npz` `ac4f2ac897cdf78d0478539db3f0d97496196c28c12814ce06d6671db286b27e`, `reps_clean.npz` `31969be7220dcceca56146f080100fc09cc65de2bc165cfe2635cb0614336e91`, `dictionaries_forward.npz` (the receipt records its sha256) and the five August files `run_landmarks.A_FILES` names.

The smoke check behind this seal (`run_nolist.py --smoke`: made-up "models" on two made-up word sets, code
check only) wrote verdict `INVALID__smoke`. On the made-up fifteen-model world, with dictionaries that have 8
of every 96 anchors wrong by construction: name 0.999 of 288, held against missing 0.989, gist 0.995 against
a chance of 0.038, taught words 0.928 (the learner's own words 0.999), the handshake cut's balanced accuracy
0.775 with 0.561 of held words kept and named right. On the made-up five-model bank (100 anchors, 140
words): name 0.978, held against missing 0.846, taught words 0.975. One model on both sides named every word
in all 20 rows. Those numbers test the code paths and say nothing about any real model; the made-up worlds
are far easier than real arrays.
