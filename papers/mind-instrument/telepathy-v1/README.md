# telepathy v1

Nine studies, and one more sealed plan (the eighth, a forward test) waiting on an extraction, of the lab's June "telepathy" protocol (`../PREREG_telepathy_v0_2026_06_10.md`): a new word is
sent from one language model to another as its 96 distances to the sender's anchor words, through a
dictionary found without labels.

| file | what it is |
|---|---|
| `PREREG_telepathy_v1_2026_12_21.md` | the sealed plan of the study that ran here: does the word cross or only its kind, is the wall the search or the criterion, and does a network of ten models agree on a better dictionary than pairs find |
| `telepathy_lib.py`, `run.py` | the locked code, numpy only; `run.py` re-derives June's 90 rows before it reads anything else |
| `receipt.json`, `RESULT_telepathy_v1_2026_12_21.md` | the run and what it says (added after the seal) |
| `PREREG_telepathy_v1_search_2026_12_21.md` | a third sealed plan, written after the first study ran: does a two-level search (kinds first, then words) get past the wall the first study measured |
| `telepathy_search.py`, `run_search.py`, `receipt_search.json`, `RESULT_telepathy_v1_search_2026_12_21.md` | its locked code (numpy only), the run and what it says |
| `PREREG_telepathy_v1_landmarks_2026_12_21.md` | a fourth sealed plan: a search that is told nothing about the word set, on the June words and on the larger August bank of `papers/disjoint-worlds` |
| `telepathy_landmarks.py`, `run_landmarks.py`, `receipt_landmarks.json`, `RESULT_telepathy_v1_landmarks_2026_12_21.md` | its locked code (numpy only), the run and what it says |
| `PREREG_telepathy_v1_vote_2026_12_21.md` | a fifth sealed plan: can the network of models correct its own dictionaries by vote, tell which pairings to trust, and notice a model that holds other words, with no labels |
| `telepathy_vote.py`, `run_vote.py`, `receipt_vote.json`, `RESULT_telepathy_v1_vote_2026_12_21.md` | its locked code (numpy only), the run and what it says |
| `made_up_vote.py`, `made_up_vote.txt` | the vote on made-up networks, and a dropped arm: searching again and comparing cannot tell a right dictionary from a wrong one |
| `PREREG_telepathy_v1_hub_2026_12_21.md` | a sixth sealed plan: is a crowd of models a better interlocutor than any one of them; a new model joins a hub built with no labels by models of other families |
| `telepathy_hub.py`, `run_hub.py`, `receipt_hub.json`, `RESULT_telepathy_v1_hub_2026_12_21.md` | its locked code (numpy only), the run and what it says: one gate of three passed |
| `dictionaries_landmarks.npz` | the 110 dictionaries of `receipt_landmarks.json` as the hub run found them again (keys `J|sender|receiver`, `A|sender|receiver`) |
| `made_up_hub.py`, `made_up_hub.txt` | the hub on made-up networks: a dropped way of building it, the ceiling under true dictionaries, and the build the plan uses |
| `made_up_landmarks.py`, `made_up_landmarks.txt` | that search on made-up word sets, including one with no groups, where it fails |
| `checks_after_run.py`, `checks_after_run.json` | two checks made after the search's run, outside its plan |
| `PREREG_telepathy_v1_clean_reps_2026_12_21.md` | a second sealed plan: June's gate on arrays re-extracted without the bare-word template; run once, on a machine with the ten models |
| `extract_reps_clean.py` | the locked extractor for that plan; needs torch, transformers and the ten models; never run against a model by its author; on the run machine, run on gpt2 alone as a check and then once on all ten for the receipt below |
| `reps_clean.npz`, `extract_meta.json`, `receipt_clean_reps.json`, `RESULT_telepathy_v1_clean_reps_2026_12_21.md` | that run: the clean arrays, the extraction record, the receipt and what it says (added after the seal) |
| `checks_after_clean_run.py`, `checks_after_clean_run.json` | checks made after that run, outside its plan: the differences from June's arrays, the two array files against each other, the hashes, and the two gate readings by another route (June's own code for the dictionary and top-1) |
| `PREREG_telepathy_v1_clean_searches_2026_12_21.md` | a seventh sealed plan, written after the clean re-extraction ran: do the told search, the told-nothing search, the vote, its certificate and the impostor reading hold on the clean arrays |
| `run_clean_searches.py`, `receipt_clean_searches.json`, `RESULT_telepathy_v1_clean_searches_2026_12_21.md` | its runner (the locked job functions and seeds of the June-array runs, numpy only), the run and what it says: all six gates passed |
| `PREREG_telepathy_v1_forward_2026_12_22.md` | an eighth sealed plan, **not run yet**: a forward test. Six models of families the study never held (one is not a transformer) and two word sets this work has never read (new kinds; words drawn by seed from the lab's recorded pool), with the pass lines and a fixed impostor line written before any of it is extracted |
| `fresh_words.py` | the two new word sets and the rule that built them (locked) |
| `extract_reps_fresh.py` | the extraction for that plan (locked): the locked extractor's model loop over sixteen models and three word sets; needs torch, transformers and the models; never run against a model by its author, and the six new repositories were named from memory and are unchecked |
| `run_forward.py` | the scoring for that plan (locked, numpy only); it waits for `reps_fresh.npz` and `extract_fresh_meta.json` |
| `PREREG_telepathy_v1_contact_2026_12_22.md` | a ninth sealed plan, first contact: the two models no longer hold the same anchor words. Each holds half of them, sharing all, half or none, and nothing says which; the handshake is unchanged |
| `run_contact.py`, `receipt_contact.json`, `RESULT_telepathy_v1_contact_2026_12_22.md` | its runner (locked, numpy only, committed arrays), the run and what it says: one result gate of four. With no anchor word in common a word crosses on the August bank (0.267, chance 0.014) and not on June's short list |
| `made_up_contact.py`, `made_up_contact.txt` | first contact on made-up data before the seal, and a dropped arm: a soft coupling in place of the hard pairing |
| `PREREG_telepathy_v1_rows_back_2026_12_22.md` | a tenth sealed plan, frozen before any mixture of the two array files was scored: which of June's rows, put back alone, are enough to undo at least half of the rise from June's arrays to the clean ones. June's rows are put back for some rows only and v0's reading is taken again; no model and no download |
| `run_rows_back.py` | the runner that plan locks: it scores the two known sets, and only if they give the two receipts back does it copy rows between the two committed array files and score each mixture as `run.py` scores arrays |
| `build_one_token_masks.py`, `one_token_masks.json` | which bare-word inputs are one token alone, by the ten tokenizers; built once before that plan was frozen and locked by it. The builder needs transformers and the tokenizers in the local cache, and is not part of the run |
| `rows_back_before_the_seal.py`, `rows_back_before_the_seal.txt` | what had been computed from the two known sets before that plan was frozen: the row lists against the groups the arrays show, the runner's control, the spread of the known rise over probe words and over pairs of models, and where the known rise sits among pairs, start-token classes and models. Not locked; gates nothing |
| `rows_back_rule_on_made_up_worlds.py`, `rows_back_rule_on_made_up_worlds.txt` | that plan's table read on made-up arrays where the answer is known, made before the plan was frozen. Not locked; gates nothing |
| `receipt_rows_back.json`, `RESULT_telepathy_v1_rows_back_2026_12_22.md` | the run and what it says (added after the seal): with every other row clean, June's values in the position-0 rows are enough to undo at least half of the difference between 0.1441 and 0.2000 (share 0.998), and June's values in all the other rows together are not (share 0.093); the two shares sum to 1.091. It does not say why, and it cannot tell position 0 from the particular words those rows are |
| `checks_after_rows_back_run.py`, `checks_after_rows_back_run.json` | checks made after that run, outside its plan: the gated numbers again from the receipt's hit tables by separate code, the two gated sets built again from the arrays by another route, the plan's table read again, and, added after the receipt had been read, each gated set beside the known set it reads nearest to, pair by pair |
| `dropped_arms.py`, `dropped_arms_made_up_data.txt` | two other dictionary finders tried on made-up data only and dropped before the seal, and every made-up-data number the plan names |

## re-running the sealed study

No model and no download. About a minute and a half on one CPU core:

```
python papers/mind-instrument/telepathy-v1/run.py --out /tmp/receipt_again.json
python -m pytest tests/test_telepathy_v1.py -q
```

`run.py` refuses to overwrite `receipt.json`; give it another path. The draws are seeded, so a rerun under the
same numpy should print the same receipt apart from its timing.

## re-running the searches and the vote on the clean arrays

No model and no download. About 15 minutes on 4 CPU cores:

```
python papers/mind-instrument/telepathy-v1/run_clean_searches.py --out /tmp/receipt_clean_searches_again.json
```

## re-running first contact

No model and no download. About 25 minutes on 4 CPU cores:

```
python papers/mind-instrument/telepathy-v1/run_contact.py --out /tmp/receipt_contact_again.json
```

## running the forward test (not run yet)

On a machine with the models, with LF line ends kept (`git -c core.autocrlf=false`):

```
python papers/mind-instrument/telepathy-v1/extract_reps_fresh.py --check       # do the six new models load? writes nothing
python papers/mind-instrument/telepathy-v1/extract_reps_fresh.py --out DIR     # sixteen models, once
```

The check downloads the six new models (about 25 GB by the author's estimate; unchecked). At least 4 must
load; none is substituted. Copy `DIR/reps_fresh.npz` (about 30 MB) and `DIR/extract_fresh_meta.json` into
this folder and commit them as written, whatever they hold. Then, anywhere, numpy only, about an hour on 4
CPU cores:

```
python papers/mind-instrument/telepathy-v1/run_forward.py --cache /tmp/forward_cache
```

It writes `receipt_forward.json` and `dictionaries_forward.npz`. Commit both whatever the verdict.

## running the second study

On a machine with the models (the two Llama-3.2 repositories and gemma-2-2b-it are gated):

```
python papers/mind-instrument/telepathy-v1/extract_reps_clean.py --out DIR --only gpt2     # a first check
python papers/mind-instrument/telepathy-v1/extract_reps_clean.py --out DIR
python papers/mind-instrument/telepathy-v1/run.py --reps DIR/reps_clean.npz --extract-meta DIR/extract_meta.json \
    --prereg papers/mind-instrument/telepathy-v1/PREREG_telepathy_v1_clean_reps_2026_12_21.md \
    --out papers/mind-instrument/telepathy-v1/receipt_clean_reps.json
```

Commit `receipt_clean_reps.json`, `extract_meta.json` and `reps_clean.npz` whatever the verdict.

It was run on 2026-12-21 (`RESULT_telepathy_v1_clean_reps_2026_12_21.md`). `run.py` refuses to write over a
file that exists (it says so only at the end of the run) and the extractor overwrites its two outputs
wherever it is pointed, so a rerun gives `--out` a path that does not exist yet and the extractor another
DIR. Given `--reps`, `run.py` does not re-derive June's rows. On Windows the checkout has to keep LF line
ends (`git -c core.autocrlf=false`): the receipts name the code by the sha256 of its bytes.

## running the rows-back plan

No model and no download: numpy and this checkout's styxx package, a minute or two on one CPU core. As for
the clean run, on Windows the checkout has to keep LF line ends (`git -c core.autocrlf=false`): the plan
locks its files by the sha256 of their bytes. With converted line ends in the three locked text files that
`.gitattributes` does not pin (`run.py`, `telepathy_lib.py`, `receipt.json`) the runner refuses to start,
naming them (`--prefreeze` does not refuse there: its control shows `locked_files_are_the_plans` false and
`ok` 0), and the two tests that start the runner are skipped.

The plan's one run is done, and `receipt_rows_back.json` is committed as the runner wrote it, as the plan
requires whatever the verdict. So the plan's own command now refuses to start: the runner does not rewrite
a receipt. To score the committed arrays again, give `--out` a path that does not exist yet; the output is
the receipt again apart from its timing. The middle command repeats the checks made after the run and
rewrites `checks_after_rows_back_run.json` in place.

```
python papers/mind-instrument/telepathy-v1/run_rows_back.py --out /tmp/receipt_rows_back_again.json
python papers/mind-instrument/telepathy-v1/checks_after_rows_back_run.py
python -m pytest tests/test_telepathy_v1_rows_back.py -q
```

Without `--smoke` or `--prefreeze` the runner scores nothing and writes nothing if the file it would write
exists, if a locked file is not the bytes the plan lists, if the row lists do not fit
`extract_meta.json` or lack a model, if an array file lacks a model or does not hold 192 finite rows for
it, or if the plan's table cannot read its receipt. It scores the two known sets (`clean`, `june`) before
any other and builds no mixed set unless they give the two receipts back. `--prefreeze`
scores the two known sets only and writes nothing. `--smoke` scores all eight sets of made-up arrays, takes
the two draws, reads the table and writes a smoke receipt that is not committed; it does not hold the two
known sets to the receipts and does not check the row lists or the locked bytes. The two flags are not
given together, and with `--smoke`, `--out` is never pointed at `receipt_rows_back.json`.
