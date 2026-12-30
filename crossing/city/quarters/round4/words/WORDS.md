# The line's words, read by the two models (2026-12-30)

The page showed dots under most words of the line, because the study's list of 5,463 words has no numbers for them. The builder
wrote `worlds/read_words.py` to read those words with the same two models, and it needs a machine with a GPU. The owner said yes,
and it was run on this lab's laptop.

## What was run

- `read_words.py` as it stands at the builder's commit 20b1aa83, unchanged: first with `--check`, then with `--out`.
- Mamba 1.4b and Gemma 3 1b from the laptop's cache, with the libraries set to work offline. Nothing was downloaded.
- NVIDIA GeForce RTX 4070 Laptop GPU, torch 2.5.1+cu121, transformers 4.57.3, Python 3.12.10, Windows (`machine.txt`).
- The run's own output is `run.txt`.

## Result

- `line_words.npz`: 694 words, and for each word and each model its distance to the 288 shared words. Distances only, no states.
- The script reads the 288 shared words again and compares them with the study's committed numbers. The furthest difference was
  0.0000 for both models. Gemma took 18 seconds and Mamba 26.
- `python worlds/minds.py OUT` with no extra file gave the committed `minds.json` byte for byte on this machine. With
  `line_words.npz` as the extra file it wrote 3,773,195 letters: 6,157 words with numbers, up from 5,463. Every one of the 694
  words in `line_words.txt` has numbers then.
- `line_words.txt` holds words with their apostrophe ("i'll", "we'll", "fire's"), so "I'll" is read as itself and not as "ill".

## What the page then shows

Counted on the saved city with the page of 20b1aa83 run in node, once as it is and once with the new numbers put into a copy
(`view_before.tsv`, `view_after.tsv`; the counts with the new numbers are what `../view/holds/stage_follows_the_day` prints when
it fails, kept in `guards_with_new_numbers.txt`):

| Shared words | heard right, of words sent: before | with the new numbers |
|---|---|---|
| 16 | 27 of 595 | 36 of 2,711 |
| 32 | 50 of 153 | 79 of 739 |
| 64 | 84 of 140 | 173 of 688 |
| 96 | 103 of 142 | 235 of 698 |
| 144 | 425 of 488 | 866 of 2,130 |
| 192 | 512 of 577 | 1,159 of 2,596 |
| 288 | 195 of 198 | 496 of 915 |
| all | 1,396 of 2,293 | 3,044 of 10,477 |

- Nearly every word then has a heard word under it. Words that get dots fall from 8,588 to 404. The 404 is worked out from the
  counts above and was not counted by itself: by the tests' reading of the page they are shared words that are not shared yet at
  that point of the line.
- The share heard right still rises at every step, so "it gets better as you go" stays true.
- The share itself falls: from 61 in 100 to 29 in 100 over the whole line, and from 98 to 54 in 100 at the last step. Most of the
  new words are small common ones ("a", "about", "above"), and the receiver names those right much less often than the study's
  words.
- This is one saved city and one pair of models. It is a count for the page and no part of the study.

## Three things to know before taking the file in

1. Four guards in `../view/holds` hold fixed counts or the old state, and fail once the numbers are in, as they should:
   `words_without_numbers`, `count_is_what_is_shown`, `heard_is_what_was_named`, `stage_follows_the_day`. A fifth, `apostrophe`,
   fails because "I'll" is then sent, as "i'll". They need new numbers at that point.
2. Two of those failures show things that were not looked into (the messages are in `guards_with_new_numbers.txt`). Under one stretch two heard words come out as one run of
   letters ("important" and "ratified"), and at one place the caption counts 35 words where 36 are drawn (Eleven, day 0). Either
   may come from the tests' stand-in for the browser and not from the page.
3. With transformers 4.57.3 the loader of Gemma's tokenizer asks the hub one question even when it is told to use local files
   only. Offline, `read_words.py --check` stops there. `run_read_words.py` in this folder runs the builder's script as it is and
   skips that one question, whose answer for this model is no.

## Not done

- The page with the new numbers was not looked at in a browser. With a heard word under nearly every word the line under the
  line is much fuller, and `../view/cases/heard_under_another_word` already shows heard words that start past the end of their
  own word.
- Whether the counts for the study's own words change, now that the receiver has 694 more words to choose from, was not
  separated out.
