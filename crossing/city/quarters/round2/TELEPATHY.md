> Note from the session that keeps `quarters/`: the scripts this report names were kept on the laptop and are not in this
> folder. The tests in `cases/` and `holds/` are what to run.

# two real models on the page: check of minds.js, minds.json and the "two" view of line.js (2026-12-30)

Short: the tables are the lab's. The page's receiver names 4,968 of 5,175 (0.960) with 288 shared words; the lab's names 5,015
(0.969) on its full tables with the same shared words. The receiver can not see the word. Six faults, all in what a person is
told or shown. Line numbers are of worlds/line.js unless another file is named. RESULT, PREREG = the two vocab files of the study.

## 1. the tables (tables.py, tables.out.txt)
- minds.py rebuilt from the lab copy: 3,367,525 bytes, identical to the committed minds.json (sha256 a8954789...).
- Two things the lab copy lacks were stood in for (lab.py): `papers/disjoint-worlds/concept_pool.json` and `styxx.mind`
  (96 anchor words and 8 templates). Both came from the page's own word list, so this alone would be circular. It is not:
  the list's hash equals the `set_sha256` the laptop recorded in extract_vocab_meta.json (f768d37e...). No model code was needed.

## 2. the same answers? (score.py, page.js, compare.js and their .out.txt)
How the lab ran it: every ordered pair of two families, each of 5,175 words sent once, all 5,175 the candidates, 288 shared.
The receiver is NOT told which shared word is which; it finds that itself (0.819 right for this pair).
Published: RESULT line 19, "0.953", is the mean of 30 pairs. Receipt, row mamba-1.4b to gemma-3-1b: 0.9418; with the true
matching 0.967; spelling alone 0.2172; shuffled matching 0.0004; chance 0.000193.
**Reproduced:** that whole row, rerun here with the study's code and seeds, equals the receipt in every field.

The page GIVES the receiver the true matching, so its number belongs beside 0.967, not beside 0.942 or 0.953.
Below, all three have the true matching and the page's own order of shared words. Out of 5,175:

| shared | (a) lab, full tables | (b) lab, page's tables | (c) page | a+c right | only lab | only page | both wrong | of those, same word |
|---|---|---|---|---|---|---|---|---|
| 16 | 382 (0.074) | 342 | 349 (0.067) | 283 | 99 | 66 | 4727 | 2577 |
| 32 | 1369 (0.265) | 1290 | 1351 (0.261) | 1151 | 218 | 200 | 3606 | 2125 |
| 64 | 3065 (0.592) | 2941 | 3016 (0.583) | 2776 | 289 | 240 | 1870 | 1168 |
| 96 | 4032 (0.779) | 3888 | 3920 (0.757) | 3782 | 250 | 138 | 1005 | 653 |
| 144 | 4500 (0.870) | 4412 | 4452 (0.860) | 4355 | 145 | 97 | 578 | 377 |
| 192 | 4764 (0.921) | 4685 | 4693 (0.907) | 4630 | 134 | 63 | 348 | 244 |
| 288 | 5015 (0.969) | 4978 | 4968 (0.960) | 4935 | 80 | 33 | 127 | 102 |

Why they differ, tested: (i) rounding (a to b) costs 37 to 144 words. (ii) minds.js differs from telepathy_vocab.py in two
places: the folds are i % 8 where the lab draws them by seed, and 0.003 of the mean is added to the diagonal of the sender's
table (minds.js:15, 17). The lab's receiver with those two changes, on the page's tables, gives **the same answer as minds.js
for all 5,175 words at all seven steps**. Nothing else differs. (a) is 5,015 where the receipt's true matching gives
0.967 because the shared words stand in another order, which changes the folds.
"95 in 100" is right (96.0 over all words).

## 3. can the receiver see the word? No.
By reading. Uses of `mind.`: 98 names; 154 learn(k); 156, 157 (twice), 160 find; 157 sends, for the numbers drawn; 158 open;
162 count, hear(R, sends(x, 288)), word (twice); 166 hear(R, sends(x, R.k)); 168 names; 170 shared; 174 word(h.y).
- `learn` is handed only the number of shared words. `hear` is handed what learn gave and the k distances.
- What learn gave is kept by k (`heardAt`, 153-154), not by word. Heard words start as null (157), are set only from hear (166)
  and drawn only when set (174, 176). The sent word's number (`w.w`) goes only into the count (98), the colour of a right
  answer (174) and the right/wrong count of the random words (162).
By running (see.js, see.out.txt), all 5,175 words at 16, 96 and 288 shared:
- sender's whole table of unshared words set to NaN BEFORE learn: same answer for 5,175 of 5,175; learn and hear touched that
  table 0 times (counted with a getter).
- distances of another word handed over: it gives that other word's answer, 5,175 of 5,175.
- reversed: 3, 3, 2 right. Shuffled: 4, 1, 0 right. Luck gives 1.
- hear reads places 0 to k-1 of the message and nothing else of it.
- the page's own view, run in node with the screen stubbed: with hear made to say "music", the page shows "music" three
  times and "heard 0 of 3". hear is not called before the first step is worked out.
One thing to know: `sends` returns a window into the sender's table, not a copy; its byteOffset is the word's number. hear does
not look at it. `.slice()` at minds.js:25 would make it impossible and not only unused.

## 4. what a person is told
| sentence | verdict |
|---|---|
| 98 "Two real AI models" | supported: extract_sentences.py:59-60. Both small (RESULT 85: no licence for large models); page does not say small |
| 98 "each read once by the lab" | not supported as worded: every word was read in seven short frames and averaged (extract_vocab.py:100, PREREG 142), and the same models were also read for the sentence study (RESULT 8-9). "One extraction" (RESULT 5) is what holds |
| 98 "Mamba sends X's words only as distances from other words" | the distances: supported. "X's words": 5 or 6 picked from what X said (156). Over the city's record, 2,155 of 8,624 different words per saying are on the list |
| 98 "sends each one as distances, and nothing else" | supported for each word. Not said: a table of distances among the 288 is needed first (RESULT 51), and which shared word is which is given here |
| 98 "They share N words. Gemma hears y of n right." | supported, counted live |
| 98 "Gemma heard y of n", "They share all 288 words now." | supported |
| 98 "Of N more words picked at random just now, M came through. It took A for B." | supported: Math.random over all 5,175 (162). One run: 192 of 200 |
| 160 "Write a word first." | fine |
| 160 "They don't have that word / any of those" | FALSE for the 288 shared words, true for the rest |
| 160 "Try a common one, like river, angry or music", 94 "river angry music" | FALSE for river: it is not on the list |
| minds.js:2 "made by different people, in different ways" | supported: extract_sentences.py:59-60; PREREG forward:36 says the mamba family is not a transformer |
| minds.js:2-3 "each was read once by the lab: how far its state for a word is" | "once" as above. The state = last token, layer 31 of 48 (Mamba), 17 of 26 (Gemma), mean of seven frames, centred on the 288 (extract_vocab.py:73-81, 100-109) |
| minds.js:3 "one of them sends nothing but those distances" | not supported: its table among the shared words is used too (minds.js:15) |
| minds.js:3-4 "which of its 5,175 words" | supported: RESULT 19. Said in the comment only |
| minds.js:4 "It is the lab's own receiver (telepathy_vocab.py), worked out again" | nearly: two changes (section 2), rounded tables, matching given and not found |
| minds.js:5 "Nothing here knows the answer beforehand" | supported by section 3 |
| line.js:150-152 (comment) "The words are the residents' own", "every answer is worked out here while you watch" | second supported; first not for "I'll", which becomes "ill" |

Limits the RESULT states and the view does not: it picks from a closed list (81) of 5,175; an average state for a word alone,
not a thought (82); not understanding, and only because somebody built the receiver (84); small models, English, this list (85).
Also unsaid: luck is 1 in 5,175, spelling alone gets 0.217 for this pair. No caption claims against them, but "Telepathy",
"hears" and "came through" stand alone, and nobody can judge "5 of 6" without knowing the list.

Which words: chunks of 6 (the last may be 5) from sayings: lower case, over 2 letters, not in a stop list, on the list; one with
"whale" first. In the city's record: 143 chunks, 818 words, 783 named right at 288 (look.js). Not on the list, or shared: dropped.
If nothing is left the note above shows; if something is left nobody is told.
Also: the list was never cleaned for the public: three crude words are on it. None is in a miss at 288, so the random
words never show one today; someone who types one sees it, and it may be heard at a smaller step (not counted).

## 5. cost (page.js, node v24.13.0 on this PC; there is no phone here and none was tried)
| shared | 16 | 32 | 64 | 96 | 144 | 192 | 288 |
|---|---|---|---|---|---|---|---|
| learn, ms | 11 | 10 | 54 | 80 | 185 | 335 | 941 |
| longest piece without a pause, ms | 1.7 | 0.8 | 2.8 | 3.2 | 5.4 | 11.7 | 50.6 |
| one hear, ms | 0.10 | 0.14 | 0.23 | 0.32 | 0.47 | 0.62 | 1.03 |

Opening: 20 ms. Opened tables 13.3 MB; with all seven steps kept, as the page keeps them, 61.8 MB; plus the 3.4 MB text in
the page. The page allows itself 9 ms a frame (164), but one piece at 288 takes 51 ms here, so a hitch, longer on a slower machine.

## tests (CITY_DIR = the city folder; output beside each)
holds, pass now: receiver (answers without the sender's table), same_as_lab (5,175 words), shown (what is seen is what hear gave).
cases, fail now, each on its own assertion:
1. suggested_words: the page suggests "river", then refuses it. The study held river out on purpose (own_pairs.py CHECK_WORDS).
2. shared_word: "dog" gets "They don't have that word"; both have it.
3. left_out (3 tests): of several words typed, unknown, shared and seventh ones vanish without a word.
4. numbers_drawn: 40 distances are drawn as crossing when 16 or 32 are sent (157).
5. list_length: nowhere in the view is it said that Gemma picks from a list, or how long. A judgement, resting on RESULT 81.
6. apostrophe: "I'll" is sent as "ill". On the record also "neighbour's" to "neighbours", "fire's" to "fires".
mutate.py: six deliberate breakages in a throwaway copy each made a hold fail; with rough mends all six cases pass. In one of
the six (learn reading the sender's rows) the hold failed by a crash and not by its assertion.

## not tried
A real browser, a phone, WebGL. The view ran in node with the screen stubbed. Other pairs, or Gemma sending. Whether a model
run again gives these tables: no model was opened. Nothing outside my folder was changed.
