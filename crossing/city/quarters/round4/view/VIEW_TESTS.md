# What the second model hears, under the line: tests of the view, at 5c8cf491

The code tested is the city at 5c8cf491. These are the 17 test files written for a432e753, brought over, and 4 new ones. The page is put together by the
city's own `build.js` and run whole in node, with the browser stood in for. No browser and no graphics card were used.
**This file does not say that the view holds.**

## In short

- None of the six faults found at a432e753 is mended. All six files fail on the same assertions as before.
- All nine guards hold (9 files, 15 single tests).
- New: 2 files that fail and 2 that pass, all about what the page now says of money and of the day played back.

## What changed in the page

- `under()`, `known2`, `score`, `shareOf` and the texts "Another AI hears it underneath", "Underneath is what another AI hears" and "Who hears it?" are the same
  as before. One call was added: `sent(A)` draws the words that fly between agents, in the same drawing as what is heard.
- The last day is played back when nobody touches the page, with a line of its own at the top (`#tag`).
- The gold is told in other words: "Their checked work paid 800 credits, part of it to the fund they share. They gave 222 more away."
- Credits that came back from an idea have a caption of their own.
- `seq.js` takes what was said and paid from `ledger.js`. A thing said twice in a row by one agent on one day is on the line once.

## What was changed in the tests

1. In all 17, the stand-in for a piece of the page got `setAttribute` and `append`, which the page now calls. That was the TypeError.
2. `gifts_add_up` looks for "gave N more away" where it looked for "given N away".
3. Fixed totals. Hob's words of day 15 (37 words) stood on the line twice and now stand there once: 223 stretches are 222, 2,300 heard words 2,293, 8,618
   dotted 8,588, 1,401 right 1,396, and 108/149 at the fourth stage 103/142. The gifts are 172 to the fund and not 88, see `letter_pay_called_a_gift`.
4. `list_length` takes the last stretch, and not number 222, which is gone.

What each test asserts is otherwise as it was.

## Tests that fail (`cases/`): 8 files, 10 single tests

| File | What a person sees wrong | Values |
|---|---|---|
| `right_words_in_grey` | "Grey is misheard", and Bodkin's right words are grey too | all 53 are #4a4f57 (channels 13 apart; a misheard word's are 18) |
| `grey_dots` | "Grey is misheard", and most grey is dots nobody explains | 51 of 56 words have grey dots where 5 of 5 were right |
| `heard_under_another_word` | a heard word starts past the end of its own word | 495 of 2,290; "television", heard for "tower", starts under "to" |
| `left_out` | a count leaves words out and does not say so | "5 of 5 words right" for a stretch of 56 words |
| `by_the_end_288` | 288 is promised on a line too young for it | saved city as of day 12: promised 288, used 96 |
| `nothing_was_sent` | "what another AI hears" where nothing was sent | "Dog rain apple": 0 sent, the same three words underneath |
| `letter_pay_called_a_gift` (new) | the page says more was given away than was | page 222, record 138. The other 84 the long letter paid straight to the fund; the page says Thole "gives 84 credits" |
| `zero_leaves_for_an_idea` (new) | a gold 0 leaves the line where credits came back | caption "put 9 credits behind idea 1, and got them back", drawn: "0" |

`by_the_end_288`, `nothing_was_sent` and `zero_leaves_for_an_idea` don't happen on the saved city as it is (no idea there was dropped with credits behind it).
The sliding in `heard_under_another_word` is meant: a comment in `under()` says that what is heard "falls a little behind after a long mistake". The fault is how far it goes.
`grey_dots` and `left_out` look for certain words in the page's text, so a
mend in other words may need the pattern widened. `letter_pay_called_a_gift` comes from the mend of an older fault: the 84 used to be told as earned by Thole.

## Tests that pass (`holds/`): 11 files, 17 single tests

| File | What it guards |
|---|---|
| `heard_is_what_was_named` | 2,293 heard words are the ones the receiver names, 115 are shared words as said, 8,588 have dots |
| `count_is_what_is_shown` | the caption's N and M equal what is drawn, along all 222 stretches (1,396 of 2,293 right) |
| `shown` | nothing before it is worked out; a wrong answer is shown and counted wrong; only distances are handed over |
| `stage_follows_the_day` | the K on the screen is the K used; right by stage 27/595, 50/153, 84/140, 103/142, 425/488, 512/577, 195/198 |
| `numbers_drawn` | every number drawn is one of the K sent. Only the fourth test in it notices numbers from beyond the K; the first three see values only |
| `gifts_add_up` | 222 told = 172 to the fund + 40 seen to arrive + 10 for Noon. It checks the page against itself, not against the record |
| `words_without_numbers` | all 694 words of `line_words.txt` get dots, are not sent and not counted |
| `apostrophe` | "I'll" is not taken for "ill" |
| `shared_word` | a shared word is copied once shared, weaker, never sent or counted |
| `idea_money_that_came_back` (new) | credits back from an idea are told as that, and are not in the sum given away |
| `thrown_words_are_not_heard` (new) | words flying while a day is played back are not left under the line, and don't change the count |

## Withdrawn (`withdrawn/`): 2 files

`first_ones_ink` and `list_length`, for the reasons at their tops. Both still fail when run. Neither shows a fault of the page.

## Can they fail, can they pass

In a throwaway copy, one breakage of the city made `thrown_words_are_not_heard` fail and two made `idea_money_that_came_back` fail. One mend each made the two
new cases pass. A second reader did this again at 5c8cf491, for all
files: 16 breakages, at least one for each guard, made every single test in `holds/` fail at least once, and one mend for each case made every
single test in `cases/` pass.

## Not tested

A real browser, a phone, how grey looks to an eye, night colours. The page growing from its server while someone reads it. The other texts of the played-back
day. Whether `minds.js` agrees with the lab (round 2 has tests for that). Linux. No model was opened.

## Running

From the folder the test is in, with `CITY_DIR` set to the city's folder: `node --test --test-force-exit --test-reporter=tap NAME.test.js`
