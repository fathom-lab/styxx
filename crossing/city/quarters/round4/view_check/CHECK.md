# Check of the tests in `view` and `older`

The code tested is the city at 5c8cf491. I did not write the tests. All in node on Windows: no browser, no server, no port.

## 1. Run again
All 24 files (21 in `view` with the withdrawn ones, 3 in `older`) gave what their `.out.txt` says, apart from times and places in files.
Raw output: `runs/`.

## 2. The failing tests: the city or the test (lines are of `worlds/line.js` unless named)
No test is at fault.

| Test | Verdict | Rests on |
|---|---|---|
| `letter_pay_called_a_gift` | plain fault | `together.js` `read` pays all of it from the city to the fund (12 for each of 7 lines); Thole read one line, the last. `ledger.js` `derive` gives that pay a `to`, and line 105 adds up everything with a `to` as given away: 222 for 138 |
| `zero_leaves_for_an_idea` | plain fault, not on the saved city (no idea there was dropped) | `seq.js` sets `amt` to 0 and keeps `to`; the drawing of what leaves, in `under()`, asks for `to` only and writes `String(it.amt)` |
| `by_the_end_288` | plain fault, on a young city only | 102 writes "and 288 by the end" for every K under 288; 168 gives K by the day alone |
| `nothing_was_sent` (2) | plain fault, not on the saved city (all 222 stretches send a word) | 112: the last caption is given for a score of 0 of 0 too |
| `grey_dots` | judgement | dots and misheard words are both ink 0 in `under()`, and 102 explains grey only as misheard |
| `left_out` (2) | judgement | 171 counts sent words only, and 112 and 102 don't say so. "Each word it knows" in 102 is a hint |
| `heard_under_another_word` | judgement | the sliding is meant (the comment in `under()`: "falls a little behind"); the fault is its size, 495 of 2,290 |
| `right_words_in_grey` | judgement | ink 9 is #4a4f57, a grey; right words are clearly darker than misheard ones |

## 3. Can they fail, can they pass
In a throwaway copy (removed) every file first gave the same as before. Then one thing was changed at a time: `vary.js`, `vary.out.txt`.
- 16 breakages: every file in `holds/`, and every single test in it, failed at least once. None guards nothing.
- `numbers_drawn`: its first three tests still pass when the numbers come from beyond the K sent. The fourth catches that.
- One mend for each of the 8 cases made it pass. `letter_pay_called_a_gift` and `gifts_add_up` stop with a TypeError, and not with a
  plain message, if the words "gave N more away" are changed or go. A mend in other words needs that pattern changed.

## 4. The older tests
The builder is right about the pair: the old `checked_pay_left_off_the_line` needs pay while the other has said nothing, and
`pair_paid_though_nothing_passed` needs it refused. At 5c8cf491 the first fails (1 of 2) and the second passes.
The rewritten test fails at a432e753 (24 against 0, 3 against 0) and passes here; with the two changes that keep the pay taken back it fails again.

All ten verdicts are borne out. Each named change was taken back and the test failed again, except `workshop-never-everyones`:
it passes with either of its two changes alone, and fails with both taken back (24 where it should be 0). So each is enough by itself.
For the shelf test, 5 of 5 fail with the old `tool.js`. If the shelf is only made an ordinary record, 2 of 5 fail.
The new fault in `one_call_does_it_all_and_earns_nothing` is the city's (`shop.js` `answer`, `m.first.get(u)`): it passes at a432e753, and here
without that stand-in, and `workshop-calls-that-do-nothing` passes too then. A plain fault: the city promises the part.
`pair_paid_after_good_morning` is a judgement: a comment in `halves.js` says that what is said out loud "may be about anything".

## 5. Changed (only `view/VIEW_TESTS.md`; no test was changed or withdrawn)
1. `zero_leaves_for_an_idea` added to the cases that don't happen on the saved city.
2. The sliding in `heard_under_another_word` is meant: said again, as in the notes for a432e753.
3. `numbers_drawn`: which of its four tests notices numbers from beyond the K.
4. "Can they fail": the second round of breakages and mends, now for all files.

The totals and the comparison with a432e753 were worked out again and agree: one stretch fewer (Hob, day 15, 37 words), 800 and 222.

## 6. Not for a public repository
No absolute path, account name, pass or e-mail address found. One word that the lab keeps out of its own texts stands on line 15 of all 21 test files in `view`, as the id of an
element of the city's own page. The lead left it there: it is the page's own name for that element.
In `older` it stands for the game's own record: `checked_pay_left_off_the_line` lines 1, 18, 20 and `one_call_does_it_all_and_earns_nothing` line 7.

## Not checked
A real browser, a phone, night colours, Linux. Whether `minds.js` agrees with the lab's receiver. The other 31 of the 41 older tests.
Renaming a tool past its 40 payments: read only.
