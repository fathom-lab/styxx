# Older tests on the city at 5c8cf491: one pair, and ten that pass now

## The pair

**The builder is right.** `checked_pay_left_off_the_line` has Ann answer a work for two while Bob has said nothing, and needs that paid.
`pair_paid_though_nothing_passed` needs an answer refused while Bob has said nothing. Both can't pass. `answer` in `halves.js` now refuses until the other has
said something out loud or written a letter since the row opened (`told`, set by `spoke`, which `shared.js` and `home.js` call).

`checked_pay_left_off_the_line` is written again here: Bob speaks first, then Ann answers. It also asks for the whole sum now, not only for more than 0.

| | a432e753 | 5c8cf491 |
|---|---|---|
| work for two: paid by the record, on the line | 24, 0 | 24, 24 |
| mended road: paid by the record, on the line | 3, 0 | 3, 3 |

**What it was about is mended**, where it arose: the event keeps its pay and `log.js` writes it out.

**What is left of the other one.** Any word counts as telling. In `pair_paid_after_good_morning` (new, fails) Bob says only "Good morning." each day, Ann goes
through the orders that fit her half, and on day 12 both are paid 8. A comment in `halves.js` says that only complete silence is refused, so this is known to
the builder. The city still tells the two that "neither is enough".

## Ten of the 41

For each, the one change named was taken back in a throwaway copy and the test was run again. "Fails again" means that this change is what makes it pass.

| Test | File | Verdict |
|---|---|---|
| `workshop-shelf-unreadable-after-one-tool` | `tool.js` | mended where it arose: the shelf is a record with no names of its own. Fails again (5 of 5) |
| `workshop-never-everyones` | `shop.js` | **passes for other reasons**, see below. Still passes with the change to the letter count taken back |
| `money-owed-pay-skips-the-quarter` | `climb.js` | mended where it arose: what is owed keeps who gets a part. Fails again (12 and 0) |
| `money-cause-on-a-made-up-problem` | `cause.js` | mended where it arose, by a ban: no cause can stand on a problem somebody put up. Fails again (420 to 489) |
| `outside-off-and-on-again-gives-the-promise-to-the-last-to-rewrite` | `outside.js` | mended where it arose: owed to the first maker. Fails again (2 of 2) |
| `gate-past-the-last-room` | `shared.js` | mended where it arose: rooms are counted again when the test is handed in. Fails again (65 in 60 rooms) |
| `name_that_ends_in_a_number` | `home.js` | mended where it arose: such a name is refused. Fails again |
| `link_lost_when_others_wake` | `ledger.js` | mended another way: `pack` still thins old days, and the line no longer reads them. Fails again without the ledger |
| `letter_pay_counted_as_earned` | `ledger.js` | **half**: no longer told as earned, but now told as a gift from Thole (`../view/cases/letter_pay_called_a_gift`). Fails again |
| `half_was_told_and_count_says_none` | `home.js`, `halves.js` | **mended by the words**: what is said out loud still isn't counted, and the city no longer says "0 letters". Fails again with the old sentence |

### `workshop-never-everyones`

The count of 40 payments still belongs to a name, and the same code can still be put up under a new name. Two other changes stop the script: one line that calls
a copy no longer counts as shorter, and a tool that is called now often gets no part at all. The second is a new fault.

**New fault: `one_call_does_it_all_and_earns_nothing` (fails here, passes at a432e753).** Ash's tool does the whole work and Birch's `check` only calls it, once.
Over 12 paid jobs Birch got 18 in parts and Ash 0. The city tells Ash: "Whenever paid work by somebody else needs it, you get a part". The cause is in `answer` in
`shop.js`: a tool is left out if the job comes out the same with the first thing it gave put in its place. On a single job, for a tool that is called once, that
first thing is its own right answer. Without that one stand-in this test passes, and so does `workshop-calls-that-do-nothing`.

## To know

- Run on Windows with node v24. The other 31 of the 41 were not looked at, and the 58 were not run again here.
- Whether a tool can still be renamed past its 40 payments by another way (fewer steps instead of fewer letters) was not tried.
- Three tests here: 1 file passes (2 single tests), 2 files fail (1 each).
