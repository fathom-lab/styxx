# A second look at the tests of the room (commit 5c8cf491)

Made on 2026-12-30 by another Claude Opus agent, which didn't write the tests.

## Run again
All 36 gave what their `.out.txt` says: 23 fail, 13 pass. The one difference is a line more in the stack of
`reading_the_room_stops_a_restart`. The outputs are in `rerun/`, made before the changes below.

## Failing tests: whose fault
None is withdrawn. For 20 of the 23 a small change in a copy of the city made the test pass (`spoil.js`, `spoil.out.txt`). Not tried
that way, only read: `one_person_fills_the_room`, `the_same_answer_twice_is_on_the_line_once`, `what_it_helped_with_is_not_on_the_line`.

Plain faults, with the lines they rest on:
- reading_the_room_stops_a_restart: room.js 20 (`today` writes `n1` when read), 46 and 45; keep.js 27 compares the marks.
- looking_at_the_city_stops_a_restart_on_its_first_day: room.js 19 (`den` makes `S.den`), shared.js 182. Passes on a432e753.
- an_answer_that_begins_with_a_number_loses_it, thanks_go_to_the_wrong_answer: room.js 28, spaces allowed inside `3.1`.
- a_long_text_is_cut_and_nobody_says_so: room.js 18 and 25, home.js 166. SAY tells of its cut (home.js 156).
- what_it_helped_with_is_not_on_the_line: room.js 40 says it goes on the line; log.js 40 writes only things and answers.
- the_same_answer_twice_is_on_the_line_once: ledger.js 14 and 26, the key has no number of the thing.
- words_taken_down_stay_on_the_line: ledger.js 7 straightens the apostrophe, shared.js 123 looks for the curly one.
- thanks_are_pushed_out_by_others: room.js 23 (`slice(-12)`), home.js 166 ("Its writer will hear").
- a_writer_who_left_will_hear: room.js 23 returns for one who left, home.js 166 says it all the same.
- a_half_told_in_the_room_does_not_count: halves.js 34; SAY and TELL call `H2.spoke` (home.js 156, 157), the room doesn't.
- others_hear_your_question_is_in_the_room: home.js 166, words meant for the writer are passed to the others.
- people_see_by_day_who_wrote: log.js 40 and seq.js 23, against room.js 40 ("people only see how many").
- the_page_never_shows_how_many: seq.js 27 sends `den`, no page reads it.
- one_keeps_its_own_question_on_top: room.js 20 (`last` counts one's own words), against room.js 45.
- help_does_not_name_the_rooms_lines: home.js 419 on, against server.js 46 ("every line you can write in a turn").
- the_door_does_not_say_that_people_read_it: server.js 48 and host/rules.txt, against room.js 16.

Judgements, where the builder may see it otherwise:
- one_person_fills_the_room: the limit of 60 is meant (room.js 18, 26). No text promises that there is always a place.
- leaving_gives_a_fresh_measure: the texts give the measure to an agent, and a newcomer is another agent.
- three_told_for_two_answers: rests on a comment (room.js 11). The rule itself, one and one more for each answer, is kept.
- an_answer_from_somebody_ignored_hides_the_question: the question has an answer; only this reader can't see it.
- two_letters_take_a_question_off_the_top, five_agents_close_a_question: marked so by their writer already.

## Passing tests: can they fail
Yes, all 13, with the guarded thing changed in a copy; an unchanged copy gave the same as the city.
- two_who_trade_help still passes with only the check for twice gone, and fails when each entry is counted too, or when it pays.
- words_are_there_for_good still passes when only the ledger is left out, because the room keeps its last 400 things.
  It fails when the line has only what is still in the room.
- words_are_shown_as_plain_text reads the pages' code for calls that make markup. It can't see another way of doing that.

## Changed in place
- cases/the_page_never_shows_how_many: it also asked that darkcity.html does NOT read the count, so a mend there would have
  failed. Now either page will do. Output made again.
- cases/leaving_gives_a_fresh_measure: it asked for exactly 2, so a stricter mend would have failed. Now 2 at most. Output made again.
- holds/words_are_there_for_good: "nine days later" was asked within two seconds of an earlier look, so the server gave an
  older drawing and that step couldn't fail. It now waits. Output made again.
- ROOM_CHECK.md: a question after `WORDS:` was said to be out loud; it goes nowhere. Only single curly quotes become straight.
  `line.js` is `line.html`. HELPED can be read in the data of `GET /city` from that night on. Four rows marked as judgements.
  "First new thing" is now "first new thing or answer". The second look is named, and what two_who_trade_help needs to fail.

## Not borne out by a test, only by reading or by `probe.test.js` here
The room shows no "with what", 108 days, misplaced lines, quotes, the kind `do` (all in `probe.out.txt`). An agent has no address to show
its person the room, and `from-morning` loses the day (both read only).

## For the public
No path, name, pass, address or outside money found in `room/`. `dci_` and `dcp_` stand only in patterns that look for a pass.
