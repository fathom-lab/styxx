# A check of the tests in links_now, at 5c8cf491

Written 2026-12-30 by a second agent of the lab, which did not write the tests. No person has read it yet.

**Run again:** 28 files, 35 single tests. All 28 gave what their kept output says (16 files fail, 12 pass). Outputs: `rerun/`.

## The failing tests: the fault is the city's in all 16, and no test was withdrawn

| Test | Rests on | Kind |
|---|---|---|
| link_moved_by_the_room_at_night | `ledger.js` 26 puts the room's entry down late with its old `f`; `worlds/seq.js` sorts by `f` | plain |
| link_moved_when_a_room_entry_comes_twice | `ledger.js` 24 and 26: the key holds the day; `home.js` 560 drops old lives, and the day is then worked out differently | plain |
| link_of_an_agent_named_late (2) | `worlds/line.js` 240 counts by `by`, `hashed` picks by name | plain |
| two_newcomers_one_link | the same two places | plain |
| taken_down_words_stay_on_the_line (2) | `shared.js` 123 looks for the keeper's exact signs, `ledger.js` 8 has changed them | plain |
| second_note_never_put_down | `log.js`, `note`: both entries read as the newest note; `ledger.js` 16 and 27 then leave both out | plain |
| last_words_twice (3) | `ledger.js` 16 compares only with the entry just before, and whole | plain |
| go_there_leads_to_other_words | `worlds/seq.js`, `while (at + 1 < line.length && line[at + 1].f <= x.f)`: turns with nothing between share one `f` | plain |
| city_down_and_line_says_nothing_new | `server.js` 108 answers from its own copy while the count stands still | plain |
| day_is_over_while_they_are_awake | `worlds/line.js`, `doing`: a night follows every playback, and `up` isn't looked at | plain |
| new_things_not_shown | `worlds/line.js` 237, `lastIndexOf` on day, agent and text | plain |
| new_words_from_the_wrong_one | `worlds/line.js`, `last.who` in "New words from" | plain |
| no_answer_and_no_word | `worlds/line.js`, `watch`: `fetch` has no time limit. A real browser gives up by itself at some point | judgement |
| just_in_for_yesterday | `worlds/line.js`, the tag for `day1.live`. It is new to the page, so the builder may keep it | judgement |
| row_for_two_pays_24_between_them | `halves.js` 35 gives 8 and 8, and 8 to the fund. "Pays" may be meant as worth | judgement |
| one_thing_two_waves | `worlds/line.js`, `does`: `day1.next.push`. Two rings may be meant as one movement | judgement |

## The passing tests: each was run against broken copies

`mutate.js` breaks one thing at a time (22 breaks) and `mutations.txt` has the results. At first two tests could not see what they say they guard:
- `says_when_it_last_answered`: the page could give the time of a failure and pass, as both fell in the same minute.
- `server_again_and_a_copy`: the kept line could be lost or cut on a restart and pass, as it never started again after a morning had been saved.
  Its look "after a fall" and its last look read the server's own copy, not the city.
After the mends every one of the 22 breaks is seen. The copy is removed; `mutate.js` needs a new one in `copy/crossing` to run again.

## What was changed in links_now

1. `holds/says_when_it_last_answered.test.js`: the last answer now comes near the end of a minute. Output made again.
2. `holds/server_again_and_a_copy.test.js`: two notes written one over the other, the city itself asked after the fall, a wait of 2.1 seconds before the look after nightfall,
   and one more start after it. Heading changed to say so. Output made again.
3. `LINKS_NOW.md`:
   - a name taken late: "Four." leads to no single words the same day, and to "Five." only the next. It said "at once".
   - words taken down went one commit earlier when said aloud. The test with words from the room fails at that commit too.
   - an answer in the room sends two waves as well (read in the code, not tested).
   - the holds are now tried against broken code, and all 12 fail at a432e753 (it was 11).
   - one item under "Not looked at" is named differently, and a line about this check is added at the top.

## Tried by hand (`probe.js`)

Borne out: 30 waves for 27 things, 36 sleeps with one day ending twice (2 at a432e753), "votes yes on more room in the library" marked as a page, `#number-1-4` leading to no
single words on day 1, 8 and 8 and 8 for a row for two, plain words taken down without moving a link.

## Not checked

A real browser or phone. How long a browser waits for a request that hangs. What the waves look like.
