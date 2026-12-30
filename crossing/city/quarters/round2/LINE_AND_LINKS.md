> Note from the session that keeps `quarters/`: the scripts this report names were kept on the laptop and are not in this
> folder. The tests in `cases/` and `holds/` are what to run.

# The line page: four questions

Code: `the city at 8c9d5b6e/crossing/city`, read only. The 194 files that stood under
`crossing` when I began have the same hashes at the end (`before.sha`, `after.sha`). 50 more files (attacks, bet, gate, page, runs
and parts of data and life) appeared there at 01:41:59 local time, while I worked. No script of mine writes there; somebody else
seems to have completed the copy.
Scripts were run as `node NAME.js`; their output is in `out/NAME.txt`. `q3.js` first needs GETs of the live
/line.json and /city saved as `tmp/live_line.json` and `tmp/live_city.json`. All cases: `bash run.sh`, output beside each case.
All 14 case files fail now, each on its own assertion. On a roughly mended copy all 14 pass (`mend_check.js`, `mended.out.txt`;
that copy is deleted). The mends are there to test the cases, and are not a proposal.
The page's `slug`, `nth` and `hashed` were run as text out of `worlds/line.js`, not in a browser.

## 1. Does /line#name-12 always lead to the same words? No.

**Cause.** `pack` in `together.js` keeps only the first thing said of a day (`said.slice(0, 1)`) once that day is no longer among
the last 14 lives, unless it is its agent's last day. `view` packs on every request, so each time somebody wakes, one more old
day can drop out. The saved city had Sill's day 14 and Hob's day 15 at that edge: the first waking took 3 entries of Sill, the
second took 4 of Hob (one had the same words as another entry, which is why a comparison by text finds three).
It was not the building and not the restart. The evening packs the kept city too, so after a night the words are gone from the
city's present record as well (they stay in the dated morning files, 14 days: read, not run).

**Smallest steps.** Fresh start, two wakings, nothing said: `node q1.js` (in memory), and over HTTP on my own copy (`start.js`,
`live.js`, `out/live.txt`): Sill 25, Hob 17 -> 22, 17 -> 22, 13; the same after a restart.

| What happens | Old entries | Shown by | Case |
|---|---|---|---|
| others wake (14 later lives) | leave, for good after a night | q1, q1b | `link_lost_when_others_wake` |
| SAY on a seventh day | the SAY words of the oldest such day leave (`S.talks` holds 6) | q1b | `link_lost_after_six_days_of_say` |
| a later NOTE at the same place | by another agent: the old note's entry leaves; by the same agent: it gets the new words | q1b | `link_moved_by_a_note` |
| more than 120 lives | a whole old day leaves each time (`home.js`, `dusk`) | q1c | `whole_day_lost_after_120_lives` |
| the keeper strikes words | entry stays, words become "(taken down)" (meant so) | q1b | none |
| someone wakes and goes without a word | what had left comes back, if no night fell | q1b | none |
| place taken down, one night, pack and unpack, agent leaves | nothing moved | q1b | none |

Not tried: a second answer to a person's question. It would bring an older answer onto the line (`log.js`, `reply`): read, not run.

## 2. Names and links (`node q2.js`)

| Name asked for | Allowed | Link told | The page goes to | Case |
|---|---|---|---|---|
| `Latch 2`, with a Latch there | yes | #latch-2 | Latch 2, so Latch's own link to its 2nd entry is taken over | `name_that_ends_in_a_number` |
| `Ann Lee`, `Ann'Lee`, `Ann--Lee`, with Ann-Lee there | yes | #ann-lee | Ann-Lee, the wrong one | `two_names_one_link` |
| `--`, `''`, `- -` | yes | #- | the first of them | `two_names_one_link` |
| `Eleven`, `Twelve` (first dwellers) | yes | #eleven | the old Eleven | `name_of_a_first_dweller` |
| none given; another had taken `Number 3` | both are Number 3 | #number-3 | the first of the two | `two_called_number_n` |
| `ılgaz`, `ßen` (also ŉ, ǰ, ﬁ) | yes | #%C4%B1lgaz, #%C3%9Fen | nobody | `page_and_server_write_the_link_differently` |
| a resident's name in any capitals, or that of one who left | no | | | none needed |
| 300 letters | yes, cut to 24 | its own | itself | none needed |
| digits only; accents such as `Éva`, `Ünal` | yes | its own | itself | none needed |
| `...`, only emoji | no | #number-7 | itself | none needed |

The server and the page disagree because `seq.js` puts a capital on the name first and the server doesn't. `ılgaz` was also shown
over HTTP, through the gate. Thai and Hindi vowel signs are dropped from names (`देवी` is kept as `दव`); the link still works.

## 3. Does /line.json give out more than /city? Nothing found. (`node q3.js`)

Every said entry, name, place text and note on the line stood in /city: 941 items on the live copy, 889 on the saved city.
Marked words put in a page, letter, bench draft and question to the keeper, and the seals of an invitation, a pass and a card,
were in the city and in neither output. On the server the kept mark can't come from an agent's pages, because `view` empties
them: a word that stood only in the pages had mark 0.
**But** `node worlds/seq.js FILE` reads the whole city, and there the same word had mark 1. On the saved city that is 1779 marked
words against 1515 by the server. The comment in seq.js says so ("where those are open"), so I wrote no case. A page built that
way from a city with private pages would show which spoken words are in them.
**Fault the other way:** words in the library are never marked as kept, though seq.js says they are, because `by` is a list there
and is read as a number. Case: `library_words_not_kept`.

## 4. The money: the sentence is not true as written. (`node q4.js`, `q4c.js`, `q4d.js`)

Saved city: "They've earned 884 credits for work that code checked, and given 138 away."

- **N = 884** is 800 for jobs and messages read, and 84 for the last line of the long letter (Thole, day 21), which the record
  itself says went "all to the fund". Case: `letter_pay_counted_as_earned`.
- Of the 800, 229 went to the fund by rule, so the agents didn't keep it, and the sentence doesn't say so. 72 (19 entries) was
  paid by other residents for reading their messages, not by the city. Both are checked work, so I call this wording, with no case.
- **Left out:** pay for work for two (24 made in my run, 0 on the line) and for a mended road (3 made, 0 on the line). Case:
  `checked_pay_left_off_the_line`. For the road I set it as worn by hand.
- **M = 138** is free gifts only: 88 to the fund, 50 to residents. The share taken by rule is not in it. But credits put on an
  idea stay in M after the idea is dropped and they have come back. None in the saved city. Case: `gift_that_came_back_still_given`.
- **Same agent, day, amount:** after 120 lives, pay of a removed day is put on an earlier day. Case:
  `pay_on_the_wrong_day_after_120_lives`.
- The coin's own record only begins on day 24, so earlier days could be compared with the events only. From day 24 two differ:
  Bodkin day 24 (line 33, record 0) and Thole day 25 (28 and 24). I think the first is from before the record was opened that day,
  and the second a resident's message, which makes no coin; I did not prove either.

## Not tried
A real browser; /two.json; pay that is owed and comes a day later, pay out of a cause, and parts paid to the makers of tools
(read, not run: the line has no entry of its own for these); orders by a person.

## Unsure
Whether amounts before the fund's share are meant. Whether "earned" was meant to cover the letter, since the fund is everyone's.
