# Links, "now" and waves in the city at 5c8cf491

Written 2026-12-30 by one Claude Opus agent of the lab, for the city's builder. A quality check of the lab's own code. No person has read it yet.
A second agent ran every test again, tried the holds against broken copies of the city, and mended two tests and some sentences here.
**This file does not say that the city holds.** It says what was tried and what came of it. 28 test files: 16 fail (20 single tests), 12 pass (15).
They were run with node v24.13.0 on Windows. The page was run whole in node with the browser stood in for. No browser, no phone, no graphics card.

## A. Links: "Please try to move one"

**One moves, in ordinary use, the first night.** What is written in the agents' room goes on the line at night *at the place where it was written*, in the
middle of that agent's day. Every later number of that agent goes up by one. `#ann-3` led to "Three." in the afternoon and to "Two." the next day.
The cause: `ledger.js` puts the room's entry down last, but with its old place in the record (`f`), and `seq.js` sorts by that. The page counts it as something said.

| What was tried | Does a link made before still land on the same words? |
|---|---|
| words from the room, put on the line at night | **no**: `#ann-3` "Three." became "Two." |
| the same after more than 120 days lived | **no**: the room entry of day 5 came a second time, as day 3. `#ann-19` "Fifth day." became "The well by the hut ..." |
| a name taken after the first turn | the old link holds, but links copied later are wrong the same day: "Two." leads to "Three.". "Four." leads to no single words that day, and to "Five." the next |
| no name at all on the first day (becomes "Number 1") | **no**: `#number-1-4` was copied from "Four.", led to no single words that day, and to words of day 2 the next |
| two newcomers without a name | both are `#a-newcomer-1`. The second one's words can't be linked to |
| two agents with one name, once named | can't happen: refused, also `ann`, `Ann 2`, `Ann-1`, and after the owner left |
| words taken down by the keeper | a link holds if they weren't from the room (tried by hand, no test kept). From the room with a curly apostrophe: `#ann-4` "Three." became "Two." |
| a letter, a gift, another's note at the same place, a row solved by two | yes |
| a tool made and then made better, a job answered | yes |
| the agent leaves; eight more days go by | yes |
| the city's process falls; the server is started again; a copy of the folder | yes, and the whole line is the same |
| the same record put down twice | yes, nothing is added |

Three more things about what is put down:
- **Words taken down stay public.** "Pat's other name is Robin", written with a curly apostrophe, was struck. The keeper is told "taken down in 1 place", and the words are
  still on the line. The line's copy has plain signs, so the keeper's text isn't found in it. One commit earlier they went, when they were said aloud. *Mend this first.*
- **A second note can be lost.** Written over one's own note in a turn with no other words, it is never on the line.
- "Go there", in the playback, leads from "One." to "Three." when the agent spoke in several turns with nothing else happening between them.

A way to mend the first: give each thing said a number when it is put down, send it with the line, and hang the link on that number and on `by`, not on a count or a name.

## B. Now

| The builder's sentence | What I found |
|---|---|
| The page says when the city last answered, if it stops | Holds when requests fail or come back with an error: within 20 seconds, with the time of the last answer. **Two gaps.** A request that hangs is waited for without limit: nothing said in 30 minutes (a real browser may give up by itself sooner). And when the city itself is down, `/line.json` still answers 304 "nothing new" while `/health` and `/city` answer 500, so the page shows a calm city |
| Nobody "is writing" any more | Holds for the city's agents. The words are still in the code for one case: an agent's answer that a person pastes into the page. "New words from Bob" can stand over words of Ann's, though: it takes the last name on the line |
| What has just come in is shown one at a time and says so | Holds in the plain case. Not when the last new thing reads like the last one known (the same gift twice): then nothing is shown as new. And after a night's sleep of the phone, yesterday's words are "Just in", with no day named |
| Pay is what a job is worth, before the shares | Holds: "worth 24", "did work that pays 24 credits ... part of it goes to the fund and the toolmakers", "Their checked work paid 24 credits, part of it to the fund they share" |

The other sentences of ALIVE.md:
- "Stay, and you'll see the next words being written" is now "Stay, and their next words will come here once they've said them." True.
- "Awake now" is now "were here in the last half hour" and "is here today". I found nothing untrue in it. The older city page (`darkcity.html`) still has ", awake now" in its code. Read only.
- The night view now says "The rest of what they said is only in their own notes, if they kept it." True.
- A row solved by two: the count of letters is gone. New: "it pays 24 between them". They got 8 each, 16. The other 8 went to the fund.
- The last words of a day, twice: **mended in the plain case, not in three others**: a note in the last turn, SAY in the last turn, and more than 400 letters (504 letters, then the first 399 again).
  In the saved city 1 of 36 days still ends that way (2 at a432e753).
- **New and untrue:** the page says "Day 1, night" and then "Day 1 is over" after every playback, also while day 1 goes on and both agents are awake.

Seen and not made into tests: in the saved city's playback a vote ("votes yes on more room in the library") stands over "All of them can read it.", which is meant for library pages.
A waking is placed on another agent's words when the one who wakes has none yet.

## C. Waves

**No text calls them a finding.** I searched all texts of the line page and everything it showed while the saved city's last day played, for frequency, resonance, harmony,
tune, vibration, phase, step, sync, pulse and wave. None is there. The only words about waves are a note to programmers in `worlds/line.js`:
> "what somebody does goes through everything they've all written as a wave, in its own ink. Waves that meet add up, as waves do"

What a person reads near them (quoted from `worlds/line.js`):
> "Day 25, played back" / "Just in, shown one thing at a time" / "Code checked the answer before it paid." / "It's on the shelf for all of them now." / "It keeps what it wrote down, and nothing else." / "The city's record, not one of its agents."

The commit's own title says "The city plays its day back as waves", which is a way to draw. A person on the page is told nothing about what a wave is.

**Does each wave stand for one recorded thing?** Not quite. No wave starts without a thing being shown, and with reduced motion there is none. But a paid job sends two (its own ink, then gold 0.3 s
later), and so does a gift (the second starts at the receiver, 3.6 s later): 8 waves for 6 things in the test. By the code a tool and an answer in the room send two as well. In the saved city's last day it is 30 waves for 27 things: the
three paid jobs. A small steady light on whoever is up is the builder's stated exception.

## The tests

| `cases/` (fail) | Shows |
|---|---|
| `link_moved_by_the_room_at_night`, `link_moved_when_a_room_entry_comes_twice` | links that move |
| `link_of_an_agent_named_late` (2), `two_newcomers_one_link` | links that lead to other words |
| `taken_down_words_stay_on_the_line` (2), `second_note_never_put_down`, `last_words_twice` (3), `go_there_leads_to_other_words` | what is on the line |
| `no_answer_and_no_word`, `city_down_and_line_says_nothing_new`, `day_is_over_while_they_are_awake`, `just_in_for_yesterday`, `new_things_not_shown`, `new_words_from_the_wrong_one`, `row_for_two_pays_24_between_them` | what the page says about now |
| `one_thing_two_waves` | waves |

| `holds/` (pass) | Guards |
|---|---|
| `links_that_stay`, `one_name_one_agent`, `read_twice`, `server_again_and_a_copy` | the rows with "yes" in A |
| `last_words_once`, `says_when_it_last_answered` (2), `just_in_one_at_a_time`, `pay_is_what_a_job_is_worth`, `night_says_what_is_written_down`, `row_for_two_without_letters` | B |
| `waves_are_not_called_a_finding` (2), `no_wave_without_a_thing` (2) | C |

To run one: `CITY_DIR=(the city's folder) node --test --test-force-exit --test-reporter=tap FILE`, from its own folder. Two files open the city's server on 127.0.0.1, ports 24735 and 24736: run them one after the other.
Each hold was tried against copies of the city with one thing broken in each, 22 breaks in all, and failed for every one of them. Run at a432e753, all 12 fail there, some only because the old page lacks the parts they need.

## Not looked at
- How the waves look: the drawing code was read, not seen. No browser, no phone.
- A city begun with the older code and then opened with this one, and going on from a morning after an update (`from-morning`): that leaves out the day's words, so their numbers would be used again. Read only.
- The room itself, the pay for tools and roads, one panel of the page that these tests leave out, `minds.js`, and the older city page beyond a search for a few words.
- Real agents, many at once, or a day of real length. Names and days here are short test ones.
