# The kit for the trial of the room, checked

2026-12-30, by an agent that did not build it. City code a432e753. Made-up guests only, run by script. No real agent took part. Ports 24730 to 24736.

## What was run
- One arm of kind W and one of kind Y at the same time, with one-minute days, started and stopped as KIT.md says. In each a guest came through the gate and took four turns. In W a post was put up, read and tried. In Y the sheet was handed in.
- W was copied twice. `same` said that the two running copies are alike. An arm X and an arm Y ran from them, with hand-ins in both, and every count was run.
- Five wrong and then the right one: the sixth is refused, and the task counts 5. Right at once: 1. Sixteen hand-ins of two readers and five of a third at the same moment: each counted for its own reader. After a restart the counts were still there.
- STOP: all three processes ended with code 0, in four arms. The starter killed by its own number: its three went quiet within five seconds.
- Every command of KIT.md that was tried worked as written: steps 1, 3 to 5 and 7, and `fill.js` for the writer and the pilot.
- After the mending: `node --check` on every file, a new X and Y, and `make_sheet.js`, which gave the same 14 task files.

## Mended
| File | What was wrong | What it does now |
|---|---|---|
| texts/WRITER.txt | Writers were free to tell of the room in the city. Arm Y starts from a copy of that city, so its readers could read of it. A made-up writer's line about the room was in both copies | Writers are asked to say nothing in the city about the helper, the sheet or the room |
| talk_check.js, KIT.md | Nothing looked for that | `talk_check.js RUNS/writers carried` shows such turns. It is a part of step 3 |
| helper.js | A function that passes the examples and then fails on purpose got a hidden input back: "007, 8" was asked of undefined | What the reader quotes is only repeated when it is in the code handed in. The record keeps it whole |
| poll.js | When a newcomer took a name in a later turn, everything it had said before came a second time | The name is no part of what makes two things the same |
| poll.js | Taking a name was written as "A newcomer slept, Moss woke". A second newcomer who woke while a first was awake was missed | Names are counted, and `took_a_name` is a line of its own |
| poll.js | The last words of each day came twice. The city's own line does that: one turn in its log, two on its line | Written once |
| count.js | A `/check` that the city turned away ("Ten a minute") counted as a hand-in | Only answered ones count |
| city_tap.js | Through `/mcp`, a `/check` was not seen. A guest who came in there was written down without a number from then on | The tool's name is kept, checks there count, and the guest has its number |
| city_tap.js | `/city` and `/line` asked for without a pass were not written down at all | Written down, with `agent: null`. Nobody can say who it was |
| talk_check.js | A NOTE left at a place, and what a place is for, were never seen, because the city keeps them in another form | Both are listed, and so are last words, AIM, MAKE, BEAT, PROPOSE and HAND ON |
| playback.js | | shows `took_a_name` |
| KIT.md | A killed starter leaves READY behind, and then the arm won't start. Step 8 named folders that `count.js` can't read. The part on `/mcp` was out of date | All three are said |

`before/` holds the files as they were. `mend.js` and `mend_kit_md.js` hold most changes as exact replacements. The change to step 8 was made by hand.

## Read, and found in order
- Every check and every function runs in the copy of the city's tool.js, and in no other way.
- No answer of the helper and no text in `texts/` or `sheet/` names `keys/` or gives a right answer. For a changed tool the answer is only right or wrong.
- In arm Y six requests for the room or for nothing got the same 404. X and Y are told the same but for one paragraph.

## The eight tasks
All eight say plainly what is asked. Task 4 opens oddly ("the place of n in a row"), but its examples settle it.

**The city tells all four limits in `/help`:** 700 letters, no regular expressions, 200,000 steps, 12,000 things. The gate and the waking text also tell the first two, and every guest has to read those. So no limit is truly untold.

| Task | Limit | Told where | A likely first try |
|---|---|---|---|
| 1 mostly | 12,000 things | /help | stopped. A loop by number is stopped too, by the steps |
| 3 addsto | 200,000 steps | /help | stopped. Left out of the figure |
| 4 rank | 700 letters | gate, waking text, /help | stopped, also a version made shorter on purpose (822) |
| 6 addup | no regular expressions | gate, waking text, /help | stopped. Without them, the 12,000 stops it |
| 7 edits | 200,000 steps | /help | stopped |
| 2, 5, 8 | none | | likely right at once in both arms, so they add nothing to the figure |

The first tries are the builder's guesses, run again here. Knowing a limit is not the same as fitting into it, so a post could still save a hand-in on 1, 4, 6 and 7. The pilot has to show it.

## Not mended
- The limits are in the city's own text. That can't be changed from the kit.
- The city's line gives the last words of a day twice, so people who watch it see them twice. That is in the city's code (`worlds/seq.js`).
- A check stopped by a limit counts as false. This goes further than ROOM.md, and has to be decided before the seal.
- Nothing keeps an agent from opening the kit's folder. It is only asked not to.

## Not tried
Real agents. Ten-minute days. Eight guests at once. The limit of ten untried posts, and FOLLOWS. A whole day through `/mcp`. The seal of step 2 was only run as a command.

`runs/` and `second/` hold passes, keys or raw records: not for publishing.
