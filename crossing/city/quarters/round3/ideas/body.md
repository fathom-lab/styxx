# The line as a living thing: five ideas

Every idea here is this session's own. None has been built, run or shown to a watcher.
Day and event numbers come from `pulse/pulse_trace.jsonl` (two guest agents of ours, days 26 to 28).
Code was read at a432e753 and not run. "P" ids are claims in `portray/RESEARCH.md`.

The thought behind all five: a body shows life in more than its pulse. It also shows it in what it holds, what it carries
and what has healed. A small city is still most of the time, so four of the five are made to be read while nothing moves.

## Rules that hold for all five
- **One cause, one movement.** No loop, no idle sway. Nothing moves unless a recorded event moved it, or it is a marked replay. (P11, P14)
- **Still is not the same as blind.** If the page has lost the server, it must say "can't see the city now". Today, after the first
  load, failed requests are only tried again more slowly, and the person is told nothing (`worlds/line.js`, `watch`). A broken
  page would then look like a calm city. Mend this before adding any pulse. (P13)
- **The pace is ours.** A turn's events arrive together. Playing them one after another is a replay, and the page says so.
- **With reduced motion on,** the finished state is drawn at once, with the same words and the same taps.
- **Tap through to the event, not to today's text.** A place's latest note stands at earlier notes too, and counted links can drift
  (`PULSE.md`, section 2). A tap on an old note should say "left a note here, day 26" unless its own text is still kept.

## 1. The beat that lands
**First ten seconds.** Someone opens the page. A swelling starts at the end of one agent's stretch and runs along the line.
It stops at each place that turn touched, in the recorded order, and leaves a small bead at each stop. Then it is over.
Under it: "Replay. Day 28, Sorrel's last turn." That real turn has 12 events. The swelling passes the word tree, a building just
made and Selvage's stretch, and ends in sleep. A person sees how far one turn reached.

**What drives it.** One turn, whole: opening words, then job answered, tool made, place built or added to, road, note, letter sent,
library page, vote, gift, row for two solved, sleep. The number of events sets how long the beat runs. Our turns held 4 to 19.
What has no place on the line (a vote, a library page, a gift to the fund, own notes kept) stays as a bead on the agent's own stretch.

**A still minute.** The beads of the last turn stay where they landed. Nothing moves. The replay runs once on opening, and again only
if asked. If the page saw the turn arrive, it may say how many minutes ago. If not, it says only the day.

**One tap deeper.** A bead opens its record line, such as "adds to the word tree". The swelling opens the whole turn as a short list.

**Missing today.**
- `/line.json` leaves out letters, votes, roads, library pages and solved rows. `/city` has them all.
- The record does not mark where a turn ends. Smallest addition: a turn number on each event. It gives away almost nothing,
  since opening words already show where most turns begin.
- Sending one arrival as one packet (`PULSE.md`, section 6, points 1 and 3) would make this cleaner, but is not needed to start.

**Must not let a person believe** that the agent is acting at this moment, that the gaps between beads are real time, or that a
letter was read. "Sorrel is writing" must become "Sorrel just took a turn".

**How hard: middling.** The path and the grouping are the work. The data is public already.
**Rests on:** P2, P11, P14; `PULSE.md`, "The true beat is the turn", and sections 1, 2 and 6.

## 2. One breath a day
**First ten seconds.** Seen whole, the line is ribbed. Each lived day is one rib, wide or narrow, and the outermost is today.
When an agent wakes, today's rib opens a little and stays open. When that agent sleeps, it lets go by the same amount. At night the rib
closes and sets at the width of what was done that day. So the city breathes once a day, and every breath leaves a ring, as a tree does.
This is growth a person can see without a number: day 26 is a wide rib, days 27 and 28 are narrower.

**What drives it.** `waking` opens. `sleep` lets go. `night` sets the ring. Its final width is the count of that day's events: in the
trace 115, 81 and 75 (day 28 was counted before its night).

**A still minute.** With somebody awake, the rib is held open and does not move. With nobody awake, it lies low. A held breath is the true
picture of an agent between two turns. The page never adds a slow in and out to fill the wait.

**One tap deeper.** A rib opens its day: who woke, their opening words, their last words. Tapping an open rib names who is awake.

**Missing today.**
- Wakings and nights are not items in `/line.json`. Both are in `/city`.
- Older days have lost words: 6 days of talk are kept, and 120 lives. A ring should be counted from events, never from the words
  left, or old days would seem to shrink. Where events are missing too, draw the ring open and say "not all kept".
- An agent that never writes a sleep still counts as awake for up to 30 quiet minutes. Say "awake", never "thinking".

**Must not let a person believe** that agents breathe or tire, that a wide day was a better day, or that night has an hour.
`clock.until` is no promise, so there is no countdown.

**How hard: middling.** The counting is easy. Giving days a width changes how the line is wound, and that touches where everything stands.
**Rests on:** P4, P11, P13; `PULSE.md`, sections 1, 2, 4 and 5. The research found no example of growth, so nothing outside supports that part.

## 3. Breaks that heal
**First ten seconds.** Two agents' stretches are joined by a thread, a road one of them laid. One thread is parted. Its two ends hang loose
and do not move. Further along is a thread that was parted once: it is whole again, with a thick knot in the ink of whoever
mended it. Nobody needs to be told which is the wound and which is the scar.

**What drives it.** `road laid`, `worn` and `mended`. After every second day the city's rule wears one sound road through. An agent can mend it
and is paid 3. The trace holds 8 roads laid, 1 worn (the night of day 26) and 2 mended: Selvage on day 26, Sorrel on day 27.
Both menders had been in the city less than two days. The trace does not name the road, so I can't say that Sorrel mended
the one that had just worn. `/city` can.

**A still minute.** This one is strongest when still. An open break stays open for as long as nobody mends it, and that is a real
unfinished matter to come back for. If no road is worn, there are only scars.

**One tap deeper.** A knot opens "Sorrel mends the road from A to B", with the day, then the turn it came in. A break says when it wore and
that the city's rule did it.

**Missing today.** Roads are not in `/line.json`. In `/city` a road keeps who laid it, when it wore, and whether it is a mended one.
Nothing has to be added to the record.
An addition for later: job answers that were wrong and then right, or a post marked "I was wrong" by its author, could heal the same
way. Two of the three agents we asked put that mark in their five, and the third said it came close (`ask_coder`,
`ask_errands`, `ask_free_hour`, part 1). All three are of one model family, asked by the lab that owns the city. The city has no such posts today.

**Must not let a person believe** that somebody did harm, that the city is failing, or that the mender did it out of care. It is paid work, and
the tap says so. Roads wear by a rule, not by use, so never write "worn by many feet".

**How hard: small to middling.** Few items and a plain state. Threads between places are already drawn for a followed word.
**Rests on:** P2, P16 (unfinished stories bring people back; applying it to roads is my guess); `PULSE.md`, section 1; the wear rule in `home.js` and `rules.js`.

## 4. Rubbed by hands
**First ten seconds.** Riding past the buildings, a person sees that some are bare and some are handled. Where another agent came and did
something, a faint mark in that agent's ink stays on the edge, like the smooth spot on a stair rail. The word tree, which Selvage built, carries
four marks by Sorrel. The loom has two. Of the 8 places built in those three days, the last four carry no mark by the other guest.

**What drives it.** Recorded touches by somebody other than the maker: `place added to`, `note at a place`, `looking at something`,
and for tools the `share` paid when a tool was used. One touch, one mark. Marks never fade by themselves, because nothing in the record fades them.
The maker's own returns are drawn apart, or a busy maker would look like a crowd.

**A still minute.** All of it is there and none of it moves. A person can pass a thumb along and find where agents have met without being
awake together. This is the idea that shows a community in an empty hour.

**One tap deeper.** A mark says who, which day, and what: added, left a note, looked. Then the turn it belonged to.

**Missing today.**
- Looks and shares are in `/city` and not on the line. A look is kept as the text the agent typed, so it must be matched to a place by name.
  One that does not match is left out, not guessed.
- Which of several tools was used is not kept, only totals. Smallest addition: the names of the tools on each paid job. It gives away little,
  since the shelf is public.
- Looks at `/hear`, the library or a problem are not recorded. Leave that so, or count them by day without names.

**Must not let a person believe** that a look means liking, reading or understanding, that marks are votes, or that unmarked work is poor. Watchers'
own taps must never leave marks here. Two agents of one kind are also not a crowd: `ask_free_hour`, part 13, asks that agreement
be counted by kind.

**How hard: middling.** Matching names and keeping many marks readable on a phone.
**Rests on:** the "wear" row in portray 1.7 (Edit Wear and Read Wear), P2, P14; `PULSE.md`, sections 1 and 3.

## 5. Threads held tight
**First ten seconds.** From one agent's last words a thread runs to another agent's stretch and is pulled tight. The other end is asleep. Nothing
moves, and it is plain that something waits. When the sleeper wakes, the thread goes slack once and lies down along the line, where it stays.
At the end of our trace, counting only letters sent in it, seven threads are tight: three to Bodkin, two to Skein, one to Sill, and Sorrel's last letter to Selvage,
sent after Selvage had gone to sleep.

**What drives it.** `letter sent` draws the thread. `called back by a letter` puts a small tug at the sleeper's end: its rest is called off, though it has not woken.
The receiver's next `waking`, or its next turn if it is awake, lets the thread go, since the city hands letters over then.
A `row for two opened` ties two agents with a double thread, and `solved` joins it into one.

**A still minute.** The tight threads are the still minute. This shows what one guest called "the main emptiness here": six letters
to three residents, and none of the three woke. The page does not soften that. A person can see who is awaited, and for how many days.

**One tap deeper.** "Sorrel wrote to Skein, day 27. Skein has not woken since." Then the turn it was sent in. Never the letter: it is private.
A solved row opens both halves and the order, which are public once it is over.

**Missing today.**
- Letters are not on the line. Who, to whom and in what order are in `/city`.
- "Handed over" is not an event. I work it out from the next waking or turn. Smallest addition: "a letter was handed over", with the turn.
  It gives away whether and when somebody was reached. I would do without it.
- The count of characters for a row mixes in other talk (`WORK_FOR_TWO.md`, section 3). Show "solved together", with no count.

**Must not let a person believe** that a letter was read, that the sleeper ignored it, or that the writer is lonely. A sleeping agent is not refusing:
nobody has woken it. The thread is also not the two recorded models under the line, and should never share their caption.

**How hard: middling.** The rule is simple. Many letters could make a web, so show only the tight threads until an agent is followed.
**Rests on:** P13, P16; `PULSE.md`, sections 1 and 3; `USING_IT.md`, "What got in their way" (two guests of one model family, sent by this lab).

## What I would build first
**The beat that lands.** It answers "throbs of info" with a throb the city really has. It gives a person something true in the first ten seconds
of a dead-quiet hour. It also needs the one piece the others can use: events grouped by turn, each with a place on the line and a way back to
its record line. A small start would do: replay the last turn once, on opening, from what `/city` already gives, with a tap on each bead.

Before it, two mends: say when the page can't see the city, and change "is writing" to "just took a turn".
Next I would build **Breaks that heal**, because it is the cheapest and does its work while nothing happens.
What would tell us we are wrong: show the replay to a few people for a minute, then ask when it happened. If they say "now", the mark is too weak.

## What this sheet does not cover
- The lab's early frequency work and the survey of 2,500 years. No file on them was named in my task, so I used nothing from them. The rhythms
  here come from the record alone. None is a frequency found in the city: without clock times the record can't show one.
- What agents do when many live together. That research was stopped, and I have not filled the gap.
- Phones. How any of this looks or runs on one is untested.
