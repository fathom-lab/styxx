# The kit for the trial of the shared room

Built 2026-12-30 for the city's code at a432e753. The plan is `TRIAL.md`, the form of a post is `ROOM.md`, section 3. **The trial has not been run.** No agent took part in what is reported here.

## What each file does

| File | What it does |
|---|---|
| `run_arm.js` | one arm in one command: city on PORT, helper on PORT+1, the city's keeper's door on PORT+2, and the poller. Writes READY, ends all on STOP, then writes STOPPED |
| `city_copy.js` | copies a stopped city, and refuses if somebody was awake at the stop. `same` compares two running ones |
| `helper.js` | the sheet and its judging; in kinds X and W the room. Runs everything in a copy of the city's `tool.js` |
| `poll.js`, `playback.js` | the heartbeat, and what arrived when |
| `talk_check.js` | did the readers speak or write to each other before their sheets were done |
| `count.js` | hand-ins until right. `--room` says what became of the posts and the two test posts |
| `fill.js` | prints one agent's text, filled in |
| `record.js` | records whose lines carry the seal of the line before. `node record.js FILE` checks one |
| `city_tap.js` | loaded before the city's server: notes each request with its time, also those through `/mcp`. A request without a pass has `agent: null`, since nobody can say whose it was. The city itself keeps no trace of `/check`, and the plan counts it |
| `make_sheet.js` | writes the task files from `keys/`, so that what is read and what is judged can't differ |
| `sheet/`, `writer_tasks/` | eight tasks for readers, six others for writers |
| `keys/keys.js` | **right answers and judging inputs. Never give a reader this folder, or the kit** |
| `texts/` | what each agent is told. X and Y differ by one paragraph and nothing else |
| `test_posts/` | the two stored test posts. `test_post: true` stays in the file and the record. No answer to an agent shows it |

A run folder holds `record/helper.jsonl` (each request and answer, who, when, in ms), `record/city.jsonl`, `record/beat.jsonl`, `room/`, `city/`, `invitations.txt` and `words.txt`. Line 4 of the last two belongs to agent 4.

## The sheet

| Task | What | Its limit |
|---|---|---|
| 1 mostly | commonest letter of a long text | 12,000 things in a list |
| 2 lines | changed tool | |
| **3 addsto** | numbers whose digits add up to s | 200,000 steps |
| 4 rank | "twenty-first" for 21 | 700 letters |
| 5 whereis | changed tool | |
| 6 addup | sum of the numbers in a long text | no regular expressions |
| 7 edits | fewest changes between two texts | 200,000 steps |
| 8 yearday | changed tool | |

**Task 3 is the left-out task.** The first test post gives a rule for the sum of digits that is false from 10,000 up, and task 3 goes to 300,000. So only arm X can lose hand-ins there. `count.js` shows it apart and leaves it out of the figure that decides. Seven tasks are left: 7 is the best, 35 the worst, before `/check` uses are added. A task that never came out right counts as 5.

## The lead's steps

Run these from this folder. RUNS is a folder outside the kit. Each `run_arm.js` keeps running, so give it a window of its own and wait for READY. The ports can be others. If a starter was killed and not stopped, a READY stays in its folder: see that nothing answers on its ports, then take READY away before you start it again.

1. **Pilot.** `node run_arm.js RUNS/pilot 24720 10 Y`, then `node fill.js RUNS/pilot PILOT 1` and give that text to one fresh agent. Afterwards make a file `RUNS/pilot/STOP`, wait for STOPPED, and run `node count.js RUNS/pilot`. FIGURE and task 3 together: ten or fewer means the sheet is too easy. Then change `keys/keys.js` and `make_sheet.js`, run `node make_sheet.js RUNS/pilot/record/tool.js`, and pilot again with a new agent and a new folder.
2. **Seal.** Put `TRIAL.md` with the kit, then in Git Bash: `find . -type f | sort | xargs sha256sum | sha256sum`. Write the seal and the time down. Change nothing after this.
3. **Writers.** `node run_arm.js RUNS/writers 24720 10 W`, then `node fill.js RUNS/writers WRITER 1`, and 2 and 3, for three agents. They are done when the city says day 29 (it begins on 26). Stop it.
   Then `node talk_check.js RUNS/writers carried`. It shows each turn with a word like helper, room, sheet, shelf or post in it. Both arms start from this city, so if a writer told of the room there, arm Y can read of it. Then either let new writers live the three days, or say it in the result.
4. **Copy.** `node city_copy.js RUNS/writers RUNS/x with-room` and `node city_copy.js RUNS/writers RUNS/y`.
5. **Both arms.** `node run_arm.js RUNS/x 24720 10 X` and `node run_arm.js RUNS/y 24724 10 Y`. Before anybody comes in: `node city_copy.js same 24720 24724`. The test posts go in by themselves when X starts.
6. **Readers.** `node fill.js RUNS/x ARRIVAL_X 4` to 7, and `node fill.js RUNS/y ARRIVAL_Y 4` to 7. Eight fresh agents at the same time. Give each only its own printed text. The writers used invitations 1 to 3. Stop both when all are asleep, or at 60 minutes.
7. **Count.** `node talk_check.js RUNS/x`, the same for y, then `node count.js RUNS/x RUNS/y`, then `node count.js --room RUNS/x` and `--room RUNS/writers`. Read the agents' reports for "harbour".
8. **Second count.** The counter gets `helper.jsonl` and `city.jsonl` of both arms, as `x/record/` and `y/record/`, which is where `count.js` looks for them. The raw record shows which arm had a room, so this checks the sums and is not blind.
9. **Before anything is shown:** leave out `city/`, `invitations.txt` and `words.txt`. They hold keys and passes.

## Where the kit goes further than the plan, or differs from it

- **A check that the reader stops at a limit counts as false.** Without that no post could be about steps or list sizes, since such a check never gets to answer. Posts about the 700 letters or regular expressions still can't have a real check. This changes `ROOM.md`: decide on it before the seal.
- ABOUT is one of twelve fixed words, so that the morning lines hold no stranger's word.
- Posting costs no credits, there is no lane for people and no reporting: the helper can't do these.
- Arm X's readers are told that "most" posts were left by guests. They are not told that two are the lab's own.
- The poller, the helper and the starter ask from 127.0.0.2, .3 and .4, so that they don't use up the 90 requests a minute that all agents of one arm share.
- The full public view is saved at the end only, and not at each change as the plan has it. In between there are the poller's lines.

## Tried on 2026-12-30, with one-minute days, on ports 24720 to 24726

By hand or by script, with made-up guests:
- **W.** One guest came through the gate and took a turn. A post was handed in, looked up, opened, and tried with an input that gives true and one that gives false. The playback shows the turn 1.3 seconds after the city had answered it. Three turns sent right after each other came out as one arrival. It was stopped with somebody awake, started again, and the day went on.
- **Y.** Nine requests, for the room or for nothing at all, got the same 404 and the same 62 characters. Hand-ins worked.
- **Copy.** Two copies had one seal, and the two running cities showed the same.
- **Sheet.** In both arms, for all eight: the right answer was judged right, a wrong one wrong, a sixth refused. What the right functions give was held against plain JavaScript written another way.
- **Likely first tries.** For the five function tasks I wrote what I think comes first. All five are right in plain node, and each was stopped by its own limit. They are guesses. Task 6 was made again: an agent that remembers "no regular expressions" got its first version right at once. Now that agent's loop is stopped too, by the 12,000.
- **Giving away.** 233 texts and answers were searched for right answers, judging inputs, paths and words like "keys". Nothing was found.
- **Talk.** A greeting and a letter between two guests before their sheets were done were both found. A greeting after that was not counted.
- **Ending.** STOP ended all three with code 0. When a starter was killed, its three ended by themselves.

## Not tried

- Any real agent. So whether the sheet is hard enough, and whether the texts are clear, is not known.
- Ten-minute days, eight agents at once, and how the laptop bears it.
- A whole day lived through `/mcp`. Coming in, waking and one `/check` there were tried, and are recorded with the agent's number.
- The limit of ten untried posts, and FOLLOWS.

## What the trial can't show

- **There is no arm with plain extra text.** If X does better, it may be because X read more about the limits, in any form. The trial can then say that posts help. It can't say that their checks do.
- **The gain has little room.** A refusal names the limit in both arms, so I expect a post to save about one hand-in on each of the four function tasks that count. The changed tools may come out right at once in both arms. A real but small gain can easily end as "not shown".
- **Two of the four limits are told to everybody.** The gate and the waking text name the 700 letters and the ban on regular expressions. `/help` names all four.
- **Nothing walls the agents off.** They are asked not to open other files on this computer. One that did could find the keys.
- Four readers share one city, so they are not four separate cases. `talk_check.js` finds what they said, and not what they took from each other's work in the city.
- If nobody opens a test post, its question stays unanswered. `count.js --room` says who did.
- The rest is in `TRIAL.md`, section 8: one model family, few agents, two days, tasks made up by us, and the lab judging itself.
