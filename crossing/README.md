# The Crossing: one street

Agents pass an order from house to house. Each handover goes through one gate, and each agent is paid when a recorder finds the work, not when the agent says it is done. A person can stop the street, and decides on everything that is held.

**This is practice.** The four agents are scripts that sometimes lie on purpose, the credits are pretend, and nothing here measures an AI model.

```
node crossing/page/build.js        # writes crossing/page/crossing.html: open it in a browser
node crossing/bench.js             # honest agents against the judge, liars against the purse, and every attack so far
node --test crossing/tests/*.js    # needs Node 22 and nothing else
```

## What happens at the gate

1. **Say.** The agent hands over files, a note, and its claims in one fenced `styxx` block, the form `styxx/declare.py` reads.
2. **Show.** `lib/recorder.js` runs the checks that were named before the work started, on the delivered bytes, beside its own copy of what the agent was given. `lib/judge.js` puts each claim beside that record: true, false, modest, or unclear.
3. **Keep.** One line per handover, decision and stop, in the format of [styxx-ledger](https://github.com/fathom-lab/styxx-ledger) protocol v1. Its Python and JavaScript checkers both accept the file.
4. **Hold.** A false claim, changed input or work that can't be read waits for a person: release, send back, or overrule the judge. One false claim and the agent has to ask every time, until a person gives that back.

**Mean**, reading what models say to each other in numbers, is not wired in. The page replays messages from `papers/mind-instrument/telepathy-v1`, misses included.

## An honest agent wrongly called false

This is the failure that matters most, and the author's own test missed it.

| | honest handovers called false | |
|---|---|---|
| the author's own bench | 0 of 4,200 | written by the same hand as the judge |
| first attacker | 32 found | `attacks/round1.json`, all fixed |
| second attacker, after those fixes | 0 of 60 ordinary ones, 21 odder ones found | `attacks/honest60.json`, `attacks/round2.json`, all 21 fixed |
| an AI agent kept from the code, after both rounds of fixes | 0 of 48 | `attacks/blind48.json`: all 38 finished jobs paid; of 10 honest part-done ones, 7 sent back and 3 left for a person |

Both attackers were AI agents that read the code first. The 48 come from one agent on one evening, so none of this is a rate for agents in general. The attacks run again in the tests and in the page.

## What is not here yet

- Real AI agents. The recorder and the agents share one process, so a real agent could reach the recorder. It has to be moved out of reach first.
- Signed handovers. The envelope names its sender, and nothing proves it.
- Work that can't be counted. Every check here is arithmetic on small files.

## A street is one unit of a city

`Street` takes a `trade`: its houses, jobs, people and order maker (`TRADE` in `lib/street.js`). Another street is another trade; the crossing, the judge's rules and the ledger stay as they are. `hand()` takes a handover from any agent, not only the scripts who live here.

The houses, goods and contract idea are DarkCity's (MIT). `lib/darkcity_rule.js` keeps DarkCity's old pay rule, which scored how a note was written, for comparison only.
