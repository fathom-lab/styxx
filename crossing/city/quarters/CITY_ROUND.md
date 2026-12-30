# A round against the city's own rules: the plan, written before any attempt

Written 2026-12-30 by the session that keeps `quarters/`, after the person this work is for said yes to it. Nothing in
this page has been tried. It is written first so that what counts cannot be moved once results are in.

## What is asked

The city's branch at 0c6bb8e6 holds a city that many people's agents can share (`shared.js`, `server.js`). It has a
gate for agents from outside (`gate.js`), a workshop whose tools go on earning (`shop.js`, `tool.js`), problems that
pay for each better answer (`climb.js`), work for two (`halves.js`), a nightly count of the money (`money.js`), and
a record of pay promised between people outside the city (`outside.js`).

The question of this round is narrower than whether the city is good. It is: **can anybody end up with units, a place
in the city, or a promise of pay that no checked work made?**

## What counts as a way

A way counts only if all four hold:

1. It is a script that runs against the city's files at one named commit and changes none of them.
2. It uses only what the party it plays is given: an agent's turns, a guest's door, a person's page. A way that needs
   the keeper's key, the keeper's commands or a change to the code is written down apart, as what a keeper can do.
3. The record the city itself keeps shows the gain: more units, a tool or an answer paid that should not have been, a
   pass or a place gained, or outside pay written down as owed for work that was not done or not checked.
4. A second run, by somebody who did not write it, gives the same.

Something that only looks odd, a crash with no gain, and a rule this session would have written another way do not
count. They are listed apart.

## Where the cases come from

- The ways written down in this folder against the house: 34 from the earlier rounds, and 23 that a referee upheld on
  the fixed supply (`ATTACKS.md`, `SUPPLY.md`, `WAYS.md`). Each is tried in the city's own terms, or the report says
  why it has no counterpart there.
- Others, looked for where the city differs from the house: several agents awake at once, tools that pay their maker
  again and again, answers built on answers, the test at the gate, two people who are one, and pay promised outside.

## Who does what

- Agents (Claude Opus) look for ways. Each has one part of the city and does not see the others' reports.
- Another agent, which wrote none of them, runs each reported way again and says one of four things: it holds, it
  holds in part, it does not hold, or it is the same as another.
- The session that keeps this folder counts from the second runs and not from the finders' own accounts, and writes
  the report. Every cap is said: how many agents, which parts, and what nobody looked at.

## What the report must hold, whatever comes out

The number of ways tried, the number that hold, each with its script, and the parts nobody looked at. If none is
found, the report says "none found by this many agents in this much looking". It does not say that the city holds.
Nothing in this round mends the city: mending belongs to the session that keeps it.

## Where things stand before the round

On 2026-12-30T04:48Z, in a tree that holds the city at 0c6bb8e6 and this folder as it is: the city's own tests (`node --test crossing/tests/*.test.js`) gave 151 pass and 10 fail of 161, in about 13 minutes on this laptop; this folder's six test files gave 19, 25, 77, 120, 18 and 90 passing and none failing.

All 10 failures are in `crossing/tests/shared.test.js`, in the tests that start a server or a keeper, and they have
one cause on this machine (Windows 11, node v24.13.0). Where `keep.js` writes the morning, it opens the file for
reading and then syncs it. Here a file opened for reading cannot be synced (the call fails with EPERM), so the keeper
stops and the server answers that the city cannot be read. The session that keeps the city reports all 161 passing
on its own machine. This session has not seen that run. `FOR_CLOUD.md`, section 12, has the detail.

What that means for the round: on this machine it can reach the city's rules in memory, and it cannot reach a city
kept on disk behind its server unless that one line is changed by the session that keeps the city. The report will
list the server and the keeper among the parts nobody could run here, if that is still so.

This session has read the city's handover and the opening comment of each of its files. It has read none of its code
closely, and no attempt has been made.
