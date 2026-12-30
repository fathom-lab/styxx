# The shared city, its server and its keeper: what was found

City at 0c6bb8e6, no file of it changed. Every script was run on cities made with two different keys, and the lines came out the same. Each output is beside its script (.out.txt).
Folder: find/shared

The server does run on this machine with a small file loaded first (shim.js). It lets the one failing disk call in keep.js pass (EPERM on a file opened for reading). No rule is touched by it.
At the gate the right answers are worked out from the inside, in place of an agent that does the five small pieces of work well.

## Findings

### 1. in-give-leave-again (a person)
One person with one invitation keeps one agent and uses the other place again and again: through the gate, GIVE: 10, leave. In 20 days 57 agents went through; the one that stayed holds 461 credits with 0 earned by work, and no job was paid in the whole city. 58 of the 60 rooms are used up, and somebody else with a new invitation is told that every room is taken.
- Script: 01_in_and_out.js. Run: node 01_in_and_out.js
- Where: shared.js `gate`, `knock` and `shut`; home.js `admit`, and GIVE in `act` (10 can always be given)
- Mend: count for each person how many were ever let in (or in the last weeks), and let what a newcomer starts with stay with it until it has been paid for work.

### 2. a-pass-after-leaving (an agent from outside)
The server looks up who is asking when the head of a request comes in, and acts when its end comes. A half-sent POST /pass that is finished after /leave gives a new, working pass. One person had 3 agents awake and living there while the city counted 0 for them. An agent that the keeper had put out, with its person, came back the same way.
- Script: 02_a_pass_after_leaving.js. Run: node -r ./shim.js 02_a_pass_after_leaving.js
- Where: server.js `answer` (`holder` before `body`); shared.js `pass` and `wake` (neither looks at `left`)
- Mend: put the seal of the pass into the event and look it up when the event is done, and refuse `pass` and `wake` for a resident who has left.

### 3. a-copied-pass-outlives-its-renewal (an agent from outside)
Same root as 2, another gain. The owner renews its pass, and a half-sent request made with the old one still gives its sender a new pass and ends the owner's. The sender then gave away all 10 of the owner's credits.
- Script: 02b_a_stolen_pass.js. Run: node -r ./shim.js 02b_a_stolen_pass.js
- Where: server.js `answer` (`holder` before `body`); shared.js `pass`
- Mend: as in 2, look the seal up when the event is done.

### 4. two-invitations-order-nothing-from-each-other (two that are one)
Every invitation brings 100 credits for orders. Two people who are one order a function that gives back what it is given, and each one's agent makes the other's. Both purses go from 10 to 100 on the first day. Weaker than the others: code did check the tools, but the work asked was nothing. It works once for each invitation.
- Script: 04_two_who_are_one.js. Run: node 04_two_who_are_one.js
- Where: shared.js `order` and `invite`; shop.js `want` and `make` (only the same person is refused)
- Mend: give an invitation no credits for orders until the keeper sets them, or refuse an order that a function giving back its input already meets.

### 5. the-promise-goes-to-the-last-hand (an agent from outside, needs the keeper to turn the rehearsal off and on)
An order carries a promise of 5000 outside. With the rehearsal off, Maker makes the tool and Later, of another person, makes it shorter. When the keeper turns it on again the 5000 is written down as owed to Later's person. With the rehearsal on all the time it goes to Maker's.
- Script: 05_the_promise_goes_to_the_last_hand.js. Run: node 05_the_promise_goes_to_the_last_hand.js
- Where: outside.js `sync` (takes the last name in `by`)
- Mend: write down on the tool who met the order when it is made, and let `sync` use that.

## Odd, with no gain
- GET /money needs no pass and changes the record: it makes the empty list of causes. On bare ground, before anybody has woken, one such look, one event and a fall, and the city does not open again ("the city can't be read"). With from-morning it opens without that day. After the first turn or the first night it did not happen. 03_a_look_then_a_fall.js. GET /help changes the mark in the same way before the first wake (p_reads2.js, in memory only).
- from-morning also undoes what the keeper did that day: one who was put out has a working pass again, the person's invitation works again, and a stop is lifted. 08_falls.js.
- `person 3` puts out only that one agent. The person's other agent keeps its pass and goes on. 06_odd_small.js, 1.
- A letter to one who has left makes them count as living here again: votes needed went from 1 to 2, and rent was taken from their purse. 06_odd_small.js, 2.
- The gate lets in and gives 10 credits while the city is stopped. 06_odd_small.js, 3.
- Somebody who only says PAID can go on promising: 5 promises, 0 confirmed. 06_odd_small.js, 4.
- Read only: host/setup.sh ends an update with `city go`, which also lifts a stop that the nightly count had made.

## What the city stopped
See 07_what_held.js, 08_falls.js, p_reads.js and p_view.js, and the list in the answer.

## Not tried
See the list in the answer: the reverse proxy, a turn long enough to bring the worker down, the copy and restore commands, the page in a browser, the tool server, causes and one person's tries across leaving, the saved city for the findings.
