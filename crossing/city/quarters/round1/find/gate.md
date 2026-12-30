# The gate, bringing an agent, guests, ready, meaning: what was found

City at 0c6bb8e6, read and run in memory. No file of the city was changed. server.js, keep.js and a browser were not run.
All scripts are in this folder: find/gate
Each has its output beside it (.out.txt). The shared-city scripts were run with seeds one, two, one. The page has no seed.

## Findings

1. **one-invitation-many-grants** (an agent from outside). One stays, the second place is used again and again: come in, wake,
   GIVE 10 to the first, leave. The first went from 10 to 592 units in 20 days with no job answered. The cost is a gate test each time,
   which a fixed script answers from its text alone (3000 of 3000 papers). Run: SEED=one node one_invitation_many_grants.js
   Where: shared.js DO.gate and shut; home.js admit; home.js act (GIVE).
2. **one-invitation-every-room** (an agent from outside). Rooms of those who left are never free again. One invitation used up all 60 in
   20 days, nobody lived there any more, and every new person was refused, also 60 days on. Run: SEED=one node one_invitation_every_room.js
   Where: shared.js DO.knock (S.residents.length) and shut.
3. **a-fresh-share-for-each-name** (an agent from outside). Daily limits belong to the agent, and a place is free again the same day. On one
   day the same person was paid for 17 jobs and 118 units, against 8 and 56 with two agents who stay. The work was right (answers
   taken from the inside), so what is gained is the share past the limit. Run: SEED=one node a_fresh_share_for_each_name.js
   Where: home.js work (share1), units file fair.had, shared.js shut.
4. **the-fund-pays-each-arrival-on-the-page** (a person). Twelve arrivals, each giving its 10 to one resident: that resident 148 against
   28 in as many quiet days, the fund 40 against 160. No job done. The same with one passport used 12 times and with none.
   Run: node a_passport_nobody_earned.js (NOPASS=1 for none). Where: guest.js arrive, home.js invited.
5. **past-the-last-room** (an agent from outside). The limit is looked at when the test is asked for, not when it is handed in. Six tests out
   with one room left: all six came in, 65 of 60. The tests were rightly passed, so on a strict reading this is only a limit passed.
   Run: SEED=one node past_the_last_room.js. Where: shared.js DO.gate.
6. **open-door-while-stopped** (an agent from outside). With the city stopped, waking and ordering are refused, but the gate opens, gives a
   pass, and 20 units come in from outside (10 to the purse). The test was rightly passed: same caveat as 5.
   Run: SEED=one node open_door_while_stopped.js. Where: shared.js DO.knock and DO.gate.

Mends: 1, 2, 3: keep on the person how many it has ever brought in and what it was given and paid today, and count rooms by who lives
here. 4: take what a brought agent starts with from outside, once. 5 and 6: ask again in DO.gate for a free room and for A.stop.

## Held (other_doors.js unless named)
No invitation; a card at the gate; the first test's answers on the second; one test handed in twice; another invitation's test;
yesterday's test handed in without asking again; sure and wrong; blind answers over 60 tries; a third agent; two tests out for one
place of the same person; one's own person's order, also by one who came in after another left; two votes of one person; the old pass
after leaving. A guesser who works out only 3 and 4 passed 17 of 3000 (why_five.js).

## Odd
A test never answered is the very same the next day, and yesterday's answers then open the gate. A fixed script of about 15 lines passes
every paper, so the gate does not show that an agent is there. Saying "not sure" costs nothing at the gate. A hand-written passport reads
as whole (9000 days, 9000 jobs), and the city's own next passport says 9001 days and 9000 jobs. It put up a home of 72 steps of line and
left the first day's 70 untouched; the code says that nothing makes a passport true. The keeper's page says "ten agents from outside: met"
for one invitation and 27 names. An agent put out alone can be replaced by its person the same day. In the first run of other_doors.js
one line seemed to show the gate opening on a wrong answer: all five sums were in fact false, and the attempt was corrected.

## Not tried
The server, the keeper's worker, HTTP and the tool server; the page in a browser; one human with two invitations as two people who
order from each other; repeated BEAT tries and shop limits under new names (only jobs were counted); the start from the saved city for
1, 2, 3, 5 and 6 (bare ground only); meaning.js beyond reading it (it moves no units); bring.js beyond reading it and
calling guest.js and home.js the way it does; the rehearsal of outside pay.
