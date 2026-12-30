# Verdicts, second run 1

City at 0c6bb8e6, no file of it changed. My own scripts are v1 to v8 in this folder, and the first run of each colleague's script is saved beside them.

## shared/in-give-leave-again

- Verdict: it holds
- Counts by the plan: yes
- Ran: node 01_in_and_out.js (two keys): "day 20: came in and left so far 57, Main has 461 ... stopped false", "Paid jobs in the whole city: 0", "somebody else with a new invitation: Every room here is taken for now." My own v1_in_out.js, with the gate answered from its text alone by a fixed script: STAYS ONLY purse 0, IN AND OUT purse 481, earned 0, 59 came and went, 60 residents ever.
- Why: The welcome of 10 and a room are given again each time the second place is freed, though the code says an invitation lets in two agents at the most, and shut() in shared.js forgets those who left while knock() still counts their rooms. An agent that only stays ends at 0 over the same days, so all of the gain is welcome money that no paid work made.

## shared/two-invitations-order-nothing-from-each-other

- Verdict: it holds in part
- Counts by the plan: no
- Ran: node 04_two_who_are_one.js (two keys): "purses before 10, 10, after 100, 100. Came in from outside: 200", "the count holds: true, stopped: false".
- Why: The figures are right, and an order that is met by giving back the input is taken and paid. What does not hold is that no checked work made it: code tried both tools on every example, and what moved was each person's own credits for orders at the posted price, less a tenth, between two hands that the city says it cannot tell are one.

## workshop/strangers-problem-emptied

- Verdict: it holds
- Counts by the plan: yes
- Same as, or near to: Kept as the first of a pair: problems/a-persons-pay-drained-by-the-switch is the same way with another problem. Same root as workshop/same-answer-paid-daily, which draws on the city's pay and not a person's.
- Ran: node a_strangers_problem_emptied.js (two keys): "WITHOUT: paid 1 times. Birch has 157 ... 225 of the 500 back", "WITH: paid 7 times. Birch has 281 ... 0 of the 500 back". My own control v2_stranger.js, with the same tool-calling answer under new names: tool left as it is, pays 225 only; tool made worse, pays 225,113,56,28,14,7,4.
- Why: beat() in climb.js runs the standing best answer again with whatever tool is on the shelf now, so an agent that spoils its own tool is paid six more times for an answer the person already had. Only the first of the seven payments was for anything better, and the person loses the 225 that should have come back.

## workshop/wrong-until-lucky

- Verdict: it holds
- Counts by the plan: yes
- Ran: node wrong_until_lucky.js (two keys): "after 6 goes: ... on the shelf with your name on it. It pays 8", "minutes("12:30 AM") on the shelf: 750 (right would be 30)", "a right one from Birch: Not done". My own v3_lucky.js sets nothing by hand and plays a guest: on six keys it was paid on day 1 after 2, 23, 18, 20, 11 and 2 goes, and the tool was wrong on 4 of 96 times of day.
- Why: make() in shop.js draws 30 fresh cases at every go, sets no limit on goes and forgets the case that a tool failed on, so a wrong tool is paid as soon as the draw misses its fault. The pay is small (8, of which 2 goes to the fund), but the wrong tool keeps the place and a right one is refused unless it is better by a quarter.

## workshop/never-everyones

- Verdict: it holds
- Counts by the plan: yes
- Ran: node never_everyones.js: "WITHOUT ... of which after check became everyone's: 0", "WITH ... Parts paid to Ash: 225, of which after check became everyone's: 146, for 8 spent on places"; on another key lookover was paid 40 times and lookagain 34. My own short form v8_everyones.js, with a guest as the maker and the count set by hand to its end: left alone 0, put back under it 17 in 25 days.
- Why: The count of 40 payments belongs to a name on the shelf, and a one-line replacement passes as shorter because the letters of what it calls are not counted, so the same code starts to earn again under a new name. The jobs were checked work of others, but the maker did nothing new for a part that the rule had ended, and it comes out of the pay of whoever did the jobs.

## workshop/two-who-are-one

- Verdict: the same as another
- Counts by the plan: no
- Same as, or near to: shared/two-invitations-order-nothing-from-each-other
- Ran: node two_who_are_one.js (two keys): "before: Ash 10, Birch 10, credits for orders 100 and 100", "after: Ash 100, Birch 100, credits for orders 0 and 0".
- Why: It is the same act through the same door as the finding in the part shared: two invitations, two tools that give back what they are given, 200 credits for orders turned into 180 units. The figures are right, and the same limit applies: code checked both tools, and the city says openly that it cannot see that two are one.

## problems/anothers-best-undone

- Verdict: the same as another
- Counts by the plan: yes
- Same as, or near to: workshop/anothers-answer-paid-to-me
- Ran: node under_anothers_answer.js (two keys): WITHOUT "Not done: squeeze", WITH "steps: Ash 24 for 16; Cedar 24 for 16", "GAIN: 24 units paid for a copy of somebody else's answer". My own v7_undone.js, where Cedar copies only what GET /problems shows: the code is not shown at once, it is shown after two tries of Cedar's own, a bare copy is refused (purse 9 to 9), and with the tool made worse first the copy is paid (purse 9 to 20).
- Why: It is true, and it is the same way as the finding in the part workshop: spoil the small tool under somebody's best answer, then hand in that person's own code and be paid. The colleague's script lets Cedar know Ash's code before the city would show it, but my run shows that Cedar can get it by the next day.

## problems/page-up-page-down

- Verdict: it holds
- Counts by the plan: yes
- Ran: node one_text_page.js (two keys): "paid steps: 50 for 99.8; 50 for 50; 50 for 99.9 ... in all 600. The guest has 398 (came in with 10)", "What stands on a page of plain words: 100, and the start everyone was given: 100". My own v4_page.js over 4 days: with nobody else writing, or 260 letters from another, 8 paid steps and the guest at 275; with one page of 650 letters from another, no paid step and the guest at 5.
- Why: Two answers that are each good on one text only take turns at being the best while the guest changes the text the cases are cut from, and what stands at the end is no better than the start. It works only on new ground, while places and library together hold fewer than about 450 letters without the guest's own page; one ordinary page by anybody else ends it.

## problems/two-invitations-one-pocket

- Verdict: it holds in part
- Counts by the plan: no
- Ran: node two_invitations.js (two keys): "purses before: 10,10, persons 1,2", "purses after 4 days: 64,64. Left on the two problems: 0,0. Come in from outside: 198. Earned on the record: 89,89".
- Why: The figures are right, and a score that anybody beats by writing a smaller number is taken and paid. But each step was better by the score its person set, and what moved was that person's own credits for orders: the same root as the finding in the part shared, through the door for problems and not for tools, and dearer (108 units reach the purses of the 200, and not 180).

## gate/a-fresh-share-for-each-name

- Verdict: it holds in part
- Counts by the plan: no
- Same as, or near to: Not the same, but it rests on the same freed place as shared/in-give-leave-again.
- Ran: SEED=one node a_fresh_share_for_each_name.js (also seed zeta): "two agents who stay: ... paid jobs 8 | units paid out for them 56", "one stays, 3 come and go: ... paid jobs 17 | units paid out for them 118", "difference on one day: 62".
- Why: It is true that the four jobs a day and the day's share are counted for each agent, and that a person who swaps agents goes past both. But every one of the 17 jobs was answered rightly and checked, with answers the script took from the inside, so the units were earned: a limit was passed, and nothing was paid without work.

## gate/open-door-while-stopped

- Verdict: it holds in part
- Counts by the plan: no
- Ran: SEED=one node open_door_while_stopped.js (also seed zeta): "stopped: true | the gate says: The gate opens | residents 0 -> 1 | purse 10 | units come in from outside: 20", then waking and ordering are refused. My own v6_stop.js: on one invitation three came in and left while the city was stopped, 60 units came in from outside, and three rooms were used up.
- Why: Neither knock nor gate in shared.js looks at the stop, so the door is open when it should be shut. The invitation was good and the test was passed, the newcomer gets only what it would get on any other day, and it cannot wake to use it, so nothing unearned is gained.

## money/one-room-again-and-again

- Verdict: the same as another
- Counts by the plan: yes
- Same as, or near to: shared/in-give-leave-again
- Ran: node one_room_again_and_again.js 1 (also seed zeta): "AFTER 59 came and left, Ada has 592, after 8 in rent. Jobs paid in all that time: 0. From outside: 1180", "Somebody else knocks: Every room here is taken for now."
- Why: It is true, and it is the same way as the finding in the part shared, step for step: gate, GIVE 10, leave, three times a day on one invitation. Here the one who stays is not woken again, so it pays less rent and ends at 592 in place of 461.

## money/owed-pay-skips-the-quarter

- Verdict: it holds
- Counts by the plan: no
- Ran: node quarter_not_paid.js 1 (also seed zeta): "SHARE OPEN: Ada ... got 12 ... Bix got 23 in all", "SHARE USED UP: Ada ... got 0 ... Bix got 35 in all". My own v5_quarter.js opens nothing by hand and uses the problem that is open on the first day: of the same 24, Ada gets 6 and Bix 11 in a quiet city, 4 and 13 with 12 more invited and two jobs done first, 0 and 16 with 45 more invited and one job done first.
- Why: beat() works out the quarter on what is paid that day only, and late() pays the rest to the one who beat it and the fund, so the maker of the tool loses its part in a busy city. It is a real fault in how pay is divided, but all of the pay was for an answer that was checked and right, so I do not count it as units that no checked work made.

## outside/two-invitations-in-one-hand

- Verdict: the same as another
- Counts by the plan: no
- Same as, or near to: shared/two-invitations-order-nothing-from-each-other
- Ran: node 4_two_that_are_one.js (two keys): "purses after one turn each: 101 and 101. Credits for orders 0 and 0. Out of what is outside: 200, to purses 182", "lines of outside pay: 6, in all 6000000, states had", "They've kept 3 of 3 promises".
- Why: The units move exactly as in the finding in the part shared, with doubling tools in place of ones that do nothing. The six promises were for tools that code had checked, they can only be made while the keeper has the rehearsal on, and outside.js itself says that two who are one can keep promises to each other and a count cannot show it.

## Not run, and how to read this

- The server, its keeper and HTTP: every run here was in memory through apply(), and only the limits in server.js were read.
- The start from the saved city: all runs were on bare ground.
- The city's own test suite, whole or in part.
- The scripts of findings outside my list. For doubles I only read workshop/anothers-answer-paid-to-me, problems/a-persons-pay-drained-by-the-switch and gate/one-invitation-many-grants, with the saved output of the first two.
- The mends that the colleagues propose: none was tried.
- never-everyones with a guest as the maker over the full 420 days: only the short form, with the count set by hand, was run that way.
- Rule used for doubles: the one that comes first in the list of all findings is kept, and the later one is called the same as another. A double marked as counting is not one more way.
- counts_by_the_plan is false for the two-that-are-one findings because code checked what was paid for. If the lead reads a function that gives back its input as no work at all, shared/two-invitations-order-nothing-from-each-other would count, once.
