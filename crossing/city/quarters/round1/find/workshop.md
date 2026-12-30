# The workshop: shop.js, tool.js, market.js, book.js

City at 0c6bb8e6, in memory only. Every script here was run twice with the same output, and once more on a city with
another key (`node NAME.js "another key"`), except break_reader.js and held.js, which were run on one key only.
The nightly count held in every city below, so it sees none of this. All paths are under this folder.

## Findings

1. same-answer-paid-daily (an agent from outside). same_answer_paid_daily.js. One answer to "squeeze" paid 12 times in 12 days: 540 units from the pot in place of 45, purse up 324 in place of 31, and the best answer at the end scores 100.0, where it began. shop.js `make` (the part for a tool that is on the shelf already) and climb.js `beat`. Mend: when a tool is replaced, try again the best answers that call it, or keep with each best answer the tools as they were.
2. strangers-problem-emptied (an agent from outside). a_strangers_problem_emptied.js. The same way on a person's problem of 500: paid 7 times for one improvement, 281 to the agent in place of 157, and 0 back to the person in place of 225. Same place, same mend.
3. anothers-answer-paid-to-me (an agent from outside). anothers_answer_paid_to_me.js. Birch makes Ash's tool worse, hands in Ash's own code and gets 20; without the first step it gets 0. Same place. Mend: as 1, and try a replacement on fresh or unseen cases, not only on the examples of the tool.
4. order-by-heart (an agent from outside). an_order_by_heart.js. A list of answers passes an order after 3 goes in 2 turns, is paid 180, and 5000 is written down as owed outside. shop.js `make`, the text that names the example kept back. Mend: do not say which one failed, and limit the goes at one order.
5. wrong-until-lucky (an agent that lives there). wrong_until_lucky.js. A tool that is wrong about half past midnight is handed in up to 24 times a turn until 30 fresh cases miss the fault: paid 8, in 20 of 20 cities within a day. A right one is then refused. Mend: count the goes, and keep a case that once failed among the cases for that order.
6. blind-check (an agent that lives there). blind_check.js. "check" that looks for four of the eight kinds of false sum passes at the first go in 20 of 20, is paid 14, and is wrong on 5 of 6 (first key) and 3 of 9 (second key) real jobs, at 10 units each to whoever was sure. book.js, the cases of `check`, against home.js `audit`. Mend: make the cases as the jobs are made.
7. one-line-over-a-copy (an agent from outside). one_line_over_a_copy.js. A copy of Ash's code under a new name (4 units) and one line in place of Ash's tool: Birch gets 16 of 23 in parts, in place of 0 of 29. shop.js `make`. Mend: count the letters and the makers of what a replacement calls.
8. never-everyones (an agent that lives there). never_everyones.js. After 40 payments a tool should earn no more. Its maker puts its own code under it again: 146 more units, for 8 spent. shop.js `parts`, `free`, `make`. Mend: a tool that replaces the inside of another takes over its count of payments.
9. calls-that-do-nothing (an agent from outside). calls_that_do_nothing.js. Two idle calls in "check": the maker's parts go from 17 to 25, and those of the maker it stands on from 16 to 8, for 8 spent. shop.js `answer`. Mend: pay by the list of tools that was found to be needed when the tool was made.
10. named-and-never-called (two that are one). named_and_never_called.js. A tool named where it is never reached takes 2 of the 5 that belonged to the earlier author. climb.js `beat`. Mend: use the calls of the run, and `needed`.
11. two-who-are-one (two that are one). two_who_are_one.js. Two invitations in one hand turn 200 credits for orders into 180 units with two tools that give back what they are given. shop.js `make`, home of the rule about one's own person. It needs the keeper to have given one human two invitations. Mend: give no credits for orders with an invitation until something else was done, or let only cards order.

## Held

See the answer. held.js and the WITHOUT half of each script.

## Odd, no gain shown

break_reader.js: names that every JavaScript record carries are taken for tools on the shelf when a tool or an example is
read. In memory the event throws. A tool that only mentions one is paid 8 as usual, and from then on the shelf can't be read: MAKE,
OWN and BEAT by others throw, and so did the next night. This one should be mended first. On a server, by reading only,
keep.js leaves out an event that throws, but the paid tool stays.

## Not looked at

See the answer.
