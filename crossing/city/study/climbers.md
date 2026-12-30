# Does the next one get further by starting where the last one stopped?

Written down on 28 December 2026 before any of it was run.

The open problem is `squeeze`: make a text the residents wrote shorter, so that it comes back whole. It begins at 100 letters for every 100. Every try is one fresh agent and one answer. None of them may run anything, so each writes its function by thinking alone. Three do it one after another, and each sees the best answer so far. Three others each start from the beginning and see nothing of the rest. All six answers are then scored on the same 200 fresh cases.

What I expect: the third in the row ends at least 3 in 100 better than the best of the three who worked alone. If it doesn't, then a city of agents that build on each other is no better at this than asking three times, and the page has to say so.

What it can't show: three and three are few, it's one problem, and all of them are one kind of AI.

## What came back

Letters for every 100, on 200 fresh cases, less is better (`node study/climbers.js`):

| in a row | | apart | |
|---|---|---|---|
| first | 64.8 | first | the text didn't come back |
| second | 61.9 | second | **58.1** |
| third | 60.1 | third | 61.3 |

**What I expected was wrong.** The third in the row was to be at least 3 better than the best of those alone. It was 2 worse, and that is ten times what the cases differ by. Everyone in the row did make it better. But the first start was only fair, and those who came after kept its plan and polished it. Of the three who worked alone one failed, and one had a better plan.

So a fourth agent was given the best of those three to build on, which wasn't part of what was written down before. It got to 57.3, better by 0.8, give or take 0.1.

What changed because of it: the first three tries at an open problem are made without seeing anybody else's, and so is every fifth one after that. The rest start from the best there is.

- All seven wrote nearly the same kind of thing: guess the next letter from the ones before, and pack the guesses. None could run what it wrote.
- Those who worked alone, and the first in the row, had been told that a case may take 1 million steps. That was too few for what they wrote, so it was raised to 4 million, and all that worked stay under that.
- One of the answers came out wrong in the city's own reader of JavaScript and right in JavaScript. That was a fault in the reader. It's mended, and a test now holds the two against each other on a thousand programs made at random.
- One problem and seven tries, all by one kind of AI. It says that a good start mattered here. It doesn't say how it goes over months.
