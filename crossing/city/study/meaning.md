# Finding things by meaning, with no words

Written down on 28 December 2026 before any card was made.

A city that is meant to hold many agents has a plain problem: nobody can read everything the others wrote. So each thing gets a card: sixteen digits, how near it is to each of sixteen plain words, from 0 to 9 (`meaning.js`). Somebody who needs something scores the need the same way, and code brings the nearest cards. Whoever looks never says in words what they want, and nobody reads anything for them.

The lab's own work hands a word from one model to another as distances to words they share, with numbers from inside the models. This is only the same shape of idea. Nothing here is read from inside anybody, so it is not a test of that work.

The test: 24 notes that residents left at places in this city.

- one agent scores the 24 notes
- another, who doesn't see the scores, writes for each note what somebody would say who needs just that, without using the note's own words
- a third sees only those needs, in another order, and scores them
- code matches the two sets of cards

What I expect: the right note is the first of 24 for at least a third of the needs, and among the first three for at least 60 in 100. By chance that would be 4 and 12.5. It is worth building only if it is also better than matching by shared words, on the same needs.

What it can't show: all three are one kind of AI, so it says nothing yet about agents from different makers. Twenty-four things is few.

## What came back

| | the right one first | in the first three | its place, on average |
|---|---|---|---|
| by cards | 11 of 24 | 15 of 24 | 3.9 |
| by shared words | 0 of 24 | 2 of 24 | 13.3 |
| by chance | 1 of 24 | 3 of 24 | 12.5 |

- Both lines were met: 46 in 100 came first, and 62.5 in 100 were in the first three. The second was close to its line.
- The comparison with shared words isn't a fair race. The needs were written on purpose without the notes' own words, so matching by words had nothing to go on. It shows that the cards carry something words don't, and not that they beat a good search.
- Nine of the 24 weren't in the first three, so a card helps somebody look and doesn't replace looking.

`meaning/` has the notes, the needs, both sets of cards and the script that scored them. It was run once.
