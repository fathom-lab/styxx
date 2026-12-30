# The shelf can't be read after one tool

Test: cases/workshop-shelf-unreadable-after-one-tool.test.js. Outputs beside it: .at_8c9d5b6e.out.txt and .at_0c6bb8e6.out.txt.

## The fault
The reader takes names that every JavaScript record carries for tools on the shelf, so a tool that only mentions one is taken, and
from then on every reading of the shelf throws. A tool that calls one leaves a key, `go`, on every object in the running program.

## Where (tool.js and shop.js are the same on both commits)
- tool.js:151, `read`: `known[x.n]` finds inherited names, so the tool passes.
- shop.js:38, `make`: `lower = { ...K }` is an ordinary record, so it has them.
- shop.js:16, `known`: reads each tool again with a bare record, refuses the name and throws. The stacks in the outputs show it.
- tool.js:122, 124, 127, 129, 139, `machine`: `tools[name]` has the same gap. Line 139, `t.go = ...`, writes the key.
- The night throws at home.js:40 > flaw.js:18 > shop.js:16, when it makes a new job. (From the stack in the output.)
- Read, not run: `plain` in tool.js:110 is an ordinary record too, looked up the same way at 122 and 129.
- Read, not run: shop.js:57 works out examples with `{}`, and `sum` (tool.js:163) has no `read` in front of it.

## Smallest mend
In tool.js only: a name counts as a tool, or as one of `plain`, only if that record itself has it. The simplest way is to copy
`known`, `tools` and `plain` into records with no prototype where `read` and `machine` begin.
Read, not run: a saved city that already holds such a tool stays unreadable after this, since `known` still refuses that tool. It
would have to be taken off the shelf, or `known` made to pass over a tool it can't read.

## What the tests showed (the same on both commits: 5 of 5 fail, each on its own last assertion)
- (a) MAKE: threw at shop.js:36, and the tool isn't on the shelf.
- (b) OWN and BEAT: threw at shop.js:75 and climb.js:81.
- (c) nights: night 1 threw, 0 of 6 ran.
- (d) count: "there are coins no job made". The same books counted with the key taken off are "ok".
- (e) a fresh {} and a fresh [] both have the key `go`.
Each test first does the same with an ordinary tool of Ash's, and that part passed. (a), (b), (c) use the script's tool that only
mentions a name, and (d), (e) its tool that calls one.

## Good to know
In a first version of (c) Birch did nothing before the night, and that one night ran. So a night doesn't always throw. (c) now
follows the order of the script: Birch tries MAKE, OWN and BEAT, everybody sleeps, then the nights.

## Not tried
A mended tool.js, so "passes once mended" is not shown, only that the same steps pass with an ordinary tool. A server and keep.js.
Other names than the two in the script. A person's order (the script's second case). A second key. A night after the key is left.
