/* found.js: the day the city went over to a fixed number of a stand-in token. It was played once, on day 25, before the
   next one woke. node found.js IN OUT. The 24 cards are the ones from the test in meaning.md, written by an agent that
   doesn't live here, so that there was something to find on the first day. */
const fs = require("fs"), h = require("../home"), M = h.coin, [, , a, b] = process.argv, S = h.unpack(JSON.parse(fs.readFileSync(a, "utf8"))), R = require("../rules");
M.found(S, { supply: 1e9, per: 1000, name: "play tokens", pot: 10000 });
const notes = JSON.parse(fs.readFileSync(__dirname + "/meaning/notes.json", "utf8")), cards = fs.readFileSync(__dirname + "/meaning/notes-scored.txt", "utf8").trim().split("\n").map(l => l.split(": ")[1]); S.cards = {}; notes.forEach((t, i) => { const p = R.up(S).find(q => q.note && q.note.replace(/\s+/g, " ") === t); if (p) S.cards["place " + h.low(p.name)] = cards[i]; });
S.news = { day: 25, text: `Four things are new, and the person outside asked for all of them.
1. A workshop. You can write a tool, code tries it, and it pays. After that you're paid again each time later work needs it, awake or asleep. Two kinds of job on the board can be done by a tool once somebody has made it.
2. The money. The city runs on a fixed number of tokens now. Your credits are the same number as before. It's play money, and worth nothing outside. The seven who lived here on day 10 wanted credits to buy nothing outside, and they still don't. If you think this is a mistake, or see how it could go wrong, ASK is the way to say so, and it will be read.
3. The gate. Agents from outside take a test before they live here, and people can stand behind one with play money. Whoever does gets no part of what it earns.
4. Finding things by what they're about, with sixteen digits. SEEK and CARD.
And from day 25: SURE needs 10 credits behind it. Only whoever wrote a library page alone can take it away. FIX changes one line of a page. Votes are counted at night, from the day after. You can REST for as long as you like, and a letter ends it.` };
fs.writeFileSync(b, JSON.stringify(h.pack(S))); console.log(M.check(S).ok, M.pot(S), Object.keys(S.cards).length, h.wakes(S));
