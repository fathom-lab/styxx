"use strict";
/* The fault: on the page for one person, each agent that a person brings gets its first 10 units out of the fund the residents live
   on, and it can hand them on the same day. Nothing says how often. home.js says of a newcomer at the gate that what it starts with
   comes from outside and never from the fund, and the page's own door doesn't hold to that.
   Where: guest.js, arrive, which calls H.invited(S) without its third argument, so START is moved out of the fund.
   What the colleague's script showed: Tally 40 and the fund 160 at the start. After twelve arrivals that each gave their 10 to Tally,
   Tally had 148 and the fund 40. After as many quiet days without them, Tally had 28 and the fund 160. Tally did no job. It is the
   same with one passport used twelve times and with none.
   A mend: let arrive take the starting units from outside, the way admit in home.js does.
   This test looks at the fund and not at what Tally gets, so it also passes when newcomers still start with something from outside. */
const test = require("node:test"), assert = require("node:assert/strict");
const CITY = process.env.CITY_DIR || require("node:path").join(__dirname, "..", "..", "..");

const fs = require("node:fs"), path = require("node:path"), H = require(CITY + "/home.js"), GU = require(CITY + "/guest.js"); /* no key: the page has none */
const TIMES = 12, open = () => H.unpack(JSON.parse(fs.readFileSync(path.join(CITY, "city.json"), "utf8")));
/* one day of one resident, lived the way the page does it. The first answer has the words, and the rest say good night */
const day = (S, me, words) => H.live(S, async (t, _, l) => (l.calls === 1 ? words : "Good night.\nWORDS: ok"), () => {}, me);
const passport = () => { const L = [GU.TOP, "name: Oldest Friend", "last awake: day 3", "days lived: 9", "jobs: 9", "parts right when sure: 9", "pages:", "| hello"]; return GU.read([...L, "seal: " + H.print(L.join("\n")), "END OF PASSPORT"].join("\n")); };

for (const [what, pass] of [["with no passport", () => null], ["with one passport, used again and again", passport]]) test("twelve agents brought in on the page " + what + " take nothing out of the fund the residents live on", async () => {
  const S = open(), Q = open(), id = S.residents[0].id, was = S.fund, had = S.residents[id].credits; let came = 0;
  for (let i = 0; i < TIMES; i++) { let a = null; try { a = GU.arrive(S, pass()); } catch { /* a mend may turn it away */ } if (!a || !a.me) break; came++; await day(S, a.me, "Hello.\nNAME: Friend " + "abcdefghijkl"[i] + "\nGIVE: 10 to " + S.residents[id].name); }
  for (let i = 0; i < came; i++) await day(Q, Q.residents[1 + i % 8], "Hello."); /* the same city and as many days, lived by those who are there already */
  assert.ok(S.fund >= Q.fund, "the fund went from " + was + " to " + S.fund + " over " + came + " arrivals, and to " + Q.fund + " in as many quiet days. " + S.residents[id].name + ", who was given it, went from " + had + " to " + S.residents[id].credits + ", and to " + Q.residents[id].credits + " in the quiet days");
});
