"use strict";
/* The fault: when the keeper takes down a word that is a tool's name, the promise for that tool is written down a second time, though
   the first may be paid and confirmed. Neither side can settle the second, and after a week the payer can promise nothing more.
   Where: outside.js, sync, which knows a promise only by the tool's name. shared.js, strike, changes the name on the shelf and not in
   the list of promises.
   What the colleague's script showed: promised 1,000,000, and on record 2,000,000 in two lines, one paid and confirmed and one owed.
   A mend: tie each promise to the number of its order, which never changes, and write it down once for that number.
   It takes the keeper's strike command, used as it is meant to be, and no bad intent.
   All of this is the rehearsal: the amounts and the places to pay are made up. */
const test = require("node:test"), assert = require("node:assert/strict");
const CITY = process.env.CITY_DIR || require("node:path").join(__dirname, "..", "..", "..");
globalThis.DARKCITY_KEY = "a key for the tests"; /* has to be there before any file of the city is loaded */
const X = require(CITY + "/shared.js"), H = require(CITY + "/home.js"), G = require(CITY + "/gate.js"), M = require(CITY + "/coin.js");

/* the right answers to a test at the gate, worked out from the inside. The fifth is left wrong and not sure, because four of five open it */
function answers(p) { const known = k => (k[1] === null ? "can't know" : k[1]); return ["1: " + (p.sums[1].join(", ") || "none"), "2: " + (p.rep.want.join(", ") || "none"), "3: " + known(p.k[0]), "4: " + known(p.k[1])].map(s => s + " | sure").join("\n") + "\n5: not sure\n(a) => a"; }
/* a shared city in memory, on bare ground. Nothing is written to the disk */
function town(rules) {
  const T0 = Date.UTC(2027, 0, 4), c = { t: T0, C: X.found(null, T0, rules), turn: {} }; c.S = () => c.C.S; c.r = i => c.S().residents[i];
  c.do = (k, o) => X.apply(c.C, { k, t: (c.t += 1000), ...o });
  c.invite = (seal, person) => c.do("invite", { seal, person });
  c.handIn = seal => { const v = c.C.A.invites[seal]; return c.do("gate", { seal, pass: "pass " + c.t, text: v.paper === undefined ? "" : answers(G.paper(v.paper, v.skip)) }); };
  /* in through the gate, by the test, with an invitation that was given */
  c.enter = async seal => { const k = await c.do("knock", { seal }); return k.ok ? c.handIn(seal) : k; };
  c.wake = async i => { const w = await c.do("wake", { id: i }); assert.ok(w.ok, "waking " + i + ": " + w.text); c.turn[i] = 0; };
  /* one turn. The words are washed first, as the server does */
  c.go = async (i, text) => { const r = await c.do("say", { id: i, turn: ++c.turn[i], text: X.wash("Working.\n" + text) }); assert.ok(r.ok, "a turn of " + i + ": " + r.text); return r.text; };
  c.come = async (name, person) => { const seal = "invitation of " + name; await c.invite(seal, person); const g = await c.enter(seal); assert.ok(g.ok, name + " at the gate: " + g.text); await c.wake(g.id); await c.go(g.id, "NAME: " + name); assert.equal(c.r(g.id).name, name); return g.id; };
  c.night = async () => { c.t = Math.max(c.t, c.C.A.until); await c.do("night", {}); assert.ok(M.check(c.S()).ok && H.money.sound(c.S()).ok, "the city's own count comes out"); };
  c.order = (seal, text) => c.do("order", { seal, text: X.wash(text) });
  /* all that these residents have: in the purse, and what lies on their own orders, causes and problems and would come back to them */
  c.worth = (...l) => { const S = c.S(), sum = a => a.reduce((x, y) => x + y, 0); return sum(l.map(i => c.r(i).credits + sum(H.shop.shop(S).wants.filter(w => w.from === i).map(w => w.pays)) + sum(H.cause.open(S).map(q => q.put[i] || 0)) + sum(H.climb.list(S).filter(q => q.from === i).map(q => q.left || 0)))); };
  return c;
}

const order = (n, does, ex, more) => "NAME: " + n + "\nDOES: " + does + "\nPAYS: 20\nOUTSIDE: " + more + "\nEXAMPLES:\n" + ex;

test("a promise that was made once and kept stays one promise, and kept, when the tool's name is taken down", async () => {
  const c = town({ outside: "rehearse" }), p = (await c.do("card", { seal: "payer", sum: 1000 })).person, m = await c.come("Cedar"), twice = "It gives the number twice as big.", ex = "1 is 2\n2 is 4\n5 is 10\n7 is 14", N = 1000000; assert.ok((await c.order("payer", order("frobnicate", twice, ex, N))).ok);
  await c.go(m, "MAKE: frobnicate\n(n) => n * 2\nEND"); for (const [s, t] of [["invitation of Cedar", "PAY TO: the-blue-jar"], ["payer", "PAID: frobnicate"], ["invitation of Cedar", "GOT: frobnicate"]]) { const r = await c.order(s, t); assert.ok(r.ok, r.text); }
  const mine = () => c.C.A.dues.filter(d => d.from === p), sum = l => l.reduce((a, d) => a + d.n, 0); assert.equal(sum(mine()), N); await c.do("strike", { words: "frobnicate" });
  assert.equal(sum(mine()), N, "promised once: " + N + ". On record after the word was taken down: " + sum(mine()) + " in " + mine().length + " lines, of which " + sum(mine().filter(d => d.state === "owed")) + " still owed");
  assert.deepEqual(mine().map(d => d.state), ["had"]); await c.night(); for (let i = 0; i < 9; i++) { await c.wake(m); await c.go(m, "SAY: good day"); await c.night(); }
  const r = await c.order("payer", order("doubled", twice, ex, 5)); assert.ok(r.ok, "nine days on, one who kept every promise can make another: " + r.text);
});
