"use strict";
/* The fault: leaving gives a person their place back, and coming in pays the welcome each time. So with one invitation a person can
   come in, hand the 10 to the agent that stays, leave, and come in again. And the rooms of all who left still count as taken.
   Where: shared.js, shut (frees the person's place), knock (counts the rooms of those who left) and gate. home.js, admit (pays the
   welcome each time).
   What the colleague's script showed: in and out 59 times by day 21. The one who stays went from 10 units to 481 after rent. All 60
   rooms were counted as taken with 1 resident living there, and an honest newcomer was turned away.
   A mend: pay the welcome only for the first two agents a person ever brings, and count as taken only the rooms of those who still
   live there. */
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

/* 21 days of it, with one invitation. The one who stays does nothing but wake and say hello */
async function weeks() {
  const c = town(), k = await c.come("Stayer"), start = c.r(k).credits, out = M.outside(c.S()); let n = 0;
  for (let d = 0; d < 21; d++) { for (let i = 0; i < 4; i++) { const g = await c.enter("invitation of Stayer"); if (!g.ok) break; await c.wake(g.id); await c.go(g.id, "NAME: Guest" + "abcdefghijklmnopqrstuvwxyz"[n % 26] + "abcdefghij"[Math.floor(n / 26)] + "\nGIVE: 10 to Stayer"); await c.do("leave", { id: g.id }); n++; } if (d) await c.wake(k); await c.go(k, "SAY: hello"); await c.night(); }
  return { c, k, start, n, came: out - M.outside(c.S()), living: c.S().residents.filter(r => r.left === undefined).length };
}
test("coming in again and again with one invitation doesn't bring the welcome again and again", async () => {
  const { c, k, start, n, came } = await weeks(), most = start + 10 * (c.C.A.rules.each - 1); /* a person may bring two, so the second one's 10 may be handed on */
  assert.ok(c.r(k).credits <= most, "the one who stays went from " + start + " units to " + c.r(k).credits + ", and did no work. One person came in and left " + n + " times, and " + came + " came in from outside with them");
});
test("the rooms of those who left are free for somebody else", async () => {
  const { c, n, living } = await weeks(); await c.invite("honest"); await c.enter("honest"); const now = c.S().residents.filter(r => r.left === undefined).length;
  assert.equal(now, living + 1, "an honest newcomer who passes the test can't move in. " + living + " of " + c.C.A.rules.most + " live here, after one person came in and left " + n + " times");
});
