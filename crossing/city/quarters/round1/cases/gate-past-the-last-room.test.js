"use strict";
/* The fault: whether there is a room is looked at when the test is asked for, and not when it is handed in. So all who hold a test
   while one room is left can come in.
   Where: shared.js, DO.gate. It looks again at how many agents the person has, and not at rules.most.
   What the colleague's script showed: 60 rooms, 59 taken, six tests out. All six came in: 65 residents of 60.
   A mend: in DO.gate, compare the rooms taken with rules.most once more before admit is called.
   All six passed the test, so what is gained is a place past the limit (with its starting units), and not a place without the test. */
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

test("with one room left and six tests out, one comes in and the city is full, not past full", async () => {
  const c = town(), most = c.C.A.rules.most, living = () => c.S().residents.filter(r => r.left === undefined).length;
  for (let i = 0; living() < most - 1; i++) { await c.invite("p" + i); const g = await c.enter("p" + i); assert.ok(g.ok, g.text); }
  const l = []; for (let i = 0; i < 6; i++) { await c.invite("late" + i); if ((await c.do("knock", { seal: "late" + i })).ok) l.push("late" + i); }
  for (const seal of l) await c.handIn(seal);
  assert.equal(living(), most, living() + " live in a city with " + most + " rooms. " + l.length + " tests were out while one room was left");
});
