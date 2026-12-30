"use strict";
/* The fault: while the rehearsal is off no promise is written down. When it's turned on again, a tool made in between has its promise
   written to whoever rewrote it last, and not to whoever made it. If that is the payer's own agent, the payer owes itself.
   Where: outside.js, sync, which takes the last name in the tool's list of makers.
   What the colleague's script showed: Maker made what was ordered, another only shortened it, and the 1,000,000 was written down as
   owed to the person of the one who shortened it. In a second run that was the payer, who then had 1 of 1 promise kept.
   A mend: take the first maker, who met the order, and not the last, or note the maker's person on the tool when it is made.
   It takes the keeper's two switches, so an agent can't bring it about alone.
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

for (const own of [false, true]) test("the promise goes to whoever made what was ordered, and not to " + (own ? "the payer, whose own agent shortened it" : "somebody who shortened it") + ", when the rehearsal is turned off and on again", async () => {
  const c = town({ outside: "rehearse" }), p = (await c.invite("payer")).person, m = await c.come("Maker"), x = await c.come("Rewriter", own ? p : undefined);
  assert.ok((await c.order("payer", order("summer", "It adds up the numbers from 1 to the number it is given.", "10 is 55\n20 is 210\n50 is 1275\n70 is 2485", 1000000))).ok); await c.do("outside", { on: false });
  await c.go(m, "MAKE: summer\n(n) => {\n  let s = 0;\n  for (let i = 1; i <= n; i++) s += i;\n  return s;\n}\nEND"); await c.go(x, "MAKE: summer\n(n) => n * (n + 1) / 2\nEND"); const t = H.shop.find(c.S(), "summer"); assert.deepEqual(t.by, [m, x], "one made it and the other made it shorter");
  await c.do("outside", { on: true }); const l = c.C.A.dues || [], maker = c.r(m).person;
  assert.deepEqual(l.map(d => [d.n, d.to]), [[1000000, maker]], "1000000 was promised for making it. The maker's person is " + maker + ", the payer is " + p + " and the one who shortened it belongs to " + c.r(x).person + ". It's written down as owed to " + (l.map(d => d.to).join(", ") || "nobody"));
});
