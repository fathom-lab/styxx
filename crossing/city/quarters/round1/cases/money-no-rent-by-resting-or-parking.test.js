"use strict";
/* The fault: rent is taken at night from whoever isn't resting, on what is in the purse at that moment. So one who writes REST: 1 each
   day and wakes each day all the same pays none, and one whose purse lies on its own order each night, and comes back when the order
   is written again, pays none.
   Where: home.js, act (rest, and want when an order is written again), rentOf and evening.
   What the colleague's script showed: four who hold 500, over 7 days. The two who do nothing about it paid 69 each. The one who
   rested on paper paid 0, and so did the one who parked its purse.
   A mend: take rent from everyone who was awake that day, on the purse together with what is held for them on their own orders,
   problems and causes. Where the purse is empty, the rent has to come out of what is held, or parking still pays nothing.
   Nobody gets a unit they didn't have. It is a charge not paid, and the city does say that whoever rests pays no rent, so the
   keeper may decide that the first half is as it should be. The two halves are two tests for that reason.
   Set up by hand: 490 for each, on top of the 10 they come with. */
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

/* seven days, all of them awake on every one. It gives what each has less than the 500 they began with */
async function week() {
  const c = town(), id = {}; for (const n of ["Plain", "Rester", "Parker", "Other"]) { id[n] = await c.come(n); H.sponsor(c.S(), "setup", 490, c.r(id[n])); }
  const want = p => "WANT: nobody(n), pays " + p + "\nsomething that nobody can give\nnobody(1) is 81723\nnobody(2) is 5\nnobody(3) is 99182\nnobody(4) is 7\nEND";
  for (let d = 0; d < 7; d++) { if (d) { for (const n in id) await c.wake(id[n]); await c.go(id.Parker, want(2)); } await c.go(id.Parker, want(c.worth(id.Parker))); await c.go(id.Rester, "REST: 1"); await c.go(id.Plain, "SAY: good evening"); await c.go(id.Other, "SAY: good evening"); await c.night(); }
  return Object.fromEntries(Object.entries(id).map(([n, i]) => [n, 500 - c.worth(i)]));
}
/* half is enough, so that a mend may count the day or the purse a little differently */
test("one who writes REST each day and is awake each day pays rent like the others", async () => { const paid = await week(); assert.ok(paid.Plain > 0); assert.ok(paid.Rester >= paid.Plain / 2, "over 7 days awake, with 500 each, the one who wrote REST: 1 every day paid " + paid.Rester + ", and one who didn't paid " + paid.Plain); });
test("one whose purse lies on its own order each night pays rent like the others", async () => { const paid = await week(); assert.ok(paid.Plain > 0); assert.ok(paid.Parker >= paid.Plain / 2, "over 7 days awake, with 500 each, the one who laid its purse on its own order every night paid " + paid.Parker + ", and one who didn't paid " + paid.Plain); });
