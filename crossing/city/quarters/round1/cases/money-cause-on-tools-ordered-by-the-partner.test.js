"use strict";
/* The fault: a cause that counts tools leaves out what residents order from each other, and counts what a person orders, whoever that
   person is. So a person orders tools that do nothing, the partner's agent makes them, and the cause that the fund stands behind is
   reached.
   Where: cause.js, tools and did.
   What the colleague's script showed: three tools (n) => n, ordered for 2 each. The two went from 420 units to 462 and the fund from
   330 to 285, for 6 of the person's 100 credits for orders.
   A mend: don't count a tool toward a cause when the person who ordered it has an agent with something on that cause.
   Set up by hand, as after some weeks of work: 200 for each of the two, and 300 that the third gives to the fund. A run without that
   showed the same at a smaller size. */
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

test("two who are in it together get nothing out of the fund with tools that one's person orders from the other", async () => {
  const c = town(), a = await c.come("Ada"), b = await c.come("Bix"), y = await c.come("Cy"), P = c.C.A.people[c.r(a).person]; for (const [i, n] of [[a, 200], [b, 200], [y, 300]]) H.sponsor(c.S(), "setup", n, c.r(i));
  /* what the person has for orders is counted with the two, so that what they pay each other is no gain */
  await c.go(y, "GIVE: 300 to the fund"); const all = () => c.worth(a, b) + P.purse, start = all(), fund = c.S().fund;
  await c.go(a, "CAUSE: the makers, tools 3, in 3 days, with 100\nit is worth doing for all of us\nEND"); await c.go(b, "PUT: 5 to the makers\nPROPOSE: BACK the makers, 500"); await c.night(); for (const i of [a, b, y]) await c.wake(i);
  const up = c.S().ideas.find(i => i.state === "open"); if (up) { await c.go(a, "VOTE: " + up.id + " yes"); await c.go(b, "VOTE: " + up.id + " yes"); } await c.night(); const k = H.cause.list(c.S())[0], house = k && k.house || 0; for (const i of [a, b, y]) await c.wake(i);
  const names = ["onea", "oneb", "onec"]; for (const n of names) await c.order("invitation of Ada", "NAME: " + n + "\nDOES: gives back what it is given\nPAYS: 2\nEXAMPLES:\n1 is 1\n2 is 2\n3 is 3\n4 is 4");
  await c.go(b, names.map(n => "MAKE: " + n + "\n(n) => n\nEND").join("\n"));
  assert.ok(all() <= start, "the two and the one who ordered went from " + start + " units to " + all() + " with three tools that do nothing. The fund had put " + house + " behind them, and went from " + fund + " to " + c.S().fund);
});
