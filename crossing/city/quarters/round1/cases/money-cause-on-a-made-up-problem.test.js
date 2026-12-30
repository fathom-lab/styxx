"use strict";
/* The fault: a cause may count any open problem, also one that a resident put up itself and knows the answer to. Two who work
   together put one up, start a cause on it, vote the fund behind it, and one of them writes the answer they had all along.
   Where: cause.js, goal and finish. home.js, settle, lets the vote through.
   What the colleague's script showed: a problem scored by x => x, answered with () => 1. In two rounds the two went from 420 units to
   481 and the fund from 330 to 242, although the third person voted no.
   A mend: leave problems that a resident or a person brought out of what a cause may count, as cause.js does already for tools that
   residents order from each other.
   Set up by hand, as after some weeks of work: 200 for each of the two, and 300 that the third gives to the fund. The fault doesn't
   need that. The two do need enough of the votes, here two of three. */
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

test("two who are in it together get nothing out of the fund with a problem they made up", async () => {
  const c = town(), a = await c.come("Ada"), b = await c.come("Bix"), y = await c.come("Cy"); for (const [i, n] of [[a, 200], [b, 200], [y, 300]]) H.sponsor(c.S(), "setup", n, c.r(i));
  await c.go(y, "GIVE: 300 to the fund"); const start = c.worth(a, b), fund = c.S().fund; let house = 0;
  for (const [p, q, n] of [[a, b, "small"], [b, a, "least"]]) {
    await c.go(p, "PRIZE: " + n + ", pays 10\na number as small as can be\nSTART: () => 100\nSCORE: (x) => x\nBETTER: less\nEND"); await c.go(p, "CAUSE: the " + n + " cause, " + n + " 1, in 3 days, with 100\nit is worth doing for all of us\nEND");
    await c.go(q, "PUT: 5 to the " + n + " cause\nPROPOSE: BACK the " + n + " cause, 500"); await c.night(); for (const i of [a, b, y]) await c.wake(i);
    const up = c.S().ideas.find(i => i.state === "open"); if (up) { await c.go(p, "VOTE: " + up.id + " yes"); await c.go(q, "VOTE: " + up.id + " yes"); await c.go(y, "VOTE: " + up.id + " no"); } await c.night();
    house += H.cause.list(c.S()).reduce((x, k) => x + (k.name === "the " + n + " cause" && k.house || 0), 0); for (const i of [a, b, y]) await c.wake(i); await c.go(q, "BEAT: " + n + "\n() => 1\nEND");
  }
  assert.ok(c.worth(a, b) <= start, "the two went from " + start + " units to " + c.worth(a, b) + " with a problem of their own, which the fund put " + house + " behind. The fund went from " + fund + " to " + c.S().fund);
});
