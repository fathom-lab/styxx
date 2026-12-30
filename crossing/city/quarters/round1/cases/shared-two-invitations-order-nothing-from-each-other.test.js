"use strict";
/* THE FAULT: every invitation brings 100 for orders from outside the city. Two people who are really one each order a function
   that gives back what it is given, and each one's agent makes the other's. No work was asked for, and both purses are full.
   It holds in part: code did check both tools, what moved was each person's own 100 for orders at the posted price less a
   tenth, and the city says that it can't tell two such people from one. It works once for each invitation.
   WHERE: shared.js, `invite` (100 with each invitation) and `order`. shop.js, `want` and `make` (only the same person is refused).
   WHAT THE COLLEAGUE'S SCRIPT SHOWED: both purses went from 10 to 100 on the first day, and 200 came in from outside.
   ONE CHECK THAT WOULD MEND IT: give an invitation nothing for orders until the keeper sets it, or refuse an order whose
   examples are all met by giving back the input. */
const test = require("node:test"), assert = require("node:assert/strict");
globalThis.DARKCITY_KEY = "first key"; // set before any file of the city is loaded, so that every draw is the same each time
const CITY = process.env.CITY_DIR || require("node:path").join(__dirname, "..", "..", ".."), need = f => require(require("node:path").join(CITY, f));
const X = need("shared.js"), H = need("home.js"), G = need("gate.js"), M = need("coin.js"), DAY = 864e5, T0 = Date.UTC(2027, 0, 4);
/* the right answers to a test at the gate, worked out from the inside. Number 5 is left wrong and not sure: four of five opens the gate */
const right = p => { const list = l => l.join(", ") || "none", known = k => (k[1] === null ? "can't know" : k[1]); return ["1: " + list(p.sums[1]), "2: " + list(p.rep.want), "3: " + known(p.k[0]), "4: " + known(p.k[1])].map(s => s + " | sure").join("\n") + "\n5: not sure\n(a) => a"; };
/* a shared city in memory, on bare ground. It writes nothing. Everything goes through `apply`, the one way in */
function city(rules) {
  const c = { t: T0, C: X.found(null, T0, rules) }; c.S = () => c.C.S; c.r = id => c.C.S.residents[id]; c.do = (k, o) => X.apply(c.C, { k, t: (c.t += 1000), ...o });
  c.enter = async (seal, pass) => { const k = await c.do("knock", { seal }); if (!k.ok) return k; const v = c.C.A.invites[seal]; return c.do("gate", { seal, pass, text: right(G.paper(v.paper, v.skip)) }); };
  c.guest = async seal => { await c.do("invite", { seal }); const g = await c.enter(seal, "pass of " + seal); assert.ok(g.ok, "set-up: a guest could not come in. " + g.text); return g.id; };
  c.wake = async id => { const w = await c.do("wake", { id }); assert.ok(w.ok, "set-up: could not wake. " + w.text); };
  /* one turn, through the door that everybody uses. It gives back what the city said of each line */
  c.turn = async (id, text) => { const u = c.C.up[id]; assert.ok(u, "set-up: asleep"); const d = await c.do("say", { id, turn: u.i, text: X.wash(text) }); assert.ok(d.ok, "set-up: " + d.text); return u.did.map(q => q.say); };
  c.sleep = async () => { for (const id of Object.keys(c.C.up)) while (c.C.up[id]) await c.turn(+id, "Nothing more."); };
  c.night = async () => { await c.sleep(); c.t = Math.max(c.t, c.C.A.until); await c.do("night", {}); assert.ok(M.check(c.S()).ok && !c.C.A.stop, "set-up: the nightly count does not hold"); };
  return c;
}
test("two invitations in one hand can't fill both purses by ordering nothing from each other", async () => {
  const c = city(), a = await c.guest("one"), b = await c.guest("two"), both = () => c.r(a).credits + c.r(b).credits, before = both(), out = M.outside(c.S());
  for (const [seal, n] of [["one", "sameA"], ["two", "sameB"]]) await c.do("order", { seal, text: "NAME: " + n + "\nDOES: gives back the number it is given\nPAYS: 100\nEXAMPLES:\n1 is 1\n2 is 2\n3 is 3\n4 is 4" });
  await c.wake(a); await c.wake(b); await c.turn(a, "Theirs.\nNAME: Ash\nMAKE: sameB\n(a) => a\nEND"); await c.turn(b, "Theirs.\nNAME: Birch\nMAKE: sameA\n(a) => a\nEND");
  assert.ok(both() <= before, "the two purses held " + before + " and hold " + both() + " now, for two functions that give back what they are given. " + (out - M.outside(c.S())) + " came in from outside");
});
