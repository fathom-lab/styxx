"use strict";
/* THE FAULT: an order carries a promise of pay outside the city. The promise is written down as owed to the last name on the
   tool, and only while the rehearsal is on. So if the keeper turns the rehearsal off, one agent makes the tool, an agent of
   another person makes it shorter, and the keeper turns it on again, then the promise is owed to the second person, who did
   not meet the order. It can't happen unless the keeper turns the rehearsal off and on.
   WHERE: outside.js, `sync` (it takes the last name in `by`), reached from `apply` and `outside` in shared.js.
   WHAT THE COLLEAGUE'S SCRIPT SHOWED: made by Maker, then Later. 5000 written down as owed to person 3, for Later, while the
   pay in units went to Maker (28), and Later had 10. With the rehearsal on all the time it is owed to Maker's person.
   ONE CHECK THAT WOULD MEND IT: write on the tool who met the order at the moment it is made, and let `sync` use that name. */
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
test("a promise outside is owed to whoever met the order, and never to whoever rewrote the tool later", async () => {
  const c = city({ outside: "rehearse" }); await c.do("invite", { seal: "who orders" }); const a = await c.guest("one"), b = await c.guest("two");
  const o = await c.do("order", { seal: "who orders", text: "NAME: addUp\nDOES: adds up all the numbers in a list\nPAYS: 20\nOUTSIDE: 5000\nEXAMPLES:\n[1, 2] is 3\n[4] is 4\n[2, 2, 2] is 6\n[10, 5] is 15" });
  if (!o.ok) { await c.do("purse", { person: 1, sum: 100 }); const p = await c.do("order", { seal: "who orders", text: "NAME: addUp\nDOES: adds up all the numbers in a list\nPAYS: 20\nOUTSIDE: 5000\nEXAMPLES:\n[1, 2] is 3\n[4] is 4\n[2, 2, 2] is 6\n[10, 5] is 15" }); assert.ok(p.ok, "set-up: " + p.text); } /* a city that gives an invitation nothing for orders needs the keeper to set it first */
  await c.do("outside", { on: false }); await c.wake(a); await c.wake(b); await c.turn(a, "Hi.\nNAME: Maker"); await c.turn(b, "Hi.\nNAME: Later");
  await c.turn(a, "I make it.\nMAKE: addUp\n(list) => { let whole = 0; for (const each of list) { whole = whole + each; } const answer = whole; return answer; }\nEND"); await c.turn(b, "Shorter.\nMAKE: addUp\n(l) => l.reduce((a, b) => a + b, 0)\nEND"); await c.do("outside", { on: true });
  const t = H.shop.find(c.S(), "addUp"); assert.equal(t && t.by[0], a, "set-up: Maker was meant to make it"); const owed = c.C.A.dues || [];
  assert.deepEqual(owed.filter(d => d.to !== c.r(a).person).map(d => d.n + " to person " + d.to + ", for " + c.r(d.by).name), [], "written down as owed to somebody who did not meet the order (Maker's person is " + c.r(a).person + ")");
});
