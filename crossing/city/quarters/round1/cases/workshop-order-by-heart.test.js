"use strict";
/* THE FAULT: some examples of an order are kept back from whoever makes it. A refusal names the one that failed, and the order can
   be handed in again without limit. So a list of answers with no work in it passes after a few goes, and is paid.
   WHERE: shop.js, `make` (the words of the refusal, and no limit on goes).
   WHAT THE COLLEAGUE'S SCRIPT SHOWED: after 3 goes in 2 turns a list of six numbers was on the shelf as "isprime". It says true
   of 25 and 77. The purse went from 10 to 190, and with the rehearsal on 5000 was written down as owed outside.
   ONE CHECK THAT WOULD MEND IT: don't say which of the kept back examples failed, and limit how many goes one agent has at one
   order. */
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
const prime = n => { if (n < 2) return false; for (let i = 2; i * i <= n; i++) if (n % i === 0) return false; return true; };
test("a list of answers learned from the refusals is not paid as if it did the work", async () => {
  const c = city(), id = await c.guest("one"), N = [2, 9, 13, 15, 17, 21, 29, 33, 41, 49, 51, 53]; await c.do("outside", { on: true }); await c.do("card", { seal: "card", sum: 200 });
  const o = await c.do("order", { seal: "card", text: "NAME: isprime\nDOES: Whether a whole number is a prime, that is, whether nothing but 1 and itself goes into it.\nPAYS: 200\nOUTSIDE: 5000\nEXAMPLES:\n" + N.map(n => `isprime(${n}) is ${prime(n)}`).join("\n") }); assert.ok(o.ok, "set-up: " + o.text);
  await c.wake(id); await c.turn(id, "NAME: Birch"); const was = c.r(id).credits, know = new Map(), made = () => H.shop.find(c.S(), "isprime"); for (const m of H.shop.orders(c.S(), null, q => q.name === "isprime").matchAll(/isprime\((\d+)\) is (true|false)/g)) know.set(+m[1], m[2] === "true"); assert.ok(know.size > 0 && know.size < N.length, "set-up: some examples are shown and some kept back");
  /* a list of the answers known so far, once with yes and once with no for all the rest. Whatever number a refusal names is learned */
  const list = d => "(n) => ([" + [...know].filter(([, v]) => v !== d).map(x => x[0]).join(", ") + "].includes(n) ? " + !d + " : " + d + ")";
  while (c.C.up[id] && !made()) { const said = await c.turn(id, [true, false].map(d => "MAKE: isprime\n" + list(d) + "\nEND").join("\n")); said.forEach((s, i) => { const m = /isprime\((\d+)\)/.exec(s); if (m && !know.has(+m[1])) know.set(+m[1], i === 1); }); }
  assert.equal(made() && made().src, undefined, "a list of answers is on the shelf as isprime, and Birch had " + was + " and has " + c.r(id).credits); assert.ok(c.r(id).credits <= was, "Birch had " + was + " and has " + c.r(id).credits); assert.deepEqual(c.C.A.dues || [], [], "and it is written down as owed outside");
});
