"use strict";
/* The fault: what comes in from outside doesn't match what the people who are said to have put it in gave up. The 20 that a guest
   brings are taken from nobody's line, and the 100 for orders that an invitation writes on a person's line are in no account until
   they are spent.
   Where: home.js, admit and sponsor. shared.js, invite, card and purse. money.js, promised and sound (a person's credits for orders
   aren't in the count, and outside is one number that nothing is compared with).
   What the colleague's script showed: two guests and two orders bring 240 in, and people's lines fall by 200. So 40 came from nobody,
   and the 200 were entered nowhere before.
   A mend: take a person's credits for orders and a guest's 20 from outside at the moment they are written, hold them under that
   person, and count them each night.
   This is a remark on the books. The city doesn't say that its units are matched by anything outside, so the keeper may decide that
   nothing here needs mending. It matters if the units are ever to be a fixed supply that also exists somewhere else. */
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

test("whatever comes in from outside comes off somebody's line, and whatever is on a line came from outside", async () => {
  const c = town(), lines = () => c.C.A.people.reduce((a, p) => a + (p.purse || 0), 0); let nobody = 0, unbacked = 0, came = 0, gave = 0;
  /* one step, and what it did to outside and to people's lines */
  const step = async f => { const o = M.outside(c.S()), l = lines(), r = await f(); assert.ok(r.ok, r.text); const out = o - M.outside(c.S()), off = l - lines(); return { out, off }; };
  for (const s of ["Ada", "Bix"]) { const w = await step(() => c.invite(s)); unbacked += Math.max(0, -w.off - w.out); const g = await step(() => c.enter(s)); nobody += Math.max(0, g.out - Math.max(0, g.off)); came += g.out; gave += g.off; }
  for (const s of ["Ada", "Bix"]) { const o = await step(() => c.order(s, "NAME: same" + s[0].toLowerCase() + "\nDOES: gives back what it is given\nPAYS: 100\nEXAMPLES:\n1 is 1\n2 is 2\n3 is 3\n4 is 4")); nobody += Math.max(0, o.out - Math.max(0, o.off)); came += o.out; gave += o.off; }
  assert.equal(nobody, 0, came + " came in from outside with two guests and two orders, and people's lines fell by " + gave + ", so " + nobody + " came in off nobody's line. " + unbacked + " had been written on lines without leaving outside");
  assert.equal(unbacked, 0, unbacked + " were written on people's lines and entered in no account");
});
