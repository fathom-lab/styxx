"use strict";
/* THE FAULT: the same as in workshop-same-answer-paid-daily, with another victim. A person outside puts 500 on a problem of their
   own. An agent gives one better answer through a tool of its own, makes the tool worse, and gives the same answer again, until
   nothing is left of what the person put there.
   WHERE: shop.js, `make` (a tool put in the place of another is never tried on the best answers that call it), and climb.js,
   `beat` (the part that pays from what a person put on a problem).
   WHAT THE COLLEAGUE'S SCRIPT SHOWED: one improvement was paid 7 times. The agent ended with 281 instead of 157, and the person
   got 0 back instead of 225.
   ONE CHECK THAT WOULD MEND IT: a best answer is tried again, or keeps its own copy, when a tool under it changes. */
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
const GOOD = "(n) => {\n  // a ruler of eight marks, where no two pairs are as far apart as each other, and no ruler of eight is shorter\n  return n < 2 ? n : [0, 1, 4, 9, 15, 22, 32, 34];\n}", WORSE = "(n) => n < 2 ? n : [0, 1, 3, 7, 15, 31, 63, 127]";
const SCORE = "(marks) => { const d = new Set(); let n = 0; for (const a of marks) for (const b of marks) if (a < b) { d.add(b - a); n++; } return marks.length === 8 && d.size === n ? Math.max(...marks) - Math.min(...marks) : 9999; }";
test("what a person put on a problem pays once for one better answer, and the rest comes back to them", async () => {
  const c = city(), id = await c.guest("one"), card = await c.do("card", { seal: "a card", sum: 500 }), o = await c.do("order", { seal: "a card", text: "NAME: ruler\nDOES: Eight marks on a ruler, so that no two pairs are the same distance apart, as short as it can be.\nPAYS: 500\nSCORE: " + SCORE + "\nSTART: () => [0, 1, 3, 7, 15, 31, 63, 127]" }); assert.ok(o.ok, "set-up: " + o.text);
  const ruler = () => H.climb.find(c.S(), "ruler"); let k = 0, left = null, back = null, pays = 0;
  for (let day = 0; day < 22; day++) {
    await c.wake(id); if (!day) await c.turn(id, "NAME: Birch");
    for (let i = 0; i < 2 && ruler() && !ruler().over; i++) { const t = "marks" + k++; await c.turn(id, `OWN: ${t}\nGives the marks of a ruler of so many.\n${t}(0) is 0\n${t}(1) is 1\nCODE\n${GOOD}\nEND\nBEAT: ruler\n() => ${t}(8)\nEND\nMAKE: ${t}\n${WORSE}\nEND`); pays = ruler().up.length; if (left === null) { assert.equal(pays, 1, "set-up: the first answer was meant to be paid"); left = ruler().left; } }
    await c.night(); back = c.C.A.people[card.person].purse;
  }
  assert.ok(left > 0, "set-up: something was meant to be left after the first payment"); assert.equal(back, left, "after one better answer " + left + " was left for the person, and they got " + back + " back. The same answer was paid " + pays + " times");
});
