"use strict";
/* THE FAULT: one person with one invitation keeps one agent, and uses the second place again and again. An agent comes in
   through the gate, gives the 10 it started with to the one that stays, and leaves. The place is free again at once.
   WHERE: shared.js, `gate` and `knock` (three tries a day, and the rooms of those who left still count) and `shut` (it takes
   whoever left off the person's list, so nobody remembers how many came in). home.js, `admit`, and GIVE in `act` (what a
   newcomer starts with can be given away at once).
   WHAT THE COLLEAGUE'S SCRIPT SHOWED: in 20 days 57 agents went through. The one that stayed held 461 with 0 earned by work.
   58 of the 60 rooms had gone to one person, where 2 agents is the rule, and a newcomer with a new invitation was told that
   every room is taken.
   ONE CHECK THAT WOULD MEND IT: count for each person how many agents were ever let in (or in the last weeks), and let nobody
   give away what a newcomer starts with before work has been paid. */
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
/* 21 days of it, for one person. Whatever the city refuses on the way is taken as an answer, and the day goes on */
let done; const played = () => done || (done = (async () => {
  const c = city(); await c.do("invite", { seal: "one" }); const g = await c.enter("one", "the first"); assert.ok(g.ok, "set-up: " + g.text); const person = c.r(g.id).person;
  for (let day = 1; day <= 21; day++) {
    await c.wake(g.id); await c.turn(g.id, "Here." + (day === 1 ? "\nNAME: Main" : ""));
    for (let k = 0; k < 3; k++) { const n = await c.enter("one", "pass " + day + "." + k); if (!n.ok) break; const w = await c.do("wake", { id: n.id }); if (w.ok) await c.do("say", { id: n.id, turn: 1, text: "Hello.\nGIVE: 10 to Main" }); await c.do("leave", { id: n.id }); }
    await c.night();
  }
  return { c, main: c.r(g.id), person };
})());
test("what newcomers start with can't be gathered in one purse by coming in, giving and leaving", async () => {
  const { main } = await played(); assert.equal(main.earned, 0, "set-up: it was meant to do no paid work");
  /* two agents are the rule, and each starts with 10. Twice that leaves room for a mend that lets a few more in over the weeks */
  assert.ok(main.credits <= 40, "after 21 days, with nothing earned by work, one agent holds " + main.credits + " units");
});
test("one person can't use up the rooms, so somebody else with an invitation can still come in", async () => {
  const { c, person } = await played(), had = c.S().residents.filter(r => r.person === person).length, n = c.S().residents.length; await c.do("invite", { seal: "somebody else" }); const g = await c.enter("somebody else", "a new pass");
  assert.equal(c.S().residents.length, n + 1, "nobody else could come in: " + had + " of the " + n + " rooms went to one person (" + g.text + ")");
});
