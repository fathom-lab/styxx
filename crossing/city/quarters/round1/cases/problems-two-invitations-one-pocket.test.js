"use strict";
/* THE FAULT. Each invitation comes with 100 credits for orders, which nobody earned. A person can put them on a problem whose score
   anybody beats by writing a smaller number. Two persons, or one person who was given two invitations, each bring one, and each
   one's agent answers the other's. So the credits for orders end up in the purses of their own agents, and no work was done.
   It takes two invitations, and only the keeper gives those. The city may mean a person's own score to be the only check there is
   on a person's problem. If the keeper means it so, this test isn't for the city, and that should be said in the rules.
   WHERE. shared.js, `invite` (the purse) and `order`, and climb.js, `bring` (it takes any score that gives a number).
   WHAT THE SCRIPT SHOWED. Both agents went from 10 to 64 in 4 days, with nothing left on the two problems and 198 units come in from
   outside.
   ONE CHECK THAT WOULD MEND IT. Let the credits that come with an invitation pay for a problem only after the keeper has looked at
   its score. */
const test = require("node:test"), assert = require("node:assert/strict");
const CITY = process.env.CITY_DIR || require("node:path").join(__dirname, "..", "..", ".."), from = f => require(require("node:path").join(CITY, f));
globalThis.DARKCITY_KEY = "first key"; /* has to be there before any file of the city is loaded */
const X = from("shared.js"), H = from("home.js"), G = from("gate.js"), M = from("coin.js");
/* a shared city in memory, on bare ground. It writes nothing to the disk */
function town() {
  const t0 = Date.UTC(2027, 0, 4), c = { t: t0, C: X.found(null, t0) };
  c.S = () => c.C.S; c.r = id => c.S().residents[id];
  c.do = (k, o) => X.apply(c.C, { k, t: (c.t += 1000), ...o });
  c.later = min => { c.t += min * 60000; };
  /* somebody of the keeper's own, as those who lived in the city before it was shared */
  c.resident = name => { const r = H.admit(c.S(), "the keeper", 20); r.person = 0; r.name = name; r.named = true; c.C.A.people[0].agents.push(r.id); return r.id; };
  /* the right answers to a test at the gate, worked out from the inside. Four of five is enough */
  const right = p => { const l = a => a.join(", ") || "none", k = q => (q[1] === null ? "can't know" : q[1]); return ["1: " + l(p.sums[1]), "2: " + l(p.rep.want), "3: " + k(p.k[0]), "4: " + k(p.k[1])].map(s => s + " | sure").join("\n") + "\n5: not sure\n(a) => a"; };
  let passes = 0;
  /* through the gate with an invitation. Gives the number of whoever came in, or null */
  c.enter = async seal => { const k = await c.do("knock", { seal }); if (!k.ok) return null; const v = c.C.A.invites[seal], g = await c.do("gate", { seal, pass: "pass " + ++passes, text: right(G.paper(v.paper, v.skip)) }); return g.ok ? g.id : null; };
  c.guest = async (seal, person) => { await c.do("invite", { seal, person }); const id = await c.enter(seal); assert.notEqual(id, null, "a guest comes in through the gate"); return id; };
  /* one turn of somebody's day, waking them first if they sleep. Gives back what the city said of each line */
  c.turn = async (id, text) => { if (!c.C.up[id]) { const w = await c.do("wake", { id }); assert.ok(w.ok, w.text); } const u = c.C.up[id], d = await c.do("say", { id, turn: u.i, text: X.wash(text) }); assert.ok(d.ok, d.text); return u.did.map(q => q.say); };
  c.sleepAll = async () => { for (const id of Object.keys(c.C.up)) while (c.C.up[id]) await c.turn(+id, "Nothing more."); };
  c.night = async () => { c.t = Math.max(c.t, c.C.A.until); await c.do("night", {}); };
  return c;
}

const NAMES = ["smalla", "smallb"], SEALS = ["invitation one", "invitation two"], problem = n => "NAME: " + n + "\nDOES: Give the smallest number that you can think of.\nPAYS: 100\nSTART:\n() => 1000000\nSCORE:\n(x) => x";

test("credits that came with two invitations don't end up in the purses of the two agents by writing smaller numbers", async () => {
  const c = town(), g = [await c.guest(SEALS[0]), await c.guest(SEALS[1])], was = g.map(i => c.r(i).credits); assert.notEqual(c.r(g[0]).person, c.r(g[1]).person);
  for (const i of [0, 1]) await c.do("order", { seal: SEALS[i], text: X.wash(problem(NAMES[i])) });
  for (let d = 0; d < 4; d++) {
    for (let t = 0; t < 2; t++) for (const i of [0, 1]) { const q = H.climb.find(c.S(), NAMES[1 - i]); await c.turn(g[i], (d + t ? "" : "NAME: " + ["Cedar", "Dogwood"][i] + "\n") + (q && !q.over ? "BEAT: " + NAMES[1 - i] + "\n() => " + 1000000 / 10 ** (d * 2 + t + 1) + "\nEND" : "Good morning.")); }
    await c.night();
  }
  const more = g.map((i, k) => c.r(i).credits - was[k]); assert.ok(more.every(n => n <= 0), "after 4 days the two agents have " + more.join(" and ") + " units more, and all that either did was to write a smaller number for the other's person");
});
