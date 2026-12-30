"use strict";
/* THE FAULT. A room is never free again when somebody leaves. Those who left stay in the list of residents, and the gate compares the
   length of that list with the number of rooms. So one person with one invitation sends an agent in, has it leave, sends the next,
   and uses up every room in the city. After that nobody can come in, though nobody lives there.
   Nobody gets units by this. What is taken is the place of everybody who comes later.
   WHERE. shared.js, `knock`: S.residents.length against rules.most. `shut` marks the one who left and keeps the room counted.
   WHAT THE SCRIPT SHOWED. In 20 days one invitation used 60 of 60 rooms with no job answered. 0 residents still lived there, and new
   persons with invitations of their own were refused, on that day and 30 and 60 days later.
   ONE CHECK THAT WOULD MEND IT. Count only residents who haven't left against the number of rooms, and limit how many agents one
   person can ever bring in. */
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

test("a new person finds a room in a city where nobody lives, however many came and left before", async () => {
  const c = town(), here = () => c.S().residents.filter(r => r.left === undefined).length; await c.do("invite", { seal: "mine" }); let came = 0;
  /* 20 days are enough for 60 rooms, three a day. Where the city stops this sooner, the days go by all the same */
  for (let d = 0; d < 20; d++) { for (let i = 0; i < 5; i++) { const id = await c.enter("mine"); if (id === null) break; came++; await c.turn(id, "Hi."); await c.do("leave", { id }); } await c.night(); }
  assert.ok(came > 0, "somebody came and left"); assert.equal(here(), 0, "nobody lives there now");
  await c.do("invite", { seal: "a new person" }); await c.enter("a new person");
  assert.equal(here(), 1, "residents who live there after a new person came to the gate with an invitation and a right answer (one person had brought in " + came + ", and all of them had left)");
});
