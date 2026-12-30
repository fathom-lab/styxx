"use strict";
/* THE FAULT. After 40 payments a tool belongs to everyone, and whoever made it earns no more from it. That count belongs to a
   name on the shelf. So its maker puts the very same code on the shelf again under a new name, for 4 units, and hands in the old
   tool as one line that calls the new one. The city takes that as better, because it is shorter. The new name begins again at
   nothing, and the same code earns for 40 payments more, and then again.
   WHERE. shop.js: `free` and `parts` go by the count on one name, and `make` lets the inside of a tool move to another name.
   WHAT THE SCRIPT SHOWED, over 420 days: 79 units in parts while the tool was its maker's. After it was everyone's 0 without
   this, and 146 with it, for 8 spent on two places on the shelf.
   ONE CHECK THAT WOULD MEND IT. When a tool is handed in again and its inside is now another tool on the shelf, that other tool
   takes over the count of payments. */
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

const CALC = '(t) => {\n  const s = t.split(" ");\n  const v = s[1] === "x" ? Number(s[0]) * Number(s[2]) : Number(s[0]) / Number(s[2]);\n  return s.length > 4 ? v + Number(s[4]) : v;\n}';
const CHECK = '(lines) => {\n  const out = [];\n  for (const l of lines) {\n    const p = l.split(") "), q = p[1].split(" = "), s = q[0].split(" ");\n    let v = s[1] === "x" ? Number(s[0]) * Number(s[2]) : Number(s[0]) / Number(s[2]);\n    if (s.length > 4) v += Number(s[4]);\n    if (v !== Number(q[1])) out.push(Number(p[0]));\n  }\n  return out;\n}';

test("a tool that is everyone's earns its maker nothing more, under whatever name its code stands", async () => {
  const c = town(), W = H.shop, ash = c.resident("Ash"), others = [await c.guest("two"), await c.guest("three"), await c.guest("four")];
  await c.turn(ash, "MAKE: calc\n" + CALC + "\nEND"); await c.turn(ash, "MAKE: check\n" + CHECK + "\nEND"); await c.sleepAll(); await c.night();
  const parts = () => c.r(ash).royal || 0; let end = null, jobs = 0;
  for (let day = 0; day < 420 && jobs < 12; day++) {
    c.later(1); const t = W.find(c.S(), "check"); assert.ok(t, "check is on the shelf");
    if (end === null && W.free(t)) {
      end = parts(); assert.ok(end > 0, "it earned its maker something until then");
      const eg = [3, 5].map(q => "lookover([" + [1, 2, 3, 4, 5, 6, 7, 8].map(i => '"' + i + ") " + (100 + i) + " x " + q + " + 200 = " + ((100 + i) * q + 200 + (i === q ? 1 : 0)) + '"').join(", ") + "]) is [" + q + "]");
      await c.turn(ash, "OWN: lookover\nFinds the false lines among sums like these.\n" + eg.join("\n") + "\nCODE\n" + t.src + "\nEND\nMAKE: check\n(l) => lookover(l)\nEND"); await c.sleepAll();
    }
    for (const [i, id] of others.entries()) {
      c.later(15); if (!c.r(id).named) await c.turn(id, "NAME: " + ["Cedar", "Dill", "Elm"][i]); else await c.turn(id, "Good morning.");
      while (c.C.up[id]) { const S = c.S(), l = S.board.filter(j => j.kind === "audit" && (S.held[j.id] === undefined || S.held[j.id] === id)), said = await c.turn(id, l.map(j => "ANSWER: " + j.id + ", sure WITH check").join("\n") || "Nothing to check."); if (end !== null) jobs += said.filter(x => /It pays \d/.test(x)).length; }
    }
    await c.night();
  }
  assert.notEqual(end, null, "check was paid for often enough to be everyone's"); assert.ok(jobs >= 12, "others went on being paid for work done with check");
  assert.equal(parts() - end, 0, "units its maker got in parts after the tool was everyone's, over " + jobs + " more jobs of others");
});
