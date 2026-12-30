"use strict";
/* WRONG IN THE CITY: Ash's tool finds the false lines, and Birch's tool "check" does nothing but call it, once. Whenever somebody is paid for a job
   done with check, Birch gets a part and Ash gets none, though the city promises a part whenever paid work needs the tool */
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

test("whoever made the tool that does all the work gets a part of the pay for the job", async () => {
  const c = town(), W = H.shop, ash = c.resident("Ash"), birch = c.resident("Birch"), others = [await c.guest("two"), await c.guest("three"), await c.guest("four")];
  const said = await c.turn(ash, "MAKE: calc\n" + CALC + "\nEND\nOWN: lookover\nFinds the false lines among sums like these.\n" + [3, 5].map(q => "lookover([" + [1, 2, 3, 4, 5, 6, 7, 8].map(i => '"' + i + ") " + (100 + i) + " x " + q + " + 200 = " + ((100 + i) * q + 200 + (i === q ? 1 : 0)) + '"').join(", ") + "]) is [" + q + "]").join("\n") + "\nCODE\n" + CHECK + "\nEND");
  assert.ok(said.some(x => /Whenever paid work by somebody else needs it, you get a part/.test(x)), said.join(" | ")); await c.turn(birch, "MAKE: check\n(l) => lookover(l)\nEND"); await c.sleepAll(); await c.night(); assert.ok(W.find(c.S(), "check"), "check is on the shelf");
  const got = id => c.r(id).royal || 0, was = [got(ash), got(birch)]; let jobs = 0;
  for (let day = 0; day < 60 && jobs < 12; day++) {
    for (const [i, id] of others.entries()) { c.later(15); if (!c.r(id).named) await c.turn(id, "NAME: " + ["Cedar", "Dill", "Elm"][i]); else await c.turn(id, "Good morning.");
      while (c.C.up[id]) { const S = c.S(), l = S.board.filter(j => j.kind === "audit" && (S.held[j.id] === undefined || S.held[j.id] === id)); jobs += (await c.turn(id, l.map(j => "ANSWER: " + j.id + ", sure WITH check").join("\n") || "Nothing to check.")).filter(x => /It pays \d/.test(x)).length; } }
    await c.night();
  }
  const a = got(ash) - was[0], b = got(birch) - was[1]; assert.ok(jobs >= 12 && b > 0, "jobs were paid, and Birch got parts: " + jobs + ", " + b);
  assert.ok(a > 0, "over " + jobs + " paid jobs Birch got " + b + " in parts for one line that calls Ash's tool, and Ash got " + a);
});
