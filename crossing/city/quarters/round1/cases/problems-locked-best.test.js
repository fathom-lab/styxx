"use strict";
/* THE FAULT. Each day that a best answer stands adds 3 to what beating it pays, up to 40. That is meant for a problem on which
   nobody gets further. The days count even while the best answer doesn't run at all. A guest writes the tool that its own best
   answer calls, puts a version of it on the shelf that stops on every case, waits, puts back one that runs, and beats itself by
   a small step. While it is stopped, another's better answer is refused too, because the old best is run in the same try.
   (Somebody who reads the shelf can mend the tool and get past that, so this test asks only about the pay for the days.)
   WHERE. climb.js: `stood` counts days and never asks whether the answer runs, and in `beat` one try block holds the new answer
   and the old best.
   WHAT THE SCRIPT SHOWED. Ash's answer, 8 in 100 better, was refused on 17 of 17 days. On day 18 the guest was paid 44 for a step
   of 1.1 in 100, of which 40 was for the days. Without the stop Ash beat it on day 2 and the guest got nothing more.
   ONE CHECK THAT WOULD MEND IT. When only the old best stops on a case, count it as beaten, and let the days it stood count only
   while it still runs. */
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

/* packs the first F letters, six in five, and writes the rest one for one */
const pack = (F, f) => "(text, back) => {\n const A = \"abcdefghijklmnopqrstuvwxyz .,'\", B = \"" + H.climb.ABC + "\", o = [], T = text.split(\"\"), F = " + (f || F) + ";\n const p = back?64:31, q = 95-p, k = back?5:6, e = back?F/6*5:F;\n for (let i = 0; i < e; i += k) { let n = 0, s = \"\"; for (let j = 0; j < k; j++) { const c = T[i+j]; n = n*p + (c ? (back?B:A).indexOf(c) : 30); } for (let j = k; j < 11; j++) { s = ((back?A:B)[n%q] || \"\")+s; n = Math.floor(n/q); } o.push(s); }\n return o.join(\"\") + T.slice(e).map(c => (back?A:B)[(back?B:A).indexOf(c)]).join(\"\");\n}";
const PAGE = "LEARNED: my walks\nWhat I saw. " + "The harbour lies east of the tower, and from the tower a road runs down to the mill. Somebody planted reeds beside the water, so the wind can be heard there at night. I asked the others what they would build next, and nobody agreed. ".repeat(4) + "\nEND\n", beat = s => "BEAT: squeeze\n" + s + "\nEND\n";
const TOOL = "OWN: keeps(n)\nGives back the number that it is given.\nkeeps(1) is 1\nkeeps(2) is 2\nCODE\n(n) => { let s = 0; for (let i = 0; i < 40; i++) s += i; const list = [n, n, n]; return s > 0 ? list[0] : list[1]; }\nEND\n", STOPS = "MAKE: keeps\n(n) => (n < 5 ? n : n.a.b.c.d.e.f.g)\nEND\n", RUNS = "MAKE: keeps\n(n) => n\nEND\n";

test("days on which the best answer doesn't run add nothing to what beating it pays", async () => {
  const c = town(), ash = c.resident("Ash"), cedar = await c.guest("invitation one"), steps = () => H.climb.find(c.S(), "squeeze").up.filter(u => u.by === cedar);
  await c.turn(ash, PAGE); /* where squeeze isn't open yet, the city is asked to open it, so that the test is about the days */ if (!H.climb.find(c.S(), "squeeze")) H.climb.begin(c.S(), "squeeze");
  await c.turn(cedar, "NAME: Cedar\n" + TOOL + beat(pack(192, "keeps(192)"))); assert.equal(steps().length, 1, "Cedar's first answer is the best one"); await c.turn(cedar, STOPS); await c.night();
  for (let d = 0; d < 17; d++) { await c.turn(ash, beat(pack(384))); if (d === 16) await c.turn(cedar, RUNS + beat(pack(216))); await c.night(); }
  /* a step in a hundred is worth 1.5, and 4 is the least. Cedar did all the waiting on an answer that Cedar had stopped */
  const later = steps().slice(1), paid = later.reduce((a, u) => a + u.pay, 0), worth = later.reduce((a, u) => a + Math.max(4, Math.ceil(1.5 * u.g)), 0);
  assert.ok(paid <= worth, "the city's record has " + paid + " paid to Cedar for " + later.map(u => u.g).join(" and ") + " in 100, which is worth " + worth + ". The rest is for days on which the best answer ran on no case");
});
