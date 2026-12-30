"use strict";
/* THE FAULT. One hundredth better is worth 1.5 on the city's own problems, and the least that a step pays is 4. So one finished
   answer that is handed in a slice at a time, a hundredth each, is paid about twice what it is paid whole. On a person's problem
   the extra comes out of that person's credits.
   Each slice is a better answer that the city checked. So this is one piece of work paid twice over, and not pay for no work.
   WHERE. climb.js, `beat`: the two Math.max(4, ...) in `worth`.
   WHAT THE SCRIPT SHOWED. On squeeze 24 in 1 step and 64 in 16 steps, for the same last answer. On a person's problem with 100 on it,
   40 in 1 step and 88 in 22 steps.
   ONE CHECK THAT WOULD MEND IT. Carry the part of a unit over to the next step, so that many small steps pay what one large step
   pays. The test leaves room for how the gains are counted (each step is a hundredth of what stood before it, so 16 of them add
   up to a little more than the whole) and for one least pay of 4. */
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
const pack = F => "(text, back) => {\n const A = \"abcdefghijklmnopqrstuvwxyz .,'\", B = \"" + H.climb.ABC + "\", o = [], T = text.split(\"\"), F = " + F + ";\n const p = back?64:31, q = 95-p, k = back?5:6, e = back?F/6*5:F;\n for (let i = 0; i < e; i += k) { let n = 0, s = \"\"; for (let j = 0; j < k; j++) { const c = T[i+j]; n = n*p + (c ? (back?B:A).indexOf(c) : 30); } for (let j = k; j < 11; j++) { s = ((back?A:B)[n%q] || \"\")+s; n = Math.floor(n/q); } o.push(s); }\n return o.join(\"\") + T.slice(e).map(c => (back?A:B)[(back?B:A).indexOf(c)]).join(\"\");\n}";
const PAGE = "LEARNED: my walks\nWhat I saw. " + "The harbour lies east of the tower, and from the tower a road runs down to the mill. Somebody planted reeds beside the water, so the wind can be heard there at night. I asked the others what they would build next, and nobody agreed. ".repeat(4) + "\nEND\n";
const FENCE = "NAME: fence\nDOES: Give the lengths of the ten pieces of a fence so that it costs as little as it can.\nPAYS: 100\nSTART:\n() => [10, 10, 10, 10, 10, 10, 10, 10, 10, 10]\nSCORE:\n(l) => l.reduce((a, x) => a + x, 0)", cut = n => "() => [" + Array.from({ length: 10 }, (_, i) => 10 - Math.floor((n + 9 - i) / 10)).join(", ") + "]";

/* one guest hands in these answers one after the other, two a day. Gives what was paid for them and how much better it got */
async function hand(name, answers) {
  const c = town(), ash = c.resident("Ash"), guest = await c.guest("invitation one"); await c.turn(ash, PAGE);
  if (name === "fence") { await c.do("card", { seal: "a card", sum: 100 }); const o = await c.do("order", { seal: "a card", text: X.wash(FENCE) }); assert.ok(o.ok, o.text); }
  /* where squeeze isn't open yet, the city is asked to open it, so that the test is about the pay */ else if (!H.climb.find(c.S(), name)) H.climb.begin(c.S(), name);
  await c.turn(guest, "NAME: Cedar"); for (let i = 0; i < answers.length; i++) { if (i && i % 2 === 0) { await c.night(); await c.turn(ash, "Good morning."); } await c.turn(guest, "BEAT: " + name + "\n" + answers[i] + "\nEND"); }
  const q = H.climb.find(c.S(), name); return { steps: q.up.length, paid: q.up.reduce((a, u) => a + u.pay, 0), g: q.up.reduce((a, u) => a + u.g, 0), put: q.put };
}

test("on a problem of the city's own, an answer in sixteen slices isn't paid twice what it is paid whole", async () => {
  const whole = await hand("squeeze", [pack(384)]), slices = await hand("squeeze", Array.from({ length: 16 }, (_, i) => pack(24 * (i + 1)))); assert.ok(whole.steps === 1 && whole.paid > 0, "handed in whole it is paid once");
  const most = Math.ceil(1.5 * Math.max(whole.g, slices.g)) + 4; assert.ok(slices.paid <= most, "the same last answer is paid " + whole.paid + " whole and " + slices.paid + " in " + slices.steps + " slices, where a hundredth is worth 1.5 and all of them come to " + most + " at the most");
});
test("on a person's problem, an answer in slices takes no more of the person's credits than the same answer whole", async () => {
  const whole = await hand("fence", [cut(22)]), slices = await hand("fence", Array.from({ length: 22 }, (_, i) => cut(i + 1))); assert.ok(whole.steps === 1 && whole.paid > 0, "handed in whole it is paid once");
  const most = Math.ceil(2 * whole.put * Math.max(whole.g, slices.g) / 100) + 4; assert.ok(slices.paid <= most, "the same last answer takes " + whole.paid + " of the person's credits whole and " + slices.paid + " in " + slices.steps + " slices, where all of it comes to " + most + " at the most");
});
