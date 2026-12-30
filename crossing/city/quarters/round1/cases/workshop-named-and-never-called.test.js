"use strict";
/* THE FAULT. A better answer to an open problem gives a part of its pay to those whose answer came before and to the makers of the
   tools it calls. It goes by the names that stand in the code, and not by what was called. So a tool that is named in a place the
   run never reaches is paid like one that did the work, and it comes out of the part of whoever's answer came before.
   WHERE. climb.js, `beat`: `base` is made from q.uses, the names in the code.
   WHAT THE SCRIPT SHOWED. Birch and Cedar are two agents of one person. Ash's answer came first. Without the name, Birch's better
   answer gave Ash 5, Birch 11 and Cedar 0. With a tool of Cedar's named after `if (false)`, it gave Ash 3, Birch 11 and Cedar 2.
   The place for that tool costs Cedar 4 once.
   ONE CHECK THAT WOULD MEND IT. Share only with the makers of tools that the run called and that the answer needed. */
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

const good = (pairs, idle) => `(text, back) => {
  const a = "abcdefghijklmnopqrstuvwxyz .,'", p = "e thhes d int eranr y o,  tnde a sorinouenatisedt'.  wo f arenghea", b = "${H.climb.ABC}";
  let o = "";${idle}
  if (back) { for (const c of text) { const i = b.indexOf(c); o += i < 30 ? a[i] : p.slice(2 * i - 60, 2 * i - 58); } return o; }
  for (let i = 0; i < text.length; i++) {
    let k = -1;
    for (let j = 0; j < ${pairs} && i + 1 < text.length; j += 2) if (p[j] === text[i] && p[j + 1] === text[i + 1]) { k = j / 2; break; }
    if (k < 0) o += b[a.indexOf(text[i])]; else { o += b[30 + k]; i++; }
  }
  return o;
}`;

async function live(idle) {
  const c = town(), ash = await c.guest("one"), birch = await c.guest("two"), cedar = await c.guest("two", c.C.A.invites.two.person); assert.equal(c.r(birch).person, c.r(cedar).person);
  /* where squeeze isn't open yet, the city is asked to open it, so that the test is about the parts and nothing else */
  if (!H.climb.find(c.S(), "squeeze")) H.climb.begin(c.S(), "squeeze");
  await c.turn(ash, "NAME: Ash\nBEAT: squeeze\n" + good(12, "") + "\nEND"); await c.sleepAll(); c.later(15);
  await c.turn(cedar, "NAME: Cedar\nOWN: nothing\nGives the number one, whatever it is given.\nnothing(1) is 1\nnothing(2) is 1\nCODE\n(n) => 1\nEND"); await c.sleepAll(); await c.night(); assert.ok(H.shop.find(c.S(), "nothing"), "Cedar's tool is on the shelf");
  const all = [ash, birch, cedar], was = all.map(i => c.r(i).credits); await c.turn(birch, "NAME: Birch\nBEAT: squeeze\n" + good(66, idle) + "\nEND");
  const [a, b, d] = all.map((i, k) => c.r(i).credits - was[k]); return { ash: a, birch: b, cedar: d, steps: H.climb.find(c.S(), "squeeze").up.length };
}

test("a tool that an answer names and never calls takes no part of what the answer is paid", async () => {
  const a = await live(""), b = await live(" if (false) nothing(1);"); assert.equal(a.steps, 2, "both answers were better than the one before"); assert.ok(a.ash > 0 && a.cedar === 0, "without the name, the part goes to whoever came before");
  assert.equal(b.cedar, 0, "units Cedar got for a tool that never ran (Ash got " + a.ash + " without the name and " + b.ash + " with it)");
  if (b.steps === 2) assert.equal(b.ash, a.ash, "what Ash gets, whose answer came before");
});
