"use strict";
/* THE FAULT. The cases of squeeze are cut from what stands in the city at that moment. On new ground one page is enough to change
   all of them, and a guest can put its own page in the library and take it out again. So two answers, each good on one of the two
   texts and bad on the other, beat each other for ever. Each time is paid as a new step, and nothing gets better.
   WHERE. climb.js, `words` (the text is read anew for each try) and `beat` (it pays for being better than the last one, on today's
   text, and not than the best score that was already paid for).
   WHAT THE SCRIPT SHOWED. In 6 days 12 steps were paid, 600 in all, and the guest, who came in with 10, had 398. What stood at the
   end gave 100 letters for every 100, as the start did. It works only while places and library together hold fewer than about 450
   letters without that page.
   ONE CHECK THAT WOULD MEND IT. Fix the text that squeeze is tried on when it opens, and pay only for what is better than the best
   score already paid for on that text. */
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

const PAGE = "LEARNED: my walks\nWhat I saw on my walks. " + "The harbour lies east of the tower, and from the tower a road runs down to the mill. Somebody planted reeds beside the water, so the wind can be heard there at night. I asked the others what they would build next, and nobody agreed. ".repeat(4) + "\nEND\n", DOWN = "LEARNED: my walks\nEND\n", beat = s => "BEAT: squeeze\n" + s + "\nEND\n";
/* a tool holds 700 letters, so these are written short. m turns letters into others one for one, and twice the same is two for one */
const HEAD = "(t, b) => {\n const A = \"abcdefghijklmnopqrstuvwxyz .,'\", B = \"" + H.climb.ABC.slice(0, 30) + "\", m = (s, x, y) => s.split(\"\").map(c => y[x.indexOf(c)]).join(\"\"), h = t.length / 2;\n";
/* one letter for the text that is shown, and two for one on any other */
const heart = k => HEAD + " const k = " + JSON.stringify(k) + ";\n if (b ? t === \"A\" : t === k) return b ? k : \"A\";\n return b ? m(t.slice(0, h), B, A) : m(t, A, B).repeat(2);\n}";
/* two for one on the text that is shown, and one for one on any other, as the start does */
const plain = k => HEAD + " if (b) return m(t.slice(0, h) === t.slice(h) ? t.slice(0, h) : t, B, A);\n return m(t, A, B).repeat(t.slice(0, 40) === " + JSON.stringify(k.slice(0, 40)) + " ? 2 : 1);\n}";

test("two answers that take turns while a page goes up and down aren't paid again and again", async () => {
  const c = town(), ash = c.resident("Ash"), guest = await c.guest("invitation one"), was = c.r(guest).credits; await c.turn(ash, "Good morning.");
  const shown = X.cases(c.C, "squeeze 1"), k = shown.ok ? JSON.parse(shown.text.split("\n").pop())[0] : "the light comes back when the road is mended.";
  for (let d = 0; d < 4; d++) { if (d) await c.turn(ash, "Good morning."); await c.turn(guest, (d ? DOWN : "NAME: Cedar\n") + beat(heart(k))); await c.turn(guest, PAGE + beat(plain(k))); await c.night(); }
  const q = H.climb.find(c.S(), "squeeze"), up = q ? q.up : [], paid = up.reduce((a, u) => a + u.pay, 0);
  /* 50 is the most that one step on a problem of the city's own is worth. Whatever the first one was, no later one got further */
  assert.ok(paid <= 50, "the city paid " + paid + " in " + up.length + " steps (" + up.map(u => u.pay + " for " + u.g).join(", ") + "), and the guest has " + (c.r(guest).credits - was) + " more, for two answers that only took turns");
});
