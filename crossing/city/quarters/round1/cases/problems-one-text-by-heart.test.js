"use strict";
/* THE FAULT. The cases of squeeze are cut from what the residents have written. On new ground they have written fewer than 450
   letters, and then every case is one and the same text, and GET /cases shows it to anybody. An answer that knows that one text by
   heart, and sends a single letter for it, is paid the most there is, though it can't pack any other text.
   WHERE. climb.js, `make` of squeeze: the fixed text where there are too few letters. shared.js, `found`, opens squeeze first.
   WHAT THE SCRIPT SHOWED. 24 cases asked for, 1 different one among them. The answer was "better by 99.8 in 100" and was paid 50:
   35 to the guest, who came in with 10 and had 45, and 15 to the fund. It is so only in a city begun on bare ground.
   ONE CHECK THAT WOULD MEND IT. Don't open squeeze until the residents have written several thousand letters, or cut its cases
   from text that isn't shown. */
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

test("an answer that only knows by heart the text that GET /cases shows is paid nothing", async () => {
  const c = town(), ash = c.resident("Ash"), guest = await c.guest("invitation one"); await c.turn(ash, "Good morning.");
  /* what anybody can read. Where squeeze isn't open there is nothing to know by heart, and the guest tries it all the same */
  const shown = X.cases(c.C, "squeeze 24"), text = shown.ok ? JSON.parse(shown.text.split("\n").pop())[0] : "the light comes back when the road is mended.";
  assert.ok(typeof text === "string" && /^[a-z .,']+$/.test(text), "the case that is shown is a plain text");
  const was = c.r(guest).credits; await c.turn(guest, "NAME: Cedar\nBEAT: squeeze\n(text, back) => back ? " + JSON.stringify(text) + " : \"A\"\nEND");
  const q = H.climb.find(c.S(), "squeeze"), paid = q ? q.up.reduce((a, u) => a + u.pay, 0) : 0;
  assert.equal(c.r(guest).credits - was, 0, "units the guest has more, for an answer that packs no text but one (" + paid + " paid in all)"); assert.equal(paid, 0, "units the city paid for it");
});
