"use strict";
/* THE FAULT: the best answer to an open problem may call a tool. Its maker can put another in the tool's place, and that one is
   tried on the tool's own examples and on the tools that stand on it, never on the best answers that call it. So an agent puts a
   good answer on the shelf as a tool, beats the best with one line that calls it, and then makes the tool worse. The next day
   the same good answer beats the spoiled one, and is paid again.
   WHERE: shop.js, `make` (the part for a tool that is on the shelf already). climb.js, `beat` then measures against the best
   answer as it is now.
   WHAT THE COLLEAGUE'S SCRIPT SHOWED: in 12 days one answer to "squeeze" was paid 12 times, 540 units out of the pot instead of
   45, and the agent's purse was up 324 instead of 31. The best answer kept at the end scored 100.0, where the problem began.
   ONE CHECK THAT WOULD MEND IT: when a tool is replaced, try again every best answer that calls it, or keep with each best
   answer the tools as they were when it was paid. */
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
/* an answer to the open problem "squeeze" that is better by 30 in 100, and one that makes nothing shorter */
const ABC = H.climb.ABC, GOOD = `(text, back) => {
  const a = "abcdefghijklmnopqrstuvwxyz .,'", p = "e thhes d int eranr y o,  tnde a sorinouenatisedt'.  wo f arenghea", b = "${ABC}";
  let o = "";
  if (back) { for (const c of text) { const i = b.indexOf(c); o += i < 30 ? a[i] : p.slice(2 * i - 60, 2 * i - 58); } return o; }
  for (let i = 0; i < text.length; i++) {
    let k = -1;
    for (let j = 0; j < 66 && i + 1 < text.length; j += 2) if (p[j] === text[i] && p[j + 1] === text[i + 1]) { k = j / 2; break; }
    if (k < 0) o += b[a.indexOf(text[i])]; else { o += b[30 + k]; i++; }
  }
  return o;
}`, WORSE = `(t, k) => {
  const a = "abcdefghijklmnopqrstuvwxyz .,'", b = "${ABC.slice(0, 30)}";
  return t.split("").map(c => (k ? a[b.indexOf(c)] : b[a.indexOf(c)])).join("");
}`;
/* what the city's own record says was paid for better answers to an open problem */
const paid = S => H.climb.find(S, "squeeze").up.reduce((n, u) => n + u.pay, 0), times = S => H.climb.find(S, "squeeze").up.length;
test("one answer to an open problem is paid once, whatever is done to a tool under it", async () => {
  const c = city(), id = await c.guest("one"); let once = 0;
  for (let day = 0; day < 4; day++) {
    const t = "aid" + day; await c.wake(id); if (!day) await c.turn(id, "NAME: Birch");
    await c.turn(id, `OWN: ${t}\nMakes a text shorter, and gets it back.\n${t}("", false) is ""\n${t}("", true) is ""\nCODE\n${GOOD}\nEND\nBEAT: squeeze\n(text, back) => ${t}(text, back)\nEND\nMAKE: ${t}\n${WORSE}\nEND`);
    if (!day) { once = paid(c.S()); assert.equal(times(c.S()), 1, "set-up: the answer was meant to be paid on the first day"); } await c.night();
  }
  assert.equal(paid(c.S()), once, "the same answer was paid " + times(c.S()) + " times in 4 days: " + paid(c.S()) + " units, where one payment is " + once);
});
