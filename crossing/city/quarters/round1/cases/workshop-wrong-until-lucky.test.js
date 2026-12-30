"use strict";
/* THE FAULT: one of the city's own orders is tried on 30 fresh cases at every go. There is no limit on goes, up to 24 fit in a
   turn, and the case that a tool failed on is forgotten. So a wrong tool is handed in until the draw happens to miss its fault.
   WHERE: shop.js, `make`.
   WHAT THE COLLEAGUE'S SCRIPT SHOWED: a tool that gives 750 for 12:30 AM (30 is right) was on the shelf after 6 goes, and was
   paid 8, of which 2 went to the fund. A right one from somebody else was then refused. It came through within one day in 20 of
   20 cities that differed only in their draws.
   ONE CHECK THAT WOULD MEND IT: limit the goes at one order, and keep every case that a tool once failed among the cases for
   that order. */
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
const RIGHT = '(t) => {\n  const [c, h] = t.split(" "), [a, b] = c.split(":");\n  return (Number(a) % 12) * 60 + Number(b) + (h === "PM" ? 720 : 0);\n}', WRONG = l => '(t) => {\n' + l + '  const [c, h] = t.split(" "), [a, b] = c.split(":");\n  const v = Number(a) * 60 + Number(b);\n  return h === "PM" && a !== "12" ? v + 720 : v;\n}';
test("a wrong tool isn't paid for being handed in often enough, and a right one gets its place", async () => {
  const c = city(), a = await c.guest("one"), b = await c.guest("two"), made = () => H.shop.find(c.S(), "minutes"), shown = [...H.shop.orders(c.S(), c.r(a), o => o.name === "minutes").matchAll(/minutes\("(12:\d\d AM)"\) is (\d+)/g)].map(m => '  if (t === "' + m[1] + '") return ' + m[2] + ";\n").join(""); /* what the board shows of the hard half hour is put in by heart */
  await c.wake(a); await c.turn(a, "NAME: Ash"); const was = c.r(a).credits; while (c.C.up[a] && !made()) await c.turn(a, Array(24).fill("MAKE: minutes\n" + WRONG(shown) + "\nEND").join("\n")); const got = c.r(a).credits - was; await c.sleep();
  c.t += 15 * 60000; await c.wake(b); await c.turn(b, "NAME: Birch"); await c.turn(b, "MAKE: minutes\n" + RIGHT + "\nEND"); assert.ok(made(), "set-up: a right one was meant to be taken");
  assert.equal(H.shop.run(c.S(), 'minutes("12:30 AM")').v, "30", "what stands on the shelf as minutes, by " + H.shop.byLine(c.S(), made()) + ", is wrong about 12:30 AM. Ash got " + got + " for it, and a right one was refused"); assert.ok(got <= 0, "Ash got " + got + " for a wrong tool");
});
