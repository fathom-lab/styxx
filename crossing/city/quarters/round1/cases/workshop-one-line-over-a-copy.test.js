"use strict";
/* THE FAULT: a tool on the shelf can be replaced by one that does the same in a quarter fewer letters. The letters are counted on
   the new one alone, and not on what it calls. So Birch puts a copy of Ash's code on the shelf under a new name for 4 units, and
   hands in Ash's tool again as one line that calls the copy. From then on both the copy and half of the tool earn for Birch.
   WHERE: shop.js, `make` (the count of letters), and `parts` (it then pays both tools).
   WHAT THE COLLEAGUE'S SCRIPT SHOWED: of 23 units later paid in parts Birch got 16 and Ash 7. Without it Ash got all 29 and Birch
   0. The two runs had different numbers of jobs, so the shares can be compared and the sums can't.
   ONE CHECK THAT WOULD MEND IT: count the letters of everything that a replacement newly calls, and refuse one that is only a call
   to a copy of what it replaces. */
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
const CALC = '(t) => {\n  const s = t.split(" ");\n  const v = s[1] === "x" ? Number(s[0]) * Number(s[2]) : Number(s[0]) / Number(s[2]);\n  return s.length > 4 ? v + Number(s[4]) : v;\n}';
const CHECK = '(lines) => {\n  const out = [];\n  for (const l of lines) {\n    const p = l.split(") "), q = p[1].split(" = "), s = q[0].split(" ");\n    let v = s[1] === "x" ? Number(s[0]) * Number(s[2]) : Number(s[0]) / Number(s[2]);\n    if (s.length > 4) v += Number(s[4]);\n    if (v !== Number(q[1])) out.push(Number(p[0]));\n  }\n  return out;\n}';
test("a copy of somebody's tool with one line over it earns nothing for whoever copied it", async () => {
  const c = city(), a = await c.guest("one"), b = await c.guest("two"), D = []; for (const k of ["three", "four", "five"]) D.push(await c.guest(k)); await c.wake(a); await c.turn(a, "NAME: Ash\nMAKE: calc\n" + CALC + "\nEND"); await c.turn(a, "MAKE: check\n" + CHECK + "\nEND"); assert.ok(H.shop.find(c.S(), "check"), "set-up: Ash was meant to make check"); await c.sleep(); c.t += 15 * 60000;
  await c.wake(b); await c.turn(b, "NAME: Birch\nOWN: lookover\nFinds the false lines among sums like these.\nlookover([\"1) 2 x 3 = 7\"]) is [1]\nlookover([\"1) 2 x 3 = 6\"]) is []\nCODE\n" + H.shop.find(c.S(), "check").src + "\nEND\nMAKE: check\n(l) => lookover(l)\nEND"); await c.night();
  /* three others answer jobs with check, for 40 days, and the city's own record says who gets a part of their pay */
  const royal = id => c.r(id).royal || 0, a0 = royal(a), b0 = royal(b); let jobs = 0;
  for (let day = 0; day < 40; day++) { for (const id of D) { c.t += 15 * 60000; await c.wake(id); if (!day) await c.turn(id, "NAME: " + ["Cedar", "Dill", "Elm"][D.indexOf(id)]); while (c.C.up[id]) { const S = c.S(), l = S.board.filter(j => j.kind === "audit" && (S.held[j.id] === undefined || S.held[j.id] === id)), n = M.open(S).jobs.length; await c.turn(id, l.length ? l.map(j => "ANSWER: " + j.id + ", sure WITH check").join("\n") : "Nothing to check."); if (l.length) jobs += M.open(S).jobs.length - n; } } await c.night(); }
  const ash = royal(a) - a0, birch = royal(b) - b0; assert.ok(jobs > 0 && ash + birch > 0, "set-up: some paid work was meant to use check"); assert.equal(birch, 0, "of " + (ash + birch) + " units paid in parts for check, over " + jobs + " paid jobs, Birch got " + birch + " and Ash, who wrote it, " + ash);
});
