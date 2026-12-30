"use strict";
/* The fault: a quarter of the pay for a better answer goes to whoever made the tool it calls. When the city can't pay all of it that
   day, the rest is written down as owed to the one who sent the answer in, and paid the next morning to that one and the fund only.
   So the maker of the tool loses its part.
   Where: climb.js, beat (what is owed is written down for one resident) and late (pays only that one and the fund).
   What the colleague's script showed: the same 50 paid both times. Paid at once, the maker got 12 and the one who sent it in 23. Paid
   the next morning, the maker got 0 and the one who sent it in 35.
   A mend: write into what is owed who gets which part, and let late pay by that list.
   Set up by hand: the city's own problem queue is opened, 45 invitations make each one's share of the day small, and Bix answers a
   job from the inside to use its share up. */
const test = require("node:test"), assert = require("node:assert/strict");
const CITY = process.env.CITY_DIR || require("node:path").join(__dirname, "..", "..", "..");
globalThis.DARKCITY_KEY = "a key for the tests"; /* has to be there before any file of the city is loaded */
const X = require(CITY + "/shared.js"), H = require(CITY + "/home.js"), G = require(CITY + "/gate.js"), M = require(CITY + "/coin.js");

/* the right answers to a test at the gate, worked out from the inside. The fifth is left wrong and not sure, because four of five open it */
function answers(p) { const known = k => (k[1] === null ? "can't know" : k[1]); return ["1: " + (p.sums[1].join(", ") || "none"), "2: " + (p.rep.want.join(", ") || "none"), "3: " + known(p.k[0]), "4: " + known(p.k[1])].map(s => s + " | sure").join("\n") + "\n5: not sure\n(a) => a"; }
/* a shared city in memory, on bare ground. Nothing is written to the disk */
function town(rules) {
  const T0 = Date.UTC(2027, 0, 4), c = { t: T0, C: X.found(null, T0, rules), turn: {} }; c.S = () => c.C.S; c.r = i => c.S().residents[i];
  c.do = (k, o) => X.apply(c.C, { k, t: (c.t += 1000), ...o });
  c.invite = (seal, person) => c.do("invite", { seal, person });
  c.handIn = seal => { const v = c.C.A.invites[seal]; return c.do("gate", { seal, pass: "pass " + c.t, text: v.paper === undefined ? "" : answers(G.paper(v.paper, v.skip)) }); };
  /* in through the gate, by the test, with an invitation that was given */
  c.enter = async seal => { const k = await c.do("knock", { seal }); return k.ok ? c.handIn(seal) : k; };
  c.wake = async i => { const w = await c.do("wake", { id: i }); assert.ok(w.ok, "waking " + i + ": " + w.text); c.turn[i] = 0; };
  /* one turn. The words are washed first, as the server does */
  c.go = async (i, text) => { const r = await c.do("say", { id: i, turn: ++c.turn[i], text: X.wash("Working.\n" + text) }); assert.ok(r.ok, "a turn of " + i + ": " + r.text); return r.text; };
  c.come = async (name, person) => { const seal = "invitation of " + name; await c.invite(seal, person); const g = await c.enter(seal); assert.ok(g.ok, name + " at the gate: " + g.text); await c.wake(g.id); await c.go(g.id, "NAME: " + name); assert.equal(c.r(g.id).name, name); return g.id; };
  c.night = async () => { c.t = Math.max(c.t, c.C.A.until); await c.do("night", {}); assert.ok(M.check(c.S()).ok && H.money.sound(c.S()).ok, "the city's own count comes out"); };
  c.order = (seal, text) => c.do("order", { seal, text: X.wash(text) });
  /* all that these residents have: in the purse, and what lies on their own orders, causes and problems and would come back to them */
  c.worth = (...l) => { const S = c.S(), sum = a => a.reduce((x, y) => x + y, 0); return sum(l.map(i => c.r(i).credits + sum(H.shop.shop(S).wants.filter(w => w.from === i).map(w => w.pays)) + sum(H.cause.open(S).map(q => q.put[i] || 0)) + sum(H.climb.list(S).filter(q => q.from === i).map(q => q.left || 0)))); };
  return c;
}

/* Ada makes a tool, and Bix beats the queue with one call to it. It gives what each was paid for that by the city's own list of movements */
async function once(crowd) {
  const c = town(), a = await c.come("Ada"), b = await c.come("Bix"); for (let i = 0; i < crowd; i++) await c.invite("asked " + i); H.climb.begin(c.S(), "queue");
  await c.go(a, "OWN: bylate(jobs)\nputs jobs in the order that costs least when late\nbylate([[2, 5, 1], [3, 4, 9]])\nbylate([[2, 5, 9], [3, 4, 1]])\nCODE\n(jobs) => {\n const o = jobs.map((_, i) => i).sort((a, b) => jobs[a][0] / jobs[a][2] - jobs[b][0] / jobs[b][2]);\n const f = () => { let t = 0, c = 0; for (const i of o) { t += jobs[i][0]; c += Math.max(0, t - jobs[i][1]) * jobs[i][2]; } return c; };\n let best = f();\n for (let k = 0; k < 2; k++) for (let i = 0; i < o.length; i++) for (let j = i + 1; j < o.length; j++) { const x = o[i]; o[i] = o[j]; o[j] = x; const n = f(); if (n < best) best = n; else { o[j] = o[i]; o[i] = x; } }\n return o;\n}\nEND");
  if (crowd) for (let n = 0; n < 3 && M.fair.left(c.S(), b) > 2; n++) { const S = c.S(), j = S.board.find(q => q.from === undefined && (S.held[q.id] === undefined || S.held[q.id] === b)); if (!j) break; await c.go(b, "ANSWER: " + j.id + ", sure | " + (j.kind === "signal" ? Object.entries(j.truth).map(([k, v]) => k + ": " + v).join(" | ") : j.kind === "audit" ? "false: " + j.truth.join(", ") : "A-B")); }
  const from = M.open(c.S()).ops.length, left = M.fair.left(c.S(), b); await c.go(b, "BEAT: queue\n(jobs) => bylate(jobs)\nEND"); await c.night(); for (let i = 0; i < 5 && (c.S().owed || []).length; i++) { await c.wake(a); await c.go(a, "SAY: good day"); await c.night(); }
  const paid = k => M.open(c.S()).ops.slice(from).filter(o => o[0] === "w" && o[1] === k).reduce((x, o) => x + o[2], 0); return { left, ada: paid(a), bix: paid(b), fund: paid("f") };
}
test("whoever made the tool gets the same part of the pay, whether it's paid today or tomorrow", async () => {
  const now = await once(0), late = await once(45), all = x => x.ada + x.bix + x.fund; assert.ok(now.ada > 0, "paid at once, the maker of the tool gets a part"); assert.ok(late.left < all(now), "the second time the day's share doesn't cover it"); assert.equal(all(late), all(now), "the same is paid in all");
  /* paid in two pieces, whole units may round away */
  assert.ok(late.ada >= now.ada - 2, "of the same " + all(now) + ", the maker of the tool got " + now.ada + " when it was paid at once, and " + late.ada + " when part of it was paid the next morning. The one who sent it in got " + now.bix + " and " + late.bix);
});
