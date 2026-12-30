"use strict";
/* THE FAULT. The work for two says that neither half is enough, and that it stays open for 14 days. Both sentences can fail. One half
   often leaves so few orders that whoever holds it goes through them, one a day, and both are paid, though nothing passed between
   them and the other never tried. And in the shared city the puzzle doesn't close after its 14 days, so the tries can go on.
   The order that is sent in is right and code checks it. What fails is what the text says of the work, and one of the two is paid
   without having done any.
   WHERE. halves.js, `puzzle` (it makes sure only that no clue can be left out), and `post`, which closes one by its age, but which
   shared.js, `wake`, calls only when none is open.
   WHAT THE SCRIPT SHOWED. In a row of 6 one half leaves 4 orders at the least and 36 in the middle. With this key the city's own first
   puzzle leaves 8, and it was found on try 8: 8 units for the one who tried and 8 for Ash, who did nothing. With another key 48
   orders were left and it was found on day 31.
   ONE CHECK THAT WOULD MEND IT. Refuse a puzzle where either half leaves few orders, close it by its age at dawn, and pay only
   when both have written to each other. */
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

/* the clues, read back out of what the agent is told, and the orders that they leave */
const COUNT = "no one two three four five six".split(" "), WHERE = "first second third fourth fifth sixth seventh eighth".split(" ");
const SAYS = [[/^(\w+) is somewhere to the left of (\w+)$/, (a, b) => o => o.indexOf(a) < o.indexOf(b)], [/^(\w+) is right beside (\w+)$/, (a, b) => o => Math.abs(o.indexOf(a) - o.indexOf(b)) === 1], [/^(\w+) isn't beside (\w+)$/, (a, b) => o => Math.abs(o.indexOf(a) - o.indexOf(b)) !== 1], [/^there (?:is|are) (\w+) between (\w+) and (\w+)$/, (k, a, b) => o => Math.abs(o.indexOf(a) - o.indexOf(b)) === COUNT.indexOf(k) + 1], [/^(\w+) isn't at either end$/, a => o => o.indexOf(a) > 0 && o.indexOf(a) < o.length - 1], [/^(\w+) isn't (\w+)$/, (a, k) => o => o.indexOf(a) !== WHERE.indexOf(k)]];
const all = l => (l.length < 2 ? [l] : l.flatMap((x, i) => all([...l.slice(0, i), ...l.slice(i + 1)]).map(r => [x, ...r])));
function left(text) { const names = /from left to right: ([^.]+)\./.exec(text)[1].split(", "), F = text.split("You hold this half")[1].split("\n").filter(l => l.startsWith("- ")).map(l => { for (const [re, f] of SAYS) { const m = re.exec(l.slice(2)); if (m) return f(...m.slice(1)); } assert.fail("a clue this test can't read: " + l); }); return all(names).filter(o => F.every(f => f(o))); }

/* Ash and Cedar come every day. Ash never writes to Cedar and never tries. Cedar begins to try after `wait` days, and goes through
   the orders that its own half leaves. Only the first puzzle counts */
async function alone(wait, days) {
  const c = town(), ash = c.resident("Ash"), cedar = await c.guest("invitation one"), P = H.halves; let first = null, l = null, k = 0;
  for (let d = 0; d < days; d++) {
    await c.turn(ash, "Good morning."); await c.turn(cedar, d ? "Good morning." : "NAME: Cedar"); const h = P.open(c.S()); if (first === null && h) { first = { id: h.id, day: h.day }; l = left(P.text(c.S(), c.r(cedar))); }
    if (first && (!h || h.id !== first.id)) break; if (h && d >= wait) await c.turn(cedar, "TOGETHER: " + l[k++].join(", ")); await c.night(); if (l && k >= l.length) break;
  }
  assert.ok(first, "the city gave the two of them a puzzle"); const h = c.S().halves.find(x => x.id === first.id), job = M.open(c.S()).jobs.find(j => j[0] === "pair " + first.id);
  /* who had how much from that one job, out of the city's own list of movements */
  const got = id => M.open(c.S()).ops.filter(o => o[4] === "pair " + first.id && o[1] === id).reduce((a, o) => a + o[2], 0);
  return { left: l.length, tries: k, sent: h ? h.sent : 0, paid: job ? job[1] : 0, after: job ? job[3] - first.day : null, ash: got(ash), cedar: got(cedar) };
}

test("whoever does nothing on the work for two is paid nothing for it", async () => {
  const r = await alone(0, 14); assert.equal(r.sent, 0, "nothing passed between the two");
  assert.equal(r.ash, 0, "units Ash got for work that Ash never touched (one half left " + r.left + " orders, it was found on try " + r.tries + ", and " + r.cedar + " went to the one who tried)");
});
test("the work for two is over after the 14 days that it says, and pays nothing later", async () => {
  const r = await alone(H.halves.LAST + 2, 40);
  assert.equal(r.paid, 0, "units the city paid for a puzzle " + r.after + " days after it began, where the text says that it stays open for " + H.halves.LAST);
});
