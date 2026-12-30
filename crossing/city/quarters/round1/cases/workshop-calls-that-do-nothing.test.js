"use strict";
/* THE FAULT. When somebody answers a job WITH a tool, every tool that was called gets a share of the pay, whether the answer
   needed it or not. So a maker writes calls to small tools of its own into its tool, throws away what they give, and takes most
   of the share of the one whose tool really does the work.
   WHERE. shop.js, `answer`: `need` is every tool the run called. When a tool is made, code asks of each one whether it was needed
   (`needed` in tool.js), and here nobody asks.
   WHAT THE SCRIPT SHOWED, over 60 days and the same 17 jobs of others: Ash's check stands on Cedar's calc. Without idle calls the
   parts were 17 to Ash and 16 to Cedar. With two idle calls they were 25 to Ash and 8 to Cedar. The two places cost Ash 8.
   ONE CHECK THAT WOULD MEND IT. When a job is answered with a tool, pay only the tools that were found to be needed. */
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

const CALC = '(t) => {\n  const s = t.split(" ");\n  const v = s[1] === "x" ? Number(s[0]) * Number(s[2]) : Number(s[0]) / Number(s[2]);\n  return s.length > 4 ? v + Number(s[4]) : v;\n}';
const check = idle => "(lines) => {\n" + idle.map(p => "  " + p + "(1);\n").join("") + "  return lines.filter(l => { const q = l.split(\") \")[1].split(\" = \"); return calc(q[0]) !== Number(q[1]); }).map(l => Number(l.split(\")\")[0]));\n}";

async function live(idle) {
  const c = town(), W = H.shop, ash = await c.guest("one"), cedar = await c.guest("two"), others = [await c.guest("three"), await c.guest("four"), await c.guest("five")];
  await c.turn(cedar, "NAME: Cedar\nMAKE: calc\n" + CALC + "\nEND"); await c.sleepAll(); c.later(15); await c.turn(ash, "NAME: Ash");
  if (idle.length) await c.turn(ash, idle.map(p => "OWN: " + p + "\nGives the number one, whatever it is given.\n" + p + "(1) is 1\n" + p + "(2) is 1\nCODE\n(n) => 1\nEND").join("\n"));
  await c.turn(ash, "MAKE: check\n" + check(idle) + "\nEND"); await c.sleepAll(); await c.night(); assert.ok(W.find(c.S(), "check"), "check is on the shelf");
  const parts = id => c.r(id).royal || 0, was = [parts(ash), parts(cedar)]; let jobs = 0;
  for (let day = 0; day < 60; day++) {
    for (const [i, id] of others.entries()) {
      c.later(15); if (!c.r(id).named) await c.turn(id, "NAME: " + ["Dill", "Elm", "Fir"][i]); else await c.turn(id, "Good morning.");
      while (c.C.up[id]) { const S = c.S(), l = S.board.filter(j => j.kind === "audit" && (S.held[j.id] === undefined || S.held[j.id] === id)); jobs += (await c.turn(id, l.map(j => "ANSWER: " + j.id + ", sure WITH check").join("\n") || "Nothing to check.")).filter(x => /It pays \d/.test(x)).length; }
    }
    await c.night();
  }
  return { jobs, ash: parts(ash) - was[0], cedar: parts(cedar) - was[1], idle: idle.reduce((a, n) => a + ((W.find(c.S(), n) || {}).got || 0), 0) };
}

test("a tool that is called and does nothing takes no part of the pay for a job", async () => {
  const a = await live([]), b = await live(["padone", "padtwo"]); assert.ok(a.jobs >= 10 && a.cedar > 0, "others were paid for work that needed calc"); assert.equal(b.jobs, a.jobs, "the same jobs were done both times");
  assert.equal(b.idle, 0, "units paid to the two tools that do nothing (parts to Ash and Cedar: " + a.ash + " and " + a.cedar + " without them, " + b.ash + " and " + b.cedar + " with them)");
  assert.ok(b.cedar >= a.cedar, "whoever made the tool that does the work gets " + b.cedar + " and got " + a.cedar + " without the idle calls");
});
