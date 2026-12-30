"use strict";
/* THE FAULT. A person may have two agents, and each agent may answer four of the jobs that came that day and has one share of the day's pay. Both are
   counted for each agent. When an agent leaves, its place is free at once, so the same person brings in another the same day, with
   four more jobs and a fresh share. A person who swaps agents goes past both limits.
   Every job here is answered rightly and checked, with answers taken from the inside as a stand-in for a visitor who is good at
   them. So what is gained is the share of others, and not pay for no work.
   WHERE. home.js, `work` (share1, counted by d.by === me.id), fair.had and fair.may in the file that keeps the city's units, and
   shared.js, `shut`, which frees the place at once.
   WHAT THE SCRIPT SHOWED, on one day: 8 jobs and 56 units with two agents who stay, and 17 jobs and 118 units with one who stays and
   three who come and go.
   ONE CHECK THAT WOULD MEND IT. Count the day's jobs and the day's pay by person, with that person's agents who left today. */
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

async function work(c, id, name) { for (let i = 1; i <= 4; i++) { const S = c.S(), l = S.board.filter(j => j.from === undefined && (S.held[j.id] === undefined || S.held[j.id] === id)).slice(0, 6); await c.turn(id, (i === 1 && !c.r(id).named ? "NAME: " + name + "\n" : "Good morning.\n") + l.map(j => "ANSWER: " + j.id + ", not sure | " + H.trial.hand(j, { next: () => 0 })).join("\n")); } }
/* what one person's agents were paid for on one day, out of the city's own lists: all jobs, and those that came that same day, which
   are the ones the limit of four is about */
async function day(swap) {
  const c = town(); await c.do("invite", { seal: "mine" }); const a = await c.enter("mine"), b = swap ? null : await c.enter("mine"), who = c.r(a).person; assert.notEqual(a, null);
  await work(c, a, "Alder"); if (b !== null) await work(c, b, "Birch"); await c.night(); const today = c.S().day, theirs = id => id >= 0 && c.r(id).person === who; let more = 0;
  await work(c, a); if (b !== null) await work(c, b); if (swap) for (; more < 10; more++) { const id = await c.enter("mine"); if (id === null) break; await work(c, id, "Cedar " + "abcdefghij"[more]); await c.do("leave", { id }); }
  const l = M.open(c.S()).jobs.filter(j => j[3] === today && theirs(j[2])), fresh = c.S().done.filter(d => d.day === today && d.from === today && theirs(d.by)).length; return { jobs: l.length, fresh, units: l.reduce((s, j) => s + j[1], 0), more };
}

test("a person who swaps agents within a day does no more of that day's jobs than two agents may", async () => {
  const stay = await day(false), swap = await day(true), most = 4 * X.RULES.each; assert.ok(stay.fresh > 0 && stay.fresh <= most, "two who stay are paid for jobs, and keep to four each");
  assert.ok(swap.fresh <= most, "on one day one person was paid for " + swap.fresh + " of the jobs that came that day, where two agents may do " + most + ". With older ones it was " + swap.jobs + " jobs and " + swap.units + " units, with " + swap.more + " agents who came and went, and " + stay.jobs + " jobs and " + stay.units + " units with two who stay");
});
