"use strict";
/* supply.js: a stand-in for everything outside a house that stands on a fixed supply of test units (rules.js, `open`
   with `supply`). It is a study: the units are numbers in this object and nothing else.

   The ledger says who outside holds how many units (`out`), how many are held outside for the house (`held`), and how
   many an agent sent out by its own step while nobody was known to hold its mark (`waiting`, under the agent's name).
   `check` counts them: every unit of the supply is in one of the three, and none twice.

   The bridge moves units on the ledger and in the house together, or not at all: the ledger moves first, the house's own
   act runs, and if the house refuses, the ledger is put back. An agent's own step (SEND) runs inside a life, where no
   bridge stands beside it, so `sync` reads the house's book afterwards and does the outside part. Between such a step and
   the next `sync` more is held for the house than is in it, and never less. The same goes for upkeep paid ahead (a stay)
   that the house itself gives back when an agent no longer lives there: the line names the person, and `sync` pays it.

   Every act first checks that the house's book still holds the line the ledger read last, and ends by reading the lines
   the act itself wrote. So a house that was put back to an older day is refused at the first act, and `reserves` says it.
   The other way round too: a line that moved units in or out and that this ledger did not make (nor an agent's own step, nor
   the house itself) means this ledger is older than the house, or that somebody went past it, and then every act is refused.
   What an older ledger can't tell: what was done outside alone after that copy was made (`give`, `own`), as no line of the house says it.

   What it takes on trust: that everybody goes through these functions, one house to a ledger, and that whoever calls
   `give`, `bring`, `fund` or `stay` in a person's name is that person. An agent's units go out only on its mark. */
const q = require("./rules");
const FIELDS = ["held", "seen", "head"], SETS = ["out", "waiting", "owners"], set = o => Object.assign(Object.create(null), o);
const units = n => { if (!Number.isSafeInteger(n) || n < 1) throw new Error("units move in whole numbers, 1 or more"); };
const total = o => Object.values(o).reduce((a, n) => a + n, 0);
const person = p => { if (!q.named(p)) throw new Error("the name of a person outside has to pass the test an agent's name passes"); };

function make(supply, holders) {
  const L = { supply, out: set({}), held: 0, waiting: set({}), owners: set({}), seen: 0, head: "" };
  if (!Number.isSafeInteger(supply) || supply < 1 || supply > 9e15) throw new Error("the supply is a whole number of units, 1 to 9000000000000000");
  for (const [p, n] of Object.entries(holders || {})) { person(p); if (!Number.isSafeInteger(n) || n < 0) throw new Error("a person holds a whole number of units"); L.out[p] = n; }
  if (total(L.out) !== supply) throw new Error("the people outside hold " + total(L.out) + " units in all, and the supply is " + supply); return L;
}
const take = (L, p, n) => { person(p); units(n); if (!((L.out[p] || 0) >= n)) throw new Error(p + " holds " + (L.out[p] || 0) + " units"); L.out[p] -= n; };
const put = (L, p, n) => { person(p); L.out[p] = (L.out[p] || 0) + n; };
const keep = (L, n) => { if (L.held < n) throw new Error("only " + L.held + " units are held for the house"); L.held -= n; };
function give(L, from, to, n) { person(to); take(L, from, n); put(L, to, n); return n; }

const OTHER = "the book does not hold the line that was read last: it was put back or written again", OLDER = "the book holds a line that moved units in or out and that this ledger did not make: this ledger is older than the house, or somebody went past it", lost = (L, H) => { const last = L.seen ? H.book.entries[L.seen - 1] : null; return !!L.seen && (!last || last.entry_id !== L.head); };
const edge = a => a === "outside" || String(a).startsWith("outside/"), foreign = (L, H) => H.book.entries.slice(L.seen).some(e => e.kind === "move" && (edge(e.from) || edge(e.to)) && e.own_step !== true && e.house_step !== true);
/* one act on both sides, between two readings of the book: the first takes in what lives did since, and refuses what no ledger of this house's made, the second the act's own lines */
const act = (L, H, outside, house) => together(L, () => { readOn(L, H); outside(); }, () => { const r = house(); readOn(L, H, true); return r; });
/* both parts or neither */
function together(L, outside, house) {
  const was = { ...Object.fromEntries(FIELDS.map(k => [k, L[k]])), ...Object.fromEntries(SETS.map(k => [k, set(L[k])])) };
  try { outside(); return house(); } catch (e) { Object.assign(L, was); throw e; }
}
const bring = (L, H, p, name, n) => act(L, H, () => { take(L, p, n); L.held += n; }, () => q.bring(H, p, name, n));
/* `o.most`: the highest rate at which this customer's units may be set apart, for all it has in the till, or null for no limit. Every payment says it, or the house refuses it. The answer gives it back, with the rate now */
const fund = (L, H, p, n, o) => act(L, H, () => { take(L, p, n); L.held += n; }, () => q.fund(H, p, n, o));
const refund = (L, H, p, n) => act(L, H, () => { units(n); keep(L, n); put(L, p, n); }, () => q.refund(H, p, n));
/* whoever shows the right mark says where the units go. To be paid makes nobody the holder of a name: only `own` says who that is */
const send = (L, H, name, mark, n, p) => act(L, H, () => { units(n); keep(L, n); put(L, p, n); }, () => q.send(H, name, mark, n, p));
const draw = (L, H, n, why, p) => act(L, H, () => { units(n); keep(L, n); put(L, p, n); }, () => q.draw(H, n, why));

/* upkeep paid ahead for an agent, and what is left of it taken back by the person who paid it */
const stay = (L, H, p, name, n, o) => act(L, H, () => { take(L, p, n); L.held += n; }, () => q.stay(H, p, name, n, o));      // `o.most`: the most these units pay toward one wake's dues, or null for no limit. It too is said at every payment
const unstay = (L, H, p, name, n) => act(L, H, () => { units(n); keep(L, n); put(L, p, n); }, () => q.unstay(H, p, name, n));

/* who outside holds an agent's mark: only on the mark, which the house checks and does not show. It takes the place of an
   earlier record. Units that waited for that agent go to the person now */
const record = (L, name, p) => { L.owners[name] = p; const n = L.waiting[name] || 0; if (n) { delete L.waiting[name]; put(L, p, n); } return n; };
const own = (L, H, name, mark, p) => act(L, H, () => { if (!q.named(name)) throw new Error("that is no agent's name"); person(p); if (!q.isMark(H, name, mark)) throw new Error("that is not the mark the name " + name + " is held under"); }, () => record(L, name, p));
/* the units that agents' own steps sent out, and that the house itself gave back from a stay, since the last sync, read from the book. A book that no longer holds the line
   read last is another book, or was put back to an older day, and one with a line this ledger should have made and did not is newer than the ledger: then nothing is moved. `mine`: the lines are those of the act just done */
const sync = (L, H) => together(L, () => {}, () => readOn(L, H));
function readOn(L, H, mine) {
    const es = H.book.entries; if (lost(L, H)) throw new Error(OTHER); if (!mine && foreign(L, H)) throw new Error(OLDER);
    let sent = 0; for (const e of es.slice(L.seen)) if (e.kind === "move" && e.own_step === true && e.to === "outside") { keep(L, e.credit); sent += e.credit; const p = L.owners[e.from]; if (p) put(L, p, e.credit); else L.waiting[e.from] = (L.waiting[e.from] || 0) + e.credit; }
      else if (e.kind === "move" && e.house_step === true && e.to === "outside/" + e.person) { keep(L, e.credit); put(L, e.person, e.credit); sent += e.credit; }
    L.seen = es.length; L.head = es.length ? es[es.length - 1].entry_id : ""; return sent;
}
const reserves = (L, H) => { const r = q.reserves(H, L.held); return lost(L, H) ? { ...r, ok: false, why: OTHER } : foreign(L, H) ? { ...r, ok: false, why: OLDER } : r; };
function check(L) {
  const problems = [], all = [L.held, ...Object.values(L.out), ...Object.values(L.waiting)], sum = all.reduce((a, n) => a + n, 0);
  if (!all.every(n => Number.isSafeInteger(n) && n >= 0)) problems.push("somebody holds less than nothing, or a part of a unit"); if (sum !== L.supply) problems.push("the ledger holds " + sum + " units, and the supply is " + L.supply);
  return { ok: !problems.length, problems, outside: total(L.out), waiting: total(L.waiting), held: L.held };
}
module.exports = { make, give, bring, fund, refund, send, draw, stay, unstay, own, sync, reserves, check };
