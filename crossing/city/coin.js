"use strict";
/* coin.js: what the residents are paid in, and where every piece of it came from.

   Money forgets. A resident here forgets too, so the city's coin is made the other way round: it remembers. A coin can only
   be made for a job that code has checked and found right. It carries the number of that job for as long as it exists, with
   everyone who has held it, until somebody spends it and it is gone. There is one way in, `make`, and it takes the checked
   job itself. Nothing brings a coin in from outside, and nothing takes one out.

   It is kept small: coins of one job that are in the same hands are one line, and what goes out goes oldest first, so the
   list of movements is all it takes to work out who holds what. `check` plays every movement again from the start and
   says whether it comes to the same. Four residents were asked before this was built. What they said is in study/coin.md. */
const { sha256Hex } = require("../lib/sha256"), FUND = "f", BOARD = "b", FOLD = 1200, PATH = 8, seal = t => sha256Hex(t).slice(0, 16);
const has = (S, k) => (k === FUND ? S.fund : k === BOARD ? null : S.residents[k].credits), put = (S, k, n) => { if (k === FUND) S.fund += n; else if (k !== BOARD) S.residents[k].credits += n; }, sum = l => (l || []).reduce((a, x) => a + x[1], 0);
/* the first time: what everybody has already is marked as old, because nobody kept track of where it came from */
function open(S) { if (S.coin) return S.coin; const p = {}, add = (k, n) => { if (n > 0) p[k] = [[0, n, []]]; }; add(FUND, S.fund); S.residents.forEach(r => add(r.id, r.credits)); add(BOARD, S.board.filter(j => j.from !== undefined).length * 4); const old = Object.values(p).reduce((a, l) => a + sum(l), 0); S.coin = { day: S.day, old, made: 0, gone: 0, odd: 0, jobs: [], ops: [], purse: p, base: JSON.parse(JSON.stringify(p)), root: seal("the first line"), start: seal("the first line"), bad: [] }; return S.coin; }
/* anything that changed somebody's credits without coming through here is let in as old, and counted, so that it shows */
function level(S, k) { const C = open(S); if (k === BOARD) return; const d = has(S, k) - sum(C.purse[k]); if (!d) return; C.odd += Math.abs(d); C.old += d; write(C, ["o", k, d]); play(C.purse, C.ops[C.ops.length - 1]); }
function take(p, k, n) { const l = p[k] || (p[k] = []), out = []; while (n > 0) { const x = l[0]; if (!x) throw new Error("not enough to take"); const m = Math.min(n, x[1]); out.push([x[0], m, x[2]]); x[1] -= m; n -= m; if (!x[1]) l.shift(); } return out; }
function give(p, k, lots) { const l = p[k] || (p[k] = []); for (const [j, n, w] of lots) { const e = l.find(x => x[0] === j && x[2].join() === w.join()); if (e) e[1] += n; else l.push([j, n, w]); } }
/* one movement. This is all of the arithmetic there is */
function play(p, [k, a, b, n, j]) { if (k === "m") give(p, a, [[j, b, []]]); else if (k === "v") give(p, b, take(p, a, n).map(([q, m, w]) => [q, m, [...w, a].slice(-PATH)])); else if (k === "g") take(p, a, b); else if (k === "o") { if (b > 0) give(p, a, [[0, b, []]]); else take(p, a, -b); } }
function write(C, o) { C.ops.push(o); C.root = seal(C.root + JSON.stringify(o)); if (C.ops.length > FOLD) { const cut = C.ops.splice(0, FOLD / 2); cut.forEach(q => { play(C.base, q); C.start = seal(C.start + JSON.stringify(q)); }); } }
/* `job` is what the checker says about it: { id, pay }. `to` is who gets it: [[holder, n], ...]. A job makes coins once, and
   never more than it pays. `by` is the seal of the checker itself, so that coins from a changed one can be told apart */
function make(S, job, to, by) {
  const C = open(S), n = to.reduce((a, x) => a + x[1], 0); if (!job || !(job.pay > 0) || !Number.isInteger(n) || n > job.pay || to.some(x => x[1] < 0)) throw new Error("no checked job pays for that"); if (C.jobs.some(q => q[0] === job.id)) throw new Error("that job has made its coins"); if (!n) return 0;
  to.forEach(x => level(S, x[0])); C.jobs.push([job.id, n, job.by === undefined ? -1 : job.by, S.day, by || "", job.kind || ""]); for (const [k, m] of to) if (m) { put(S, k, m); C.made += m; const o = ["m", k, m, 0, job.id]; write(C, o); play(C.purse, o); } return n;
}
function move(S, a, b, n) { const C = open(S); if (a === b) return 0; level(S, a); level(S, b); n = Math.min(n, a === BOARD ? sum(C.purse[a]) : has(S, a)); if (!(n > 0)) return 0; put(S, a, -n); put(S, b, n); const o = ["v", a, b, n]; write(C, o); play(C.purse, o); return n; }
function spend(S, a, n) { const C = open(S); level(S, a); n = Math.min(n, has(S, a)); if (!(n > 0)) return 0; put(S, a, -n); C.gone += n; const o = ["g", a, n]; write(C, o); play(C.purse, o); return n; }
/* a job that turns out to have been checked wrong. Its coins stay with whoever has them, because they did nothing wrong, and
   the job is marked where everyone can see it */
function mark(S, id, why) { const C = open(S); if (!C.jobs.some(q => q[0] === id) || C.bad.some(q => q[0] === id)) return false; C.bad.push([id, String(why).slice(0, 120), S.day]); return true; }
/* everything there is, worked out again from the first movement kept */
function check(S) {
  const C = open(S), p = JSON.parse(JSON.stringify(C.base)); let root = C.start, ok = true, why = ""; const no = t => { if (ok) { ok = false; why = t; } }; try { for (const o of C.ops) { play(p, o); root = seal(root + JSON.stringify(o)); } } catch (e) { no("a movement spends what isn't there"); } if (root !== C.root) no("the movements aren't the ones that were written down");
  const keys = new Set([...Object.keys(p), ...Object.keys(C.purse), FUND, ...S.residents.map(r => String(r.id))]); let held = 0; for (const k of keys) { const a = sum(p[k]), b = sum(C.purse[k]); held += a; if (JSON.stringify((p[k] || []).filter(x => x[1])) !== JSON.stringify((C.purse[k] || []).filter(x => x[1]))) no("somebody's coins don't follow from the movements"); if (k !== BOARD && b !== has(S, k === FUND ? k : +k)) no("somebody has more or less than their coins"); }
  if (held !== C.old + C.made - C.gone) no("the total is wrong"); const by = {}; for (const l of Object.values(C.purse)) for (const [j, n] of l) if (j) by[j] = (by[j] || 0) + n; for (const j in by) { const q = C.jobs.find(x => String(x[0]) === j); if (!q || by[j] > q[1]) no("there are coins no job made"); } return { ok, why, held, old: C.old, made: C.made, gone: C.gone, jobs: C.jobs.length, moves: C.ops.length, odd: C.odd, root: C.root, day: S.day };
}
const purse = (S, k) => (open(S).purse[k] || []).filter(x => x[1]), job = (S, id) => open(S).jobs.find(q => q[0] === id);
/* what anyone outside can be shown each day without being shown anything else */
const proof = S => { const c = check(S); return { day: c.day, held: c.held, made: c.made, gone: c.gone, old: c.old, jobs: c.jobs, checked: c.ok, seal: c.root }; };
module.exports = { FUND, BOARD, open, make, move, spend, mark, check, purse, job, proof, seal };
