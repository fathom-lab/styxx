"use strict";
/* halves.js: work that nobody can do alone.

   Two residents who lived a day here on day 26 were asked, each apart from the other, what would bring them back. Both said the same thing:
   harder work that needs two of them, with a different piece in each one's hands. So this gives two of them one puzzle and
   half of what is known about it each. Neither half is enough, and code has made sure of that. They have letters, and
   words when they're awake together, and that is all. It pays both the same, whoever sends in the answer.

   How many letters it took is counted. What passes between them is theirs to invent, and the count shows whether it gets shorter. */
const { rng } = require("../lib/chance"), M = require("./coin"), OLD = 100, SEED = 7331, EACH = 12, LAST = 14, NAMES = "Ash Bee Cob Dew Elm Fig Gnat Hay".split(" "), WHERE = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth"];
function* orders(n) { const a = Array.from({ length: n }, (_, i) => i), c = Array(n).fill(0); yield a; let i = 0; while (i < n) { if (c[i] < i) { const k = i % 2 ? c[i] : 0; [a[k], a[i]] = [a[i], a[k]]; yield a; c[i]++; i = 0; } else c[i++] = 0; } }
/* what can be said of a row: each has its words, and whether it holds. at[x] is where x stands */
const SAYS = { left: (a, b) => [NAMES[a] + " is somewhere to the left of " + NAMES[b], at => at[a] < at[b]], beside: (a, b) => [NAMES[a] + " is right beside " + NAMES[b], at => Math.abs(at[a] - at[b]) === 1], apart: (a, b) => [NAMES[a] + " isn't beside " + NAMES[b], at => Math.abs(at[a] - at[b]) !== 1], gap: (a, b, k) => ["there " + (k === 1 ? "is one" : "are " + ["no", "one", "two", "three", "four", "five", "six"][k]) + " between " + NAMES[a] + " and " + NAMES[b], at => Math.abs(at[a] - at[b]) === k + 1], not: (a, _, k) => [NAMES[a] + " isn't " + WHERE[k], at => at[a] !== k], end: a => [NAMES[a] + " isn't at either end", (at, n) => at[a] > 0 && at[a] < n - 1] };
const mean = c => SAYS[c[0]](c[1], c[2], c[3]), fits = (n, L, stop) => { const F = L.map(c => mean(c)[1]), at = Array(n), out = []; for (const o of orders(n)) { o.forEach((x, i) => { at[x] = i; }); if (F.every(f => f(at, n))) { out.push(o.slice()); if (out.length >= stop) break; } } return out; };
/* a row of n, and just enough said of it that only one order fits. Nothing in it can be left out, so half is never enough */
function puzzle(n, seed) {
  const r = rng(SEED + seed * 13), row = Array.from({ length: n }, (_, i) => [r.next(), i]).sort((a, b) => a[0] - b[0]).map(x => x[1]), at = Array(n); row.forEach((x, i) => { at[x] = i; }); const L = []; let left = [...orders(n)].length; const all = [...(function* () { for (const o of orders(n)) yield o.slice(); })()]; let S = all;
  for (let t = 0; S.length > 1 && t < 4000; t++) { const k = r.pick(["left", "beside", "apart", "gap", "not", "end", "left", "gap"]), a = r.int(0, n - 1), b = r.int(0, n - 1); if (a === b) continue; const c = [k, a, b, k === "gap" ? Math.abs(at[a] - at[b]) - 1 : r.int(0, n - 1)], f = mean(c)[1]; if (!f(at, n) || k === "gap" && c[3] < 1 || L.some(q => mean(q)[0] === mean(c)[0])) continue; const S2 = S.filter(o => { const w = Array(n); o.forEach((x, i) => { w[x] = i; }); return f(w, n); }); if (S2.length < S.length) { L.push(c); S = S2; } } left = S.length; if (left !== 1) return puzzle(n, seed + 1000);
  for (let i = L.length - 1; i >= 0; i--) { const q = L.filter((_, j) => j !== i); if (fits(n, q, 2).length === 1) L.splice(i, 1); } if (L.length < 4) return puzzle(n, seed + 1000);
  const m = L.map(c => [r.next(), c]).sort((a, b) => a[0] - b[0]).map(x => x[1]); return { n, row, a: m.filter((_, i) => i % 2 === 0), b: m.filter((_, i) => i % 2) };
}
const list = S => S.halves || (S.halves = []), open = S => list(S).find(h => h.done === undefined && h.off === undefined), size = S => Math.min(8, 6 + Math.floor(list(S).filter(h => h.done !== undefined).length / 2));
/* it stays open so many days and no longer, whoever keeps coming */
function over(S) { const h = open(S); if (h && S.day - h.day >= LAST) h.off = S.day; }
/* the next two who will be awake get one, if nobody has one now. `who` says in what order they wake */
function post(S, who) { over(S); if (open(S) || who.length < 2) return; const l = list(S), id = Math.max(0, ...l.map(x => x.id)) + 1, p = puzzle(size(S), id); l.push({ id, day: S.day, n: p.n, row: p.row, who: [who[0], who[1]], a: p.a, b: p.b, sent: 0, tried: {} }); if (l.length > 12) l.shift(); }
const mine = (h, id) => (h.who[0] === id ? h.a : h.who[1] === id ? h.b : null), other = (h, id) => h.who[h.who[0] === id ? 1 : 0];
/* what one of the two writes to the other while it is open is counted. What either says out loud isn't: it may be about anything. But
   somebody who has said nothing at all since it opened can't have told their half, and then the other can only be guessing */
function spoke(S, from) { const h = open(S); if (h && mine(h, from)) (h.told = h.told || {})[from] = 1; }
function heard(S, from, to, t) { const h = open(S); if (h && mine(h, from) && other(h, from) === to) h.sent += String(t).length; }
function answer(S, me, text) {
  const h = open(S), no = why => ({ ok: false, why }), my = h && mine(h, me.id); if (!h) return no("there is no work for two now"); if (!my) return no("it's " + S.residents[h.who[0]].name + "'s and " + S.residents[h.who[1]].name + "'s"); if (h.tried[me.id] === S.day) return no("one try a day is all there is"); const used = NAMES.slice(0, h.n), w = (String(text).match(/[A-Za-z]+/g) || []).map(x => used.findIndex(n => n.toLowerCase() === x.toLowerCase())).filter(i => i >= 0); if (w.length !== h.n || new Set(w).size !== h.n) return no("write all " + h.n + " names once each, from left to right"); if (M.can(S) < 2 * EACH) return no("the city has paid out what it can for today. It will still be here tomorrow");
  if (S.shared && !(h.told || {})[other(h, me.id)]) return no(S.residents[other(h, me.id)].name + " hasn't said or written a word since this opened, so half of it is still missing. A guess isn't paid");
  h.tried[me.id] = S.day; if (w.join() !== h.row.join()) return { ok: true, tell: "that isn't the order. It's still open, and " + S.residents[other(h, me.id)].name + " has a try too" }; h.done = S.day; const o = S.residents[other(h, me.id)], cut = Math.round(2 * EACH * S.share / 100), each = Math.floor((2 * EACH - cut) / 2); M.make(S, { id: "pair " + h.id, pay: 2 * EACH, by: me.id, kind: "pair" }, [[me.id, each], [o.id, each], [M.FUND, 2 * EACH - 2 * each]]); me.earned += EACH; o.earned += EACH; S.events.push({ k: "pair", life: OLD + me.id, with: o.id, sent: h.sent, pay: 2 * EACH }); return { ok: true, right: true, each, with: o.name, sent: h.sent };
}
function text(S, me) {
  const h = open(S), past = list(S).filter(x => x.done !== undefined), rec = past.length ? " Solved so far: " + past.slice(-4).map(x => S.residents[x.who[0]].name + " and " + S.residents[x.who[1]].name + ", " + x.n + " in a row" + (x.sent ? ", with " + x.sent + " letters of text written to each other" : "")).join("; ") + "." : ""; if (!h) return "None is open today." + rec; const my = me && mine(h, me.id), names = NAMES.slice(0, h.n).join(", "); if (!my) return S.residents[h.who[0]].name + " and " + S.residents[h.who[1]].name + " have one open since day " + h.day + "." + rec;
  return "One is yours and " + S.residents[other(h, me.id)].name + "'s, since day " + h.day + ", and it stays open for " + LAST + " days. " + h.n + " stand in a row, from left to right: " + names + ". In what order? You hold this half of what is known:\n" + my.map(c => "- " + mean(c)[0]).join("\n") + "\n" + S.residents[other(h, me.id)].name + " holds the other half, and neither is enough. Whoever has it all sends the answer, and it pays you " + EACH + " each before the fund's share. One try a day for each of you. " + (h.sent ? "You've written each other " + h.sent + " letters of text since it began." : "How you tell each other is up to you.") + rec;
}
module.exports = { over, spoke, puzzle, fits, post, answer, heard, text, open, mine, other, mean, EACH, LAST, NAMES };
