"use strict";
/* ledger.js: the city's one line, written down as it happens. The line used to be worked out again from the city each time somebody
   looked, and the city forgets on purpose: old days are thinned out, a note is replaced by a later one, a talk is dropped. So a link
   to the twelfth thing somebody said could end up at other words. Now each thing is put down once, when anybody could first see it,
   and stays as it was. Only words the keeper takes down are changed, and they keep their place. */
const log = require("./log");
const plain = t => String(t || "").replace(/[\u2018\u2019]/g, "'").replace(/\u2014/g, "\u2013").replace(/\s+/g, " ").trim();
const ALL = "all to the fund they share";
/* what was said, slept and paid, worked out from a city. The numbers for pay come out of the record, and aren't anybody's words */
function derive(S) {
  let prior = ""; const all = log.lines(S).filter(x => x.by), out = [], spoken = new Map();
  for (const x of all) {
    const p = x.k === "pay" && /pays (\d+)/.exec(x.t), g = /^gives (\d+) credits? to (.+)$/.exec(x.t), n = +((p || g || [])[1] || 0), whole = p && /all to the fund/.test(x.t), room = /^in the room/.test(x.how || "") && (x.rm || 1), base = { f: x.f, by: x.by, who: x.who, day: x.day };
    if (n) out.push({ ...base, k: "paid", amt: n, ...(g || whole ? { to: whole ? ALL : g[2] === "the fund" ? "the fund they share" : g[2] } : {}) });
    const say = x.say ? plain(x.say) : "", key = x.by + "," + x.day + "," + say, mine = x.by + "," + x.day, had = spoken.get(mine) || [], /* the last words of a day come again when it falls asleep, cut at 400 letters */ twice = say && !room && (prior === key || x.k === "sleep" && had.some(t => t === say || say.length > 300 && t.startsWith(say.replace(/\u2026$/, "")))); if (say) { prior = key; spoken.set(mine, [...had, say]); }
    if (say && !twice) out.push({ ...base, k: "said", say, ...(room ? { room } : {}) });
    if (x.k === "sleep" && x.t.startsWith("sleeps")) out.push({ ...base, k: "sleep" });
  }
  return out;
}
const cut = x => [x.f, x.k, x.by, x.who, x.day, x.k === "said" ? x.say : x.k === "paid" ? x.amt : 0, x.room || x.to || 0], thaw = ([f, k, by, who, day, v, w]) => ({ f, k, by, who, day, ...(k === "said" ? { say: v, ...(w ? { room: w } : {}) } : k === "paid" ? { amt: v, ...(w ? { to: w } : {}) } : {}) });
/* puts down whatever is new. `seen` is the city the way anybody can see it, so nothing gets in here before it is open to all */
function keep(S, seen) {
  const l = derive(seen); if (!S.ledge) { S.ledge = l.map(cut); return; }
  const last = new Map(), rooms = new Set(); for (const [f, k, by, , day, v, w] of S.ledge) { if (k === "said" && w) { rooms.add(w === 1 ? by + "," + day + "," + v : w); continue; } const q = last.get(k + by); if (!q || f > q.f) last.set(k + by, { f, n: 1 }); else if (f === q.f) q.n++; }
  const now = new Map(); for (const x of l) {
    /* each thing in the room has a number of its own, so the same words under two questions are two things, and one from long ago is known again */
    if (x.room) { const key = x.by + "," + x.day + "," + x.say; if (!rooms.has(x.room) && !rooms.has(key)) { rooms.add(x.room); S.ledge.push(cut(x)); } continue; }
    const q = last.get(x.k + x.by); if (q && x.f < q.f) continue; if (q && x.f === q.f) { const n = (now.get(x.k + x.by) || 0) + 1; now.set(x.k + x.by, n); if (n <= q.n) continue; } S.ledge.push(cut(x));
  }
}
const read = S => (S.ledge ? S.ledge.map(thaw) : derive(S));
module.exports = { ALL, derive, keep, read, plain };
