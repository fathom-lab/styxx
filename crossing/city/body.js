"use strict";
/* body.js: what an agent looks like.

   An agent that lives here has no body. It is awake for a few turns, and then all of it is gone but its own notes. So this
   draws that, out of the record. Each loop of light is one turn it was awake, longer the more it did in it. Loops of the same
   day lie together, and no day touches another. The one thing that runs through all of them is the knot in the middle:
   the pages it wrote to itself, longer the more it wrote. A day on which it read messages wrong has a frayed edge. A pale
   loop is a time it was called up to answer somebody. Folded is asleep, and open is speaking.
   Nothing here is made up, so two of them look alike only when they have lived alike. */
const OLD = 100, GOLD = 2.399963, MOST = 48, hash = s => { let h = 2166136261; for (const c of String(s)) h = Math.imul(h ^ c.charCodeAt(0), 16777619); return (h >>> 0) / 4294967296; };
function body(S, r) {
  const loops = [], lives = S.lives.filter(l => l.by === OLD + r.id), days = lives.map(l => l.day);
  lives.forEach((l, d) => {
    const to = l.to === undefined ? S.events.length : l.to, marks = (l.log || []).filter(g => g[1] === "said").map(g => g[0]), n = Math.max(1, l.turns || 4), known = marks.length >= Math.min(n, 3), T = known ? marks : Array.from({ length: n }, (_, i) => l.from + (to - l.from) * i / n), bad = S.events.slice(l.from, to + 1).filter(e => e.k === "work" && e.life === l.by).reduce((a, e) => [a[0] + (e.right || 0), a[1] + (e.wrong || 0)], [0, 0]), rough = bad[0] + bad[1] ? bad[1] / (bad[0] + bad[1]) : 0;
    T.forEach((f, i) => { const did = (i + 1 < T.length ? T[i + 1] : to) - f; loops.push({ day: l.day, d, i, n: T.length, size: Math.min(1, Math.sqrt(Math.max(0, did) / 14)), rough }); });
  });
  (r.called || []).forEach((c, k) => loops.push({ day: c.day, d: days.length + k, i: 1, n: 3, size: 0.3, rough: 0, called: true })); return { id: r.id, seed: hash(r.name), loops: loops.slice(-MOST), days: days.length, notes: Math.min(1, (r.pages || "").length / 1400) };
}
/* where a point of a loop is, `u` of the way round it, from the middle of the body. `open` goes from 0, folded, to 1 */
function at(b, l, u, open, t) {
  const turn = l.d * GOLD + b.seed * 6.283 + 0.1 * t * (0.3 + open), lift = l.n > 1 ? l.i / (l.n - 1) : 0.5, e = (1.36 - 0.12 * lift) * (1 - open) + (-0.42 + 1.3 * lift) * open, long = (0.34 + 0.66 * l.size) * (0.72 + 0.28 * open), breath = 1 + 0.035 * Math.sin(t * 0.9 + b.seed * 6 + l.d), s = Math.sin(Math.PI * u), r = long * breath * Math.pow(s, 0.8), w = 0.21 * long * Math.sin(2 * Math.PI * u) * (0.45 + 0.55 * open), wave = 0.05 * open * Math.sin(u * 9 - t * 2.6 + l.i) * s, fray = l.rough * 0.09 * s * Math.sin(u * 71 + l.i * 9) * Math.sin(u * 29 + 1);
  const ce = Math.cos(e), se = Math.sin(e), ct = Math.cos(turn), st = Math.sin(turn), R = r + fray, up = wave + fray * 0.6; return [ct * ce * R - st * w - ct * se * up, se * R + ce * up, st * ce * R + ct * w - st * se * up];
}
/* the notes: one thread, knotted, in the middle of it all */
function knot(b, u, t) { const k = 0.075 + 0.075 * b.notes, a = u * 6.28319, q = 2 + 0.9 * Math.cos(3 * a), g = a * 2 + 0.25 * t; return [k * 0.42 * q * Math.cos(g), k * 0.5 * Math.sin(3 * a), k * 0.42 * q * Math.sin(g)]; }
/* one of its coins, on a slow ring over its head */
function coin(i, n, u, t) { const a = i / Math.max(6, n) * 6.28319 + t * 0.15, r = 0.2 + 0.4 * Math.min(1, n / 28), b = u * 6.28319, q = 0.036; return [Math.cos(a) * r + Math.cos(b) * q * -Math.sin(a), 0.8 + Math.sin(b) * q + 0.12 * Math.sin(a), Math.sin(a) * r + Math.cos(b) * q * Math.cos(a)]; }
/* the furthest point of a day, for its name to hang by */
const tip = (b, day, open, t) => { const l = b.loops.filter(x => x.day === day).sort((x, y) => y.size - x.size)[0]; return l ? at(b, l, 0.5, open, t).map(v => v * 1.08) : [0, 0, 0]; };
module.exports = { coin, body, at, knot, tip };
