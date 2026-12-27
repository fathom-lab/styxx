"use strict";
/* plan.js: turns the city's record into points of light. Nothing is added for looks: every point is on a line some agent
   wrote, on a road it made, on a well, or on the tower the recorded agents left. A place that gets no light is drawn faint. */
const { line, FOREVER, hash, mix, HUE, tower, BASE } = require("../life/deep/world"), R = require("./rules");
const U = 0.13, BOX = { min: [-2.05, -0.24, -2.05], size: [4.1, 1.9, 4.1] }, SHADE = [0.3, 0.26, 0.5], WELL = [0.2, 0.42, 1], EDGE = [0.4, 0.33, 0.7];
const PAL = [[0.16, 0.9, 0.5], [1, 0.46, 0.06], [0.24, 0.5, 1], [1, 0.3, 0.42], [1, 0.8, 0.36], [0.7, 0.5, 1], [0.2, 0.85, 0.85], [1, 0.2, 0.05]], hue = n => (n ? PAL[(n - 1) % PAL.length] : HUE[2]);
const spot = (p, u) => [p.x * U, (u || 0) * U, -p.z * U], put = (p, q) => [(p.x + q[0]) * U, q[1] * U, -(p.z + q[2]) * U];
const top = p => (p.first ? 11.4 : p.parts.reduce((a, q) => Math.max(a, ...R.drawn(q).map(l => Math.max(...l.map(v => v[1])))), 0.5));
/* points along a line an agent wrote, close enough together that the light follows it exactly */
function trace(out, p, l, o) { let s = o.s0 || 0, t = 0, left = 0; const len = l.reduce((a, q, i) => a + (i ? Math.hypot(q[0] - l[i - 1][0], q[1] - l[i - 1][1], q[2] - l[i - 1][2]) : 0), 0) * U || 1e-6; for (let i = 1; i < l.length; i++) { const a = put(p, l[i - 1]), b = put(p, l[i]), d = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]); for (let k = left; k < d; k += o.gap) { const q = k / d; out.push({ x: a[0] + (b[0] - a[0]) * q, y: Math.max(0.004, a[1] + (b[1] - a[1]) * q), z: a[2] + (b[2] - a[2]) * q, born: o.born + (t + k) / len * o.takes, dies: o.dies, w: o.w, c: o.c, s: s + t + k }); } left = d > left ? o.gap - ((d - left) % o.gap) : left - d; t += d; } }
/* the stretches of time in which something was lit, and in which it was dark */
function spans(lit, from, to) { const out = [], L = lit.filter(x => x[0] < to); for (let i = 0; i < L.length; i++) { const a = Math.max(from, L[i][0]), b = i + 1 < L.length ? L[i + 1][0] : to; if (b > a) out.push([a, b, L[i][1]]); } if (!out.length || out[0][0] > from) out.unshift([from, out.length ? out[0][0] : to, false]); return out; }
let kept = null;
function first(DATA) { if (kept) return kept; const T = tower(DATA), k = 1.44 / (T.F1 + 0.2 - BASE); return (kept = T.out.filter((q, i) => i % 3 === 0 && q.dies === FOREVER).map(q => ({ ...q, x: q.x * k, y: (q.y - BASE) * k + 0.01, z: q.z * k, born: -9, w: q.w * 0.8 }))); }
/* the whole city, and `now` for the one that is being written at this moment: [{ x, z, parts, by }]. `seen` is the place
   being looked at: it gets most of the light on the screen, and the rest steps back */
function draw(S, DATA, now, seen) {
  const much = p => (!seen ? 1 : p === seen ? 1.9 : 0.4), F = first(DATA), m0 = 0.55 * much(S.places[0]), out = F.map(q => ({ ...q, w: q.w * m0 })), N = S.events.length, W = R.wells(S), L = R.light(S);
  for (let i = 0; i < 260; i++) { const a = i / 260 * 2 * Math.PI; if (i % 4 < 2) out.push({ x: Math.cos(a) * R.REACH * U * 1.17, y: 0.004, z: Math.sin(a) * R.REACH * U * 1.17, born: -9, dies: FOREVER, w: 0.16, c: EDGE, s: i / 260 * 9.3 }); }
  S.places.forEach((p, id) => { if (p.first) return; const c = hue(p.by), end = p.gone === undefined ? FOREVER : p.gone;
    p.parts.forEach((q, k) => { const col = q.by === p.by ? c : hue(q.by); R.drawn(q).forEach((l, j) => { for (const [a, b, on] of spans(p.lit, q.f, end)) trace(out, p, l, { born: a - 0.6 + (a === q.f ? k * 0.05 : 0), takes: a === q.f ? 0.9 : 0.4, dies: b >= FOREVER ? FOREVER : b + 0.6, w: (on ? 1.05 : 0.17) * much(p), c: on ? col : mix(SHADE, col, 0.12), gap: on ? 0.0115 : 0.02, s0: hash("p" + id + k) + j * 0.13 }); }); }); });
  /* a road runs the way its light runs, away from the well */
  S.roads.forEach((r, i) => { const a = S.places[r.a], b = S.places[r.b], back = (L.away.has(b) ? L.away.get(b) : 99) < (L.away.has(a) ? L.away.get(a) : 99), p = spot(back ? b : a, 0.12), q = spot(back ? a : b, 0.12), end = r.gone === undefined ? FOREVER : r.gone, worn = r.worn === undefined ? end : r.worn, on = L.lit.has(a) || L.lit.has(b), c = mix(hue(r.by), [1, 0.86, 0.6], 0.45), h = hash("r" + i);
    for (let k = 0; k < 2; k++) line(out, p, q, { seed: h + k * 0.31, born: r.born - 0.6, takes: 0.9, dies: worn >= FOREVER ? FOREVER : worn + 0.6, w: (on ? 0.8 : 0.2) * (seen ? 0.6 : 1), c: on ? c : SHADE, wob: 0.022, gap: 0.013, s0: h });
    if (worn < end) { const m = []; line(m, p, q, { seed: h, born: worn, takes: 0.2, dies: end, w: 0.22, c: [0.8, 0.1, 0.06], wob: 0.022, gap: 0.014 }); m.forEach((x, k) => { if (k % 9 < 4) out.push(x); }); } });
  W.forEach(w => { const near = S.places.filter(p => R.far(p, w) <= R.FEEL && !p.first), born = w.i ? Math.min(...near.map(p => p.born)) : -9; if (!w.found || !Number.isFinite(born)) return; const c = spot(w); for (let k = 0; k < 3; k++) { const r = (0.5 + k * 0.42) * U * (0.7 + w.gives / 60), y = -0.03 - 0.045 * (2 - k); for (let i = 0; i < 40; i++) { const a = i / 40 * 2 * Math.PI; out.push({ x: c[0] + Math.cos(a) * r, y, z: c[2] + Math.sin(a) * r, born, dies: FOREVER, w: w.by ? 1.1 : 0.5, c: WELL, s: k * 0.2 }); } } if (w.by && !w.by.first) line(out, [c[0], -0.12, c[2]], spot(w.by, 0.3), { seed: hash("w" + w.i), born: w.by.born, w: 1.4, c: WELL, wob: 0.01 }); });
  (now || []).forEach((g, i) => g.parts.forEach((q, k) => R.drawn(q).forEach(l => trace(out, g, l, { born: N - 0.6, takes: 0.4, dies: FOREVER, w: 1.2, c: mix(hue(g.by), [1, 1, 1], 0.3), gap: 0.0115, s0: k * 0.1 }))));
  return out;
}
module.exports = { U, BOX, hue, spot, top, draw };
