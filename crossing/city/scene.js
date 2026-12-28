"use strict";
/* scene.js: turns the city's record into something that can be stood in. The lines are the ones the agents wrote, the roads
   are the ones they made and the wells are where they are. What this adds is a body for each place: code fills the shape its
   lines make with dark glass, narrower wherever the lines draw in, so that one place stands in front of another. Its windows
   are on when light reaches it and off when it doesn't. */
const { FOREVER, hash, mix } = require("../life/deep/world"), R = require("./rules"), P = require("./plan"), B = require("./body");
const LINE = 21, BODY = 10, DOT = 10, ROAD = 12, MAP = 128, KIND = { turn: 1, breathe: 2, rise: 3, sway: 4, swing: 5 }, WARM = [1, 0.72, 0.4], PALE = [0.62, 0.74, 1];
const seg = (o, a, b, c, w, id, born, dies, wide, m) => o.push(a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2], w, id, born, dies, m ? KIND[m.k] || 0 : 0, m ? m.s : 1, m ? m.x : 0, m ? m.z : 0, m ? m.h : 0, wide, 0, 0);
/* the side of a body that faces `a`, at height h: as far out as anything there or above it reaches that way */
function shell(p, near) {
  const pts = p.parts.flatMap(q => R.drawn(q).flat()), high = P.top(p), n = [4, 6, 4, 8][Math.floor(hash("n" + p.name) * 4)], rot = hash("r" + p.name) * 1.57, out = [], step = 0.45, floors = Math.max(1, Math.min(24, Math.round(high * 0.94 / step)));
  for (let k = 0; k < floors; k++) { const h = k * step, over = pts.filter(v => v[1] >= h - 0.05), cap = Math.min(near * 0.4, h < 0.9 ? 1.2 : h < 3 ? 0.95 : 0.78), side = []; for (let i = 0; i < n; i++) { const a = rot + i / n * 6.28319, c = Math.cos(a), s = Math.sin(a); let d = 0; for (const v of over) d = Math.max(d, v[0] * c + v[2] * s); side.push(Math.max(0.2, Math.min(cap, Math.round(d * 0.62 / 0.16) * 0.16))); } if (n > 4) { const m = side.reduce((x, y) => x + y, 0) / n; side.fill(Math.max(0.2, Math.round(m / 0.12) * 0.12)); } out.push(side); }
  return { n, rot, step, floors: out };
}
/* the corners of a floor: where each side meets the next */
function corners(s, side) { const out = []; for (let i = 0; i < s.n; i++) { const j = (i + 1) % s.n, a = s.rot + i / s.n * 6.28319, b = s.rot + j / s.n * 6.28319, d = Math.sin(b - a); out.push([(side[i] * Math.sin(b) - side[j] * Math.sin(a)) / d, (side[j] * Math.cos(a) - side[i] * Math.cos(b)) / d]); } return out; }
function solid(o, p, id, s) {
  const U = P.U, seed = hash("w" + p.name), at = (v, h) => [(p.x + v[0]) * U, h * U, -(p.z + v[1]) * U], put = (v, n, u, h) => o.push(v[0], v[1], v[2], n[0], n[1], n[2], u, h, id, seed), same = (a, b) => a.every((v, i) => v === b[i]); let k = 0;
  while (k < s.floors.length) { let e = k + 1; while (e < s.floors.length && same(s.floors[k], s.floors[e])) e++; const C = corners(s, s.floors[k]), lo = k * s.step, hi = e * s.step; let run = 0;
    for (let i = 0; i < s.n; i++) { const a = C[(i + s.n - 1) % s.n], b = C[i], t = s.rot + i / s.n * 6.28319, n = [Math.cos(t), 0, -Math.sin(t)], w = Math.hypot(a[0] - b[0], a[1] - b[1]), A = at(a, lo), D = at(b, lo), E = at(b, hi), F = at(a, hi); put(A, n, run, lo); put(D, n, run + w, lo); put(E, n, run + w, hi); put(A, n, run, lo); put(E, n, run + w, hi); put(F, n, run, hi); run += Math.ceil(w) + 1; }
    for (let i = 1; i + 1 < s.n; i++) { put(at(C[0], hi), [0, 1, 0], -1, hi); put(at(C[i], hi), [0, 1, 0], -1, hi); put(at(C[i + 1], hi), [0, 1, 0], -1, hi); } k = e; }
}
/* the light that falls on the ground, seen from above */
function ground(S, reach, L, hueOf) { const M = new Float32Array(MAP * MAP * 4), size = reach * P.U * 1.3, add = (x, z, r, c, w) => { const k = MAP / (2 * size), X = (x + size) * k, Z = (z + size) * k, q = r * k, R2 = Math.ceil(q * 2.4); for (let j = Math.max(0, Math.floor(Z) - R2); j <= Math.min(MAP - 1, Z + R2); j++) for (let i = Math.max(0, Math.floor(X) - R2); i <= Math.min(MAP - 1, X + R2); i++) { const d = ((i + 0.5 - X) ** 2 + (j + 0.5 - Z) ** 2) / (q * q), v = w * Math.exp(-d); for (let n = 0; n < 3; n++) M[(j * MAP + i) * 4 + n] += c[n] * v; } };
  S.places.forEach(p => { if (p.gone !== undefined) return; const s = P.spot(p); add(s[0], s[2], p.first ? 0.34 : 0.15, p.first ? WARM : mix(hueOf(p), WARM, 0.55), L.lit.has(p) || p.first ? 0.42 : 0.03); });
  S.roads.forEach(r => { if (r.gone !== undefined || r.worn !== undefined) return; const a = P.spot(S.places[r.a]), b = P.spot(S.places[r.b]), on = L.lit.has(S.places[r.a]) || L.lit.has(S.places[r.b]); if (on) for (let i = 1; i < 8; i++) add(a[0] + (b[0] - a[0]) * i / 8, a[2] + (b[2] - a[2]) * i / 8, 0.06, WARM, 0.14); });
  R.wells(S).forEach(w => { if (w.found) { const s = P.spot(w); add(s[0], s[2], 0.17, [0.12, 0.42, 1], 0.5); } }); return { data: M, size }; }
/* everything that stands still, or moves the same way over and over. `now` is what is being written this moment, and `more`
   the ways a slime mould is trying for somebody who travels */
function build(S, DATA, now, more) {
  P.fit(S); const U = P.U, reach = R.reach(S), L = R.light(S), hue = P.hue, lines = [], bodies = [], dots = [], roads = [], N = S.events.length, up = S.places.filter(p => p.gone === undefined), shells = new Map();
  const put = (p, v) => [(p.x + v[0]) * U, Math.max(0.004, v[1] * U), -(p.z + v[2]) * U], trace = (p, l, c, w, id, born, dies, m, wide) => { const mo = m && { ...m, x: p.x * U, z: -p.z * U, h: (m.h || P.top(p)) * U }; for (let i = 1; i < l.length; i++) seg(lines, put(p, l[i - 1]), put(p, l[i]), c, w, id, born, dies, wide || 0.0042, mo); };
  S.places.forEach((p, id) => {
    if (p.first) { const n = 12; solid(bodies, p, id, { n, rot: 0.13, step: 0.97, floors: [0.62, 0.66, 0.7, 0.74, 0.79, 0.83, 0.85, 0.82, 0.74, 0.6, 0.4].map(r => Array(n).fill(r * 2.35)) }); return; }
    const near = up.reduce((a, q) => (q === p ? a : Math.min(a, R.far(p, q))), 9), s = shell(p, near), c = hue(p.by); shells.set(p, s); solid(bodies, p, id, s);
    p.parts.forEach((q, k) => { const col = q.by === p.by ? c : hue(q.by); R.drawn(q).forEach(l => trace(p, l, col, 1, id, q.f + k * 0.05, p.gone === undefined ? FOREVER : p.gone, q.m)); });
    (p.old || []).forEach(q => R.drawn(q).forEach(l => trace(p, l, hue(q.by), 1, id, q.f, Math.min(q.g, p.gone === undefined ? FOREVER : p.gone)))); });
  (S.works || []).forEach((p, i) => p.parts.forEach(q => R.drawn(q).forEach(l => trace(p, l, mix(hue(q.by), WARM, 0.5), p.done === undefined ? 0.08 : 0.2, S.places.length + i, q.f, FOREVER, p.done === undefined ? null : { k: "breathe", s: 9, h: 12 }, 0.0034))));
  (now || []).forEach(g => g.parts.forEach(q => R.drawn(q).forEach(l => trace({ ...g, parts: g.parts }, l, mix(hue(g.by), [1, 1, 1], 0.35), 1.7, -1, N - 1, FOREVER, null, 0.006))));
  /* the tower the recorded agents left, every point of it */
  P.first(DATA).forEach((q, i) => { if (i % 2 === 0) dots.push(q.x, q.y, q.z, 0.0062, q.c[0], q.c[1], q.c[2], 0.5 * q.w, -9, FOREVER); });
  /* a question that nobody has answered yet is a small light at the edge, where the door is */
  (S.door || []).filter(q => !q.a).slice(-16).forEach((q, k, l) => { const a = -Math.PI / 2 + (k - (l.length - 1) / 2) * 0.05, d = reach * U * 1.17, x = Math.cos(a) * d, z = -Math.sin(a) * d; seg(lines, [x, 0.004, z], [x, 0.1, z], hue(100 + q.by), 0.9, -1, -9, FOREVER, 0.005); });
  S.roads.forEach((r, i) => { const a = S.places[r.a], b = S.places[r.b], back = (L.away.has(b) ? L.away.get(b) : 99) < (L.away.has(a) ? L.away.get(a) : 99), p = P.spot(back ? b : a), q = P.spot(back ? a : b), d = Math.hypot(q[0] - p[0], q[2] - p[2]) || 1, bend = (hash("b" + i) - 0.5) * 0.16 * d, nx = -(q[2] - p[2]) / d, nz = (q[0] - p[0]) / d, K = 8, on = k => { const u = k / K, s = Math.sin(Math.PI * u) * bend; return [p[0] + (q[0] - p[0]) * u + nx * s, p[2] + (q[2] - p[2]) * u + nz * s]; }; for (let k = 0; k < K; k++) { const e = on(k), f = on(k + 1); roads.push(e[0], e[1], f[0], f[1], k / K * d, (k + 1) / K * d, i, hash("s" + i), r.born, r.gone === undefined ? FOREVER : r.gone, r.worn === undefined ? FOREVER : r.worn, 0.017); } });
  for (const q of more || []) dots.push(q.x, q.y * 0.35 + 0.004, q.z, 0.011, q.c[0], q.c[1], q.c[2], 0.55 * q.w, q.born, q.dies);
  return { U, reach, edge: reach * U * 1.17, lines: new Float32Array(lines), bodies: new Float32Array(bodies), roads: new Float32Array(roads), dots: new Float32Array(dots), map: ground(S, reach, L, p => hue(p.by)), wells: R.wells(S).filter(w => w.found).map(w => [...P.spot(w), w.gives]), shells };
}
/* how each place and each road is at one moment: lit, up, in the way or not. `seen` is the one being looked at */
function state(S, f, seen, eye, out, near) {
  const s = seen && !seen.shared ? P.spot(seen) : null, A = out && out.length === 1024 * 4 ? out : new Float32Array(1024 * 4), ramp = (x, a, b) => Math.max(0, Math.min(1, (x - a) / (b - a))), d = s && eye ? [s[0] - eye[0], s[2] - eye[2]] : null, long = d ? Math.hypot(d[0], d[1]) : 0;
  [...S.places, ...(S.works || [])].slice(0, 512).forEach((p, i) => { let on = 0, was = 0, at = -9; for (const [g, v] of p.lit || []) { if (g > f) break; was = on; on = v ? 1 : 0; at = g; } const k = p.first ? 1 : on * ramp(f, at, at + 0.6) + was * (1 - ramp(f, at, at + 0.6)), up = p.first ? 1 : ramp(f, p.born - 0.6, p.born + 0.8) * (p.gone === undefined ? 1 : 1 - ramp(f, p.gone, p.gone + 0.8)); let clear = 1; if (d && p !== seen && !p.shared) { const q = P.spot(p), x = q[0] - eye[0], z = q[2] - eye[2], u = (x * d[0] + z * d[1]) / long, off = Math.abs(x * d[1] - z * d[0]) / long; if (u < long - 0.06) clear = ramp(off, 0.16, 0.42) + (u < -0.1 ? 1 : 0); } A[i * 4] = p.shared ? 1 : k; A[i * 4 + 1] = up * up * (3 - 2 * up); A[i * 4 + 2] = near ? (p === seen ? 0.5 : 0.18) : !seen || p === seen ? 1 : 0.5; const old = A[i * 4 + 3]; A[i * 4 + 3] = out ? old + (Math.max(0.1, Math.min(1, clear)) - old) * 0.12 : Math.max(0.1, Math.min(1, clear)); });
  const L = R.light(S); S.roads.slice(0, 512).forEach((r, i) => { const j = 512 + i; A[j * 4] = L.lit.has(S.places[r.a]) || L.lit.has(S.places[r.b]) ? 1 : 0; A[j * 4 + 1] = 1; A[j * 4 + 2] = !seen ? 1 : 0.6; A[j * 4 + 3] = 1; }); return A;
}
/* the residents, and what is on its way between them. `self` is the one seen from close by, with a day of theirs or none */
function people(S, t, o) {
  const lines = [], dots = [], U = P.U, dot = (p, r, c, w) => dots.push(p[0], p[1], p[2], r, c[0], c[1], c[2], w, -9, FOREVER), roof = r => { const p = r.home !== null && S.places[r.home]; return p && p.gone === undefined ? p : S.places[0]; }, bow = (a, b, u, h) => a.map((v, i) => v + (b[i] - v) * u + (i === 1 ? h * 4 * u * (1 - u) : 0));
  (S.residents || []).forEach(r => { if (o.until !== undefined && r.since > o.until) return; const mine = o.self === r.id || o.near === r.id, c = P.hue(100 + r.id), p = P.over(S, r), open = (o.open && o.open[r.id]) || 0, wake = o.awake === r.id;
    if (!mine && !wake) { const k = 1 + 0.12 * Math.sin(t * 1.3 + r.id * 2); dot(p, 0.016, mix(c, [1, 1, 1], 0.55), 2.6 * k * o.dim); dot(p, 0.062, c, 0.32 * k * o.dim); return; }
    const b = B.body(S, r), at = v => [p[0] + v[0] * P.SIZE, Math.max(0.01, p[1] + v[1] * P.SIZE), p[2] + v[2] * P.SIZE], last = Math.max(0, ...b.loops.map(l => l.day)), n = 30;
    b.loops.forEach(l => { const on = o.day === undefined ? (l.day === last ? 1.1 : 0.55) : l.day === o.day ? 1.5 : 0.22, col = l.called ? mix(c, [1, 1, 1], 0.6) : mix(c, [1, 1, 1], l.day === o.day ? 0.35 : 0.05); let e = at(B.at(b, l, 0.004, open, t)); for (let i = 1; i <= n; i++) { const f = at(B.at(b, l, 0.004 + 0.992 * i / n, open, t)); seg(lines, e, f, col, on * Math.sqrt(Math.sin(Math.PI * (i - 0.5) / n)), -1, -9, FOREVER, mine && o.self === undefined ? 0.003 : 0.0019); e = f; } });
    { let e = at(B.knot(b, 0, t)); for (let i = 1; i <= 90; i++) { const f = at(B.knot(b, i / 90, t)); seg(lines, e, f, [1, 0.8, 0.5], 1, -1, -9, FOREVER, 0.0017); e = f; } } dot(p, 0.05, [1, 0.8, 0.55], 0.16);
    if (o.self === r.id) P.purseOf(S, r.id, 28).forEach(([old, i, m]) => dot(at(B.coin(i, m, t)), old ? 0.0052 : 0.007, old ? [0.75, 0.74, 0.9] : [1, 0.72, 0.24], old ? 1.3 : 3)); });
  if (!o.self && o.self !== 0) { /* a letter nobody has read yet goes over the roofs as a small light, in the colour of whoever wrote it */
    (S.residents || []).forEach(r => r.mail.slice(-3).forEach((m, k) => { const a = roof(S.residents[m.from]), b = roof(r); if (a === b) return; const h = hash("m" + r.id + m.from + m.day + k), A = P.spot(a, P.top(a) + 0.4), Z = P.spot(b, P.top(b) + 0.4); for (let j = 0; j < 5; j++) { const u = (t * 0.05 + h) % 1 - j * 0.012; if (u > 0) dot(bow(A, Z, u, 0.2), 0.0085 - j * 0.001, mix(P.hue(100 + m.from), [1, 1, 1], 0.3), (1.6 - j * 0.3) * o.dim * Math.min(1, 8 * u * (1 - u))); } }));
    (S.door || []).filter(q => q.a && !q.told).slice(-12).forEach(q => { const b = roof(S.residents[q.by]), A = [0, 0.05, R.reach(S) * U * 1.17], Z = P.spot(b, P.top(b) + 0.4); for (let j = 0; j < 26; j++) { const u = (j + (t * 1.4) % 1) / 26; dot(bow(A, Z, u, 0.34), 0.006, [1, 0.82, 0.52], 1.1 * o.dim); } }); }
  (o.lamps || []).forEach(l => { dot(l.p, 0.02, mix(l.c, [1, 1, 1], 0.5), 3 * l.a); dot(l.p, 0.09, l.c, 0.45 * l.a); }); return { lines: new Float32Array(lines), dots: new Float32Array(dots) };
}
module.exports = { build, state, people, shell, LINE, BODY, DOTS: DOT, ROAD, MAP };
