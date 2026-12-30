"use strict";
/* plan.js: where things are: a place, its top, the one who lives over it, and the colour of whoever made it (scene.js draws them) */
const { FOREVER, HUE, tower, BASE } = require("../life/deep/world"), R = require("./rules");
/* one step in the space of the picture. It gets smaller as the edge moves out, so the whole city always fits */
let U = 0.13; const fit = S => { U = 1.95 / (R.reach(S) + 3); };
const BOX = { min: [-2.05, -0.24, -2.05], size: [4.1, 1.9, 4.1] };
const PAL = [[0.16, 0.9, 0.5], [1, 0.46, 0.06], [0.24, 0.5, 1], [1, 0.3, 0.42], [1, 0.8, 0.36], [0.7, 0.5, 1], [0.2, 0.85, 0.85], [1, 0.2, 0.05]], HOMES = [[1, 0.55, 0.12], [0.16, 0.8, 0.95], [0.95, 0.28, 0.62], [0.55, 0.95, 0.3], [0.62, 0.45, 1], [1, 0.82, 0.3], [0.3, 0.95, 0.7], [1, 0.36, 0.2], [0.8, 0.88, 1]], hue0 = n => (n ? PAL[(n - 1) % PAL.length] : HUE[2]);
const spot = (p, u) => [p.x * U, (u || 0) * U, -p.z * U], put = (p, q) => [(p.x + q[0]) * U, q[1] * U, -(p.z + q[2]) * U];
/* asked for many times in every picture, so it is worked out once and kept for as long as the same lines stand there */
const tops = new WeakMap(), top = p => { if (p.first) return 11.08; const k = tops.get(p), l = p.parts; if (k && k.l.length === l.length && l.every((q, i) => q === k.l[i])) return k.t; const t = l.reduce((a, q) => Math.max(a, ...R.drawn(q).map(m => Math.max(...m.map(v => v[1])))), 0.5); tops.set(p, { l: l.slice(), t }); return t; };
let kept = null, keptU = 0;
function first(DATA) { if (kept && keptU === U) return kept; keptU = U; const T = tower(DATA), k = 1.44 * U / 0.13 / (T.F1 + 0.2 - BASE); return (kept = T.out.filter((q, i) => i % 3 === 0 && q.dies === FOREVER).map(q => ({ ...q, x: q.x * k, y: (q.y - BASE) * k + 0.01, z: q.z * k, born: -9, w: q.w * 0.8 }))); }
/* where a resident floats: over its own roof, or by the first tower until it has one */
const SIZE = 0.23, over = (S, r) => { const p = r.home !== null && S.places[r.home], q = p && p.gone === undefined ? p : S.places[0], c = spot(q); return q.first ? [0.5 * Math.cos(r.id * 2.4), 0.5, 0.5 * Math.sin(r.id * 2.4)] : [c[0], Math.min(1.3, top(q) * U + 0.17), c[2]]; };
/* a purse as a ring of lights, `most` of them at the most, with the ones for coins that a job made spread evenly among the old */
const purseOf = (S, k, most) => { const l = (S.coin && S.coin.purse[k]) || [], n = l.reduce((a, x) => a + x[1], 0), c = Math.min(n, most), m = Math.ceil(c * l.reduce((a, x) => a + (x[0] ? x[1] : 0), 0) / (n || 1)), o = []; for (let i = 0; i < c; i++) o.push([Math.floor((i + 1) * m / c) === Math.floor(i * m / c), i, c]); return o; };
const hue = n => (n >= 100 ? HOMES[(n - 100) % HOMES.length] : hue0(n));
module.exports = { over, SIZE, purseOf, first, fit, get U() { return U; }, BOX, hue, spot, top };
