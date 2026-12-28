"use strict";
/* world.js: turns the record into places in space. Nothing here is drawn; it only says where each recorded thing is.

   Up is time, counted in handovers. A life is a light that climbs six handovers and ends. A place an agent made is a
   root that starts where it was made and climbs to the last life that leaned on it. Each of the 32 words is a string
   at the rim, dark until some life first read it right. An arc is one part of one answer: it reaches its string if
   the part was right, and stops short and dies if it was wrong. Colour is the generation that left the thing.

   Every point is {x y z, born, dies, weight, colour, s}, where s is how far along its own thread it lies. "born" and "dies" are moments in the record, so moving the
   moment back and forth is all it takes to replay it. How the points wander between two ends is art. */
const HUE = [[1, 0.17, 0.035], [1, 0.46, 0.06], [1, 0.8, 0.36], [0.2, 0.82, 0.8], [0.2, 0.42, 1], [0.8, 0.72, 1]];
const LEFT = [1, 0.3, 0.42], RIGHT = [0.16, 0.9, 0.62], SIGNED = [1, 0.86, 0.6], WRONG = [0.75, 0.02, 0.03], FOREVER = 1e6;
const hash = s => { let h = 2166136261; for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 16777619); h ^= h >>> 15; h = Math.imul(h, 2246822519); h ^= h >>> 13; return (h >>> 0) / 4294967296; };
const mix = (a, b, t) => a.map((v, i) => v + (b[i] - v) * t), smooth = t => { t = Math.max(0, Math.min(1, t)); return t * t * (3 - 2 * t); };
const STEP = 0.56, BASE = -2.3, TOP = BASE + STEP * 5;                       // one generation is STEP tall
const BOX = { min: [-1.5, -2.45, -1.5], size: [3, 4.9, 3] };

/* a wandering line of points from a to b, bowed by `bow` */
function line(out, a, b, o) {
  const d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], len = Math.hypot(...d) || 1e-6, n = Math.max(2, Math.round(len / (o.gap || 0.018))), s = o.seed * 50, reach = o.reach || 1, wob = o.wob === undefined ? 0.05 : o.wob;
  for (let i = 0; i <= n; i++) {
    const t = i / n; if (t > reach) break;
    const e = Math.sin(Math.PI * t), w = k => (Math.sin(t * 6.1 + s + k * 2.1) * 0.6 + Math.sin(t * 13.7 + s * 1.7 + k * 4.4) * 0.4) * wob * e;
    out.push({ x: a[0] + d[0] * t + w(0), y: a[1] + d[1] * t + w(1) + (o.bow || 0) * e, z: a[2] + d[2] * t + w(2), born: o.born + t * (o.takes || 0.8), dies: o.dies === undefined ? FOREVER : o.dies, w: o.w, c: o.c, s: (o.s0 || 0) + len * t });
  }
}

function tower(DATA) {
  const F = [], out = [], W = DATA.words.map(x => x[0]), TURN = 0.34;
  for (const e of DATA.kept) F.push({ ...e, at: "kept" });
  for (const e of DATA.six) F.push({ ...e, at: "six" });
  for (const e of DATA.split) F.push({ ...e, at: e.life });
  const twist = y => (y - BASE) * TURN, rim = y => 0.78 + 0.26 * smooth((y - BASE) / (TOP - BASE)) ** 1.5;
  const at = (r, a, y) => [Math.cos(a + twist(y)) * r, y, Math.sin(a + twist(y)) * r];
  const string = (i, y) => at(rim(y), i / 32 * 2 * Math.PI, y);
  const seat = (g, b, y) => at(0.5 - 0.1 * ((y - BASE) / STEP - g), g * 1.9 + (b ? Math.PI : 0) + ((y - BASE) / STEP - g) * 1.1, y);
  const place = new Map(), done = {}, seen = {}, lights = [], held = {}, moments = [];
  const placeAt = (p, y) => at(0.1 + 0.27 * Math.sqrt((p.i % 16 + 0.5) / 16), p.i * 2.39996 + 0.6 + Math.sin(y * 3 + p.i) * 0.22, y);
  // the fork: two paths that leave the axis, bow apart, and come back to one point
  const F0 = TOP + 0.34, F1 = F0 + 1.42, apart = t => Math.sin(Math.PI * Math.min(1, t)) ** 0.8 * 0.72;
  const arm = (side, t) => [side * apart(t), F0 + (F1 - F0) * t, 0.1 * Math.sin(t * 5 + side)];

  F.forEach((e, f) => {
    if (e.at === "kept" || e.at === "six") {
      const g = e.gen - 1, six = e.at === "six", b = e.life.endsWith("-b"), n = done[e.life] = (done[e.life] || 0) + (e.k === "answer" ? 1 : 0);
      const y = six ? TOP + 0.03 + 0.1 * n + (e.k === "end" ? 0.12 : 0) : BASE + STEP * (g + Math.min(0.97, (n + (e.k === "answer" ? 0 : 0.12)) / 6.2)), c = HUE[six ? 5 : g], me = six ? [0, y, 0] : seat(g, b, y);
      const last = seen[e.life]; seen[e.life] = me;
      if (last) line(out, last, me, { seed: hash(e.life + f), born: f - 0.7, takes: 0.7, w: 1.5, c, wob: 0.012 });
      lights.push({ f, life: e.life, p: me, c, on: e.k !== "end" });
      if (e.k === "answer") {
        for (const w of e.held) {
          const i = W.indexOf(w), to = string(i, y + 0.05), first = held[w] === undefined;
          line(out, me, to, { seed: hash(w + f), born: f, w: 0.62, c, bow: 0.05, wob: 0.035 });
          if (first) held[w] = { f, y: to[1], c, n: 0, i, last: to[1] };
          held[w].n++;
        }
        for (const w of e.broke) line(out, me, string(W.indexOf(w), y + 0.03), { seed: hash(w + f + "x"), born: f, dies: f + 5, w: 0.8, c: WRONG, reach: 0.82, bow: -0.05, wob: 0.09 });
        for (const r of e.rests) { const p = place.get(r); if (!p) continue; const from = placeAt(p, y - 0.07); climb(p, y - 0.07, f, 0.4 + 0.28 * e.right.length); line(out, from, me, { seed: hash(r + f), born: f - 0.6, takes: 0.5, w: 0.25 + 0.1 * e.right.length, c: mix(p.c, c, 0.25), bow: 0.03, wob: 0.03 }); p.flow += e.right.length; }
      }
      if (e.k === "leave") {
        let p = place.get(e.place); if (!p) place.set(e.place, p = { name: e.place, i: place.size, c, y, f, flow: 0, by: e.life, born: e.life, texts: [] });
        p.texts.push({ f, by: e.life, text: e.text }); climb(p, y, f, 0.55); line(out, me, placeAt(p, y), { seed: hash(e.place + f + "l"), born: f, w: 0.55, c, bow: 0.02, wob: 0.025 });
      }
      moments.push({ y, p: me, c });
    } else {
      const side = e.at === "six-left" ? -1 : 1, c = side < 0 ? LEFT : RIGHT, n = done[e.life] = (done[e.life] || 0) + (e.k === "answer" ? 1 : 0), talk = e.k === "say" || e.k === "settle" ? 1 : 0;
      const said = done["t" + e.life] = (done["t" + e.life] || 0) + talk, t = e.k === "end" || e.k === "leave" ? 0.985 : talk ? 0.74 + 0.08 * said : 0.04 + n * 0.125, me = arm(side, t), from = seen[e.life] || [0, F0 - 0.08, 0];
      const m = 6, t0 = seen["t" + e.life] || 0; for (let k = 0; k < m; k++) line(out, arm(side, t0 + (t - t0) * k / m), arm(side, t0 + (t - t0) * (k + 1) / m), { seed: hash(e.life + f + k), born: f - 0.7 + k * 0.1, takes: 0.1, w: 2.4, c, wob: 0.006, s0: 1.6 * (t0 + (t - t0) * k / m) });
      seen["t" + e.life] = t; seen[e.life] = me; lights.push({ f, life: e.life, p: me, c, on: e.k !== "end" });
      const far = (i, r) => { const a = i / 32 * 2 * Math.PI, q = [me[0] + Math.cos(a) * r * 0.62, me[1] + 0.1 + 0.05 * Math.sin(i), me[2] + Math.sin(a) * r * 0.62]; return q; };
      if (e.k === "answer") {
        for (const w of e.held) { const i = W.indexOf(w); line(out, me, far(i, 0.8), { seed: hash(w + f), born: f, w: 0.9, c, bow: 0.05, wob: 0.03 }); const s = held[w]; if (s) line(out, string(i, F0 - 0.12), far(i, 0.8), { seed: hash(w + "up" + e.life), born: f, w: 0.75, c, wob: 0.05 }); }
        for (const w of e.broke) line(out, me, far(W.indexOf(w), 0.8), { seed: hash(w + f), born: f, dies: f + 7, w: 0.9, c: WRONG, reach: 0.72, wob: 0.09 });
      }
      if (talk) line(out, me, arm(-side, 0.74 + 0.08 * (done["t" + (side < 0 ? "six-right" : "six-left")] || 0)), { seed: hash("say" + f), born: f, w: 1.2, c: mix(c, SIGNED, e.k === "settle" ? 0.8 : 0.3), bow: 0.05 * (said % 2 ? 1 : -1), wob: 0.02 });
      if (e.k === "settle" && e.both) for (let k = 0; k < 9; k++) { const a = k / 9 * 2 * Math.PI; line(out, [0, F1, 0], [Math.cos(a) * 0.3, F1 + 0.16, Math.sin(a) * 0.3], { seed: k / 9, born: f, w: 2, c: SIGNED, bow: 0.08, wob: 0.01 }); }
      moments.push({ y: me[1], p: talk ? [0, me[1], 0] : me, c });
    }
  });
  function climb(p, y, f, w) { if (y <= p.y + 0.004 && p.f !== f) return; const m = Math.max(1, Math.round((y - p.y) / 0.09)); for (let k = 0; k < m; k++) line(out, placeAt(p, p.y + (y - p.y) * k / m), placeAt(p, p.y + (y - p.y) * (k + 1) / m), { seed: hash(p.name + f + k), born: f - 0.5 + 0.5 * k / m, takes: 0.1, w: 0.5 + w + Math.min(1.6, p.flow / 40), c: p.c, wob: 0.012, gap: 0.013, s0: p.y + (y - p.y) * k / m + p.i * 0.37 }); p.y = Math.max(y, p.y); p.last = f; }
  // a word's string: dark until its first right reading, lit from there up, in the colour of whoever read it first
  const end = F.length;
  for (const w of W) { const h = held[w]; if (!h) continue; const top = F0 - 0.12, m = Math.max(1, Math.ceil((top - h.y) / 0.08)); for (let k = 0; k < m; k++) { const y0 = h.y + (top - h.y) * k / m, y1 = h.y + (top - h.y) * (k + 1) / m, when = Math.max(h.f, moments.findIndex(q => q.y >= y0)); line(out, string(h.i, y0), string(h.i, y1), { seed: hash(w + k), born: when < 0 ? end : when, takes: 0.2, w: 0.55 + Math.min(0.5, h.n * 0.06), c: h.c, wob: 0.008, s0: y0 + h.i * 0.29 }); } }
  return { F, out, lights, places: [...place.values()], placeAt, moments, held, string, F0, F1, words: W };
}

/* six lives that each woke to bare ground: the same six handovers, and nothing between them */
function bare(DATA) {
  const out = [], lives = [...new Set(DATA.bare.map(e => e.life))], W = DATA.words.map(x => x[0]);
  lives.forEach((l, k) => {
    const a = k / 6 * 2 * Math.PI + 0.5, X = Math.cos(a) * 0.92, Z = Math.sin(a) * 0.92, y0 = -1.0, c = HUE[0]; let last = [X, y0, Z];
    DATA.bare.filter(e => e.life === l).forEach((e, n) => {
      const y = y0 + STEP * (n + 1) / 6.2, me = [X + 0.05 * Math.cos(n), y, Z + 0.05 * Math.sin(n)]; line(out, last, me, { seed: hash(l + n), born: n, w: 1.3, c, wob: 0.01 }); last = me;
      const reach = (w, held) => { const i = W.indexOf(w), b = i / 32 * 2 * Math.PI, to = [X + Math.cos(b) * 0.36, y + 0.03, Z + Math.sin(b) * 0.36]; line(out, me, to, { seed: hash(l + w + n), born: n, dies: held ? FOREVER : n + 3, w: held ? 0.9 : 0.5, c: held ? c : WRONG, reach: held ? 1 : 0.7, wob: 0.04 }); };
      e.held.forEach(w => reach(w, true)); e.broke.forEach(w => reach(w, false));
    });
  });
  return { out };
}

/* the fourteen districts: a floor for every job checked and paid, a thread where work crossed from one to the next */
function city(DATA) {
  const out = [], pos = {}, Y = -1.1, spires = [];
  DATA.districts.forEach((d, i) => { pos[d.name] = [d.x * 1.38, Y, -d.y * 1.5]; });
  DATA.districts.forEach((d, i) => {
    const p = pos[d.name];
    if (!d.open) { for (let k = 0; k < 96; k++) { const a = k / 96 * 2 * Math.PI; if (k % 8 < 4) out.push({ x: p[0] + Math.cos(a) * 0.16, y: Y, z: p[2] + Math.sin(a) * 0.16, born: 0, dies: FOREVER, w: 0.42, c: [0.3, 0.24, 0.52] }); } spires.push({ d, top: [p[0], Y + 0.1, p[2]], base: p }); return; }
    const c = HUE[1 + i % 4], h = 0.3 * d.paid, ring = (y, r, w, born, col) => { const m = Math.round(r * 520); for (let k = 0; k < m; k++) { const a = k / m * 2 * Math.PI; out.push({ x: p[0] + Math.cos(a) * r, y, z: p[2] + Math.sin(a) * r, born, dies: FOREVER, w, c: col, s: k / m * 0.62 }); } };
    const side = t => 0.055 + 0.15 * (1 - t) ** 1.6;                          // a tower that narrows as it climbs
    for (let s = 0; s < 9; s++) for (let k = 0; k < 8; k++) { const q = t => { const a = s / 9 * 2 * Math.PI + t * 1.1; return [p[0] + Math.cos(a) * side(t), Y + (h + 0.12) * t, p[2] + Math.sin(a) * side(t)]; }; line(out, q(k / 8), q((k + 1) / 8), { seed: hash(d.name + s + k), born: 0.2 + k * 0.35, takes: 0.3, w: 0.42, c, wob: 0.004, gap: 0.014, s0: (h + 0.12) * k / 8 }); }
    ring(Y, 0.235, 0.5, 0, c);
    for (let n = 1; n <= d.paid; n++) ring(Y + 0.3 * n - 0.04, side((0.3 * n - 0.04) / (h + 0.12)) + 0.03, 1.5, 0.6 + n * 0.7, mix(c, [1, 1, 1], 0.3));
    spires.push({ d, top: [p[0], Y + h + 0.2, p[2]], base: p });
    (d.to || []).forEach(([to, f]) => { for (let s = 0; s < 1 + f; s++) line(out, p, pos[to], { seed: hash(d.name + to + s), born: 1.5, takes: 3, w: 0.8, c: mix(c, SIGNED, 0.3), wob: 0.13, bow: 0.02 }); });
  });
  return { out, spires };
}
module.exports = { line, FOREVER, tower, bare, city, hash, HUE, LEFT, RIGHT, SIGNED, BOX, STEP, BASE, TOP, smooth, mix };
