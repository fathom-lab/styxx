"use strict";
/* myco.js: draws the city as threads. It is given what the ledger says at one moment and draws that, and nothing else.

   A ray at the rim is a word of the language: dark until some handover proved it, gold once it held, red where it
   broke. A knot inside is a place an agent made in the ground; it swells with every part read right by somebody who
   said they relied on it. A thread runs from a place to each word it gives a meaning for, and from a life to each
   place it wrote. The pulse in the middle is the voice. */
const INK = [212, 206, 188], GOLD = [214, 172, 62], SILVER = [138, 155, 181], RED = [196, 58, 58], BG = [10, 12, 18];
const rgba = (c, a) => "rgba(" + c[0] + "," + c[1] + "," + c[2] + "," + a + ")";
const hash = s => { let h = 2166136261; for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 16777619); h ^= h >>> 15; h = Math.imul(h, 2246822519); h ^= h >>> 13; return (h >>> 0) / 4294967296; };
const noise = (x, s) => Math.sin(x * 2.1 + s * 40) * 0.5 + Math.sin(x * 4.7 + s * 91) * 0.3 + Math.sin(x * 9.3 + s * 17) * 0.2;

/* One thread: a few strands that wander between two points and come together at both ends. */
function thread(ctx, a, b, o) {
  const dx = b.x - a.x, dy = b.y - a.y, len = Math.hypot(dx, dy) || 1, nx = -dy / len, ny = dx / len, n = Math.max(6, Math.min(40, Math.round(len / 5))), grow = o.grow === undefined ? 1 : o.grow;
  ctx.lineCap = "round";
  for (let k = 0; k < (o.strands || 1); k++) {
    const s = o.seed + k * 0.37, bend = (hash("b" + s) - 0.5) * len * 0.34;
    ctx.beginPath();
    let px = a.x, py = a.y;
    for (let i = 0; i <= n * grow; i++) {
      const p = i / n, env = Math.sin(Math.PI * p), off = env * (bend + noise(p * 3 + s, s) * Math.min(16, len * 0.1) + Math.sin((o.t || 0) * 0.7 + p * 5 + s * 9) * Math.min(1.6, len * 0.012));
      const x = a.x + dx * p + nx * off, y = a.y + dy * p + ny * off;
      if (i) ctx.quadraticCurveTo(px, py, (px + x) / 2, (py + y) / 2); else ctx.moveTo(x, y);
      px = x; py = y;
    }
    ctx.lineTo(px, py);
    ctx.strokeStyle = rgba(o.color || INK, o.alpha * (k ? 0.55 : 1)); ctx.lineWidth = Math.max(0.35, o.width * (k ? 0.45 : 1)); ctx.stroke();
  }
  if (o.pulse !== undefined) { const p = o.pulse % 1, s = o.seed, bend = (hash("b" + s) - 0.5) * len * 0.34, env = Math.sin(Math.PI * p), off = env * (bend + noise(p * 3 + s, s) * Math.min(16, len * 0.1)); glow(ctx, a.x + dx * p + nx * off, a.y + dy * p + ny * off, 7, o.color || INK, 0.9); }
}
function glow(ctx, x, y, r, c, a) { const g = ctx.createRadialGradient(x, y, 0, x, y, r); g.addColorStop(0, rgba(c, a)); g.addColorStop(0.35, rgba(c, a * 0.35)); g.addColorStop(1, rgba(c, 0)); ctx.fillStyle = g; ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.fill(); }

/* Where things are. Places are set down in the order they were made, each turned by the golden angle from the last. */
const spot = (i, D) => { const a = i * 2.39996 + 0.6, r = D.R * 0.17 + D.R * 0.4 * Math.sqrt((i + 0.6) / 15); return { x: D.x + Math.cos(a) * r, y: D.y + Math.sin(a) * r }; };
const seat = (i, n, D) => { const a = -Math.PI / 2 + (i + 0.5) * 2 * Math.PI / n; return { x: D.x + Math.cos(a) * D.R * 0.7, y: D.y + Math.sin(a) * D.R * 0.7 }; };
const ray = (i, n, D) => { const a = -Math.PI / 2 + (i + 0.5) * 2 * Math.PI / n; return { a, x: D.x + Math.cos(a) * D.R * 0.86, y: D.y + Math.sin(a) * D.R * 0.86 }; };

/* S = {words: [{w, held, broke, given}], places: [{name, i, flow, touched, words: [w]}], lives: [{name, wrote: [place], now, ended}],
        rests: [place], heard: [w], hot: 0..1, picked} */
function disc(ctx, D, S, t, small) {
  const at = {}, W = {}, n = S.words.length, big = small ? 0.62 : 1;
  S.places.forEach(p => { at[p.name] = spot(p.i, D); });
  S.words.forEach((w, i) => { W[w.w] = { ...w, ...ray(i, n, D) }; });
  const mid = { x: D.x, y: D.y };
  ctx.globalCompositeOperation = "lighter";
  glow(ctx, D.x, D.y, D.R * 0.95, [40, 52, 84], 0.34);
  // the rim
  for (const w of Object.values(W)) {
    const on = w.held > 0, c = w.broke && !on ? RED : on ? GOLD : SILVER, a = on ? 0.95 : w.broke ? 0.8 : w.given ? 0.42 : 0.2, hot = (S.heard || []).includes(w.w), l = D.R * (0.05 + (on ? 0.05 : 0) + (hot ? 0.018 * Math.sin(t * 6) : 0));
    ctx.strokeStyle = rgba(hot ? INK : c, hot ? 1 : a); ctx.lineWidth = (on || hot ? 2 : 1.1) * big;
    ctx.beginPath(); ctx.moveTo(w.x, w.y); ctx.lineTo(w.x + Math.cos(w.a) * l, w.y + Math.sin(w.a) * l); ctx.stroke();
    if (on || hot) glow(ctx, w.x, w.y, 8 * big, hot ? INK : c, hot ? 0.8 : 0.45);
    if (!small) {
      ctx.save(); ctx.translate(D.x + Math.cos(w.a) * D.R * 0.99, D.y + Math.sin(w.a) * D.R * 0.99);
      const flip = Math.cos(w.a) < 0; ctx.rotate(flip ? w.a + Math.PI : w.a); ctx.textAlign = flip ? "right" : "left"; ctx.textBaseline = "middle";
      ctx.font = (hot ? "600 " : "400 ") + D.font + "px 'IBM Plex Mono', ui-monospace, Menlo, monospace"; ctx.fillStyle = rgba(hot ? INK : on ? GOLD : w.broke ? RED : SILVER, hot ? 1 : on ? 0.95 : w.broke ? 0.9 : 0.55); ctx.fillText(w.w, 0, 0); ctx.restore();
    }
  }
  // threads
  S.places.forEach(p => {
    const a = at[p.name], f = Math.min(1, p.flow / 60);
    thread(ctx, mid, a, { seed: hash(p.name), width: (0.7 + f * 3.4) * big, alpha: 0.26 + f * 0.4, strands: 2 + Math.round(f * 3), t, color: f > 0.05 ? GOLD : INK });
    const near = S.places.filter(q => q.i < p.i).sort((x, y) => Math.hypot(at[x.name].x - a.x, at[x.name].y - a.y) - Math.hypot(at[y.name].x - a.x, at[y.name].y - a.y)).slice(0, 2);
    near.forEach(q => thread(ctx, at[q.name], a, { seed: hash(p.name + q.name), width: 0.8 * big, alpha: 0.3, strands: 2, t }));
    p.words.forEach(w => { if (W[w]) { const x = W[w], on = x.held > 0; thread(ctx, a, x, { seed: hash(p.name + w), width: (on ? 1.3 : 0.7) * big, alpha: on ? 0.5 : 0.26, strands: on ? 2 : 1, t, color: x.broke && !on ? RED : on ? GOLD : SILVER, pulse: (S.rests || []).includes(p.name) && (S.heard || []).includes(w) ? t * 0.8 : undefined }); } });
  });
  // lives
  const m = S.lives.length ? Math.max(10, S.lives.length) : 10;
  S.lives.forEach((l, i) => {
    const a = seat(i, m, D);
    l.wrote.forEach(p => { if (at[p]) thread(ctx, a, at[p], { seed: hash(l.name + p), width: (l.now ? 1.1 : 0.55) * big, alpha: l.now ? 0.6 : 0.2, t, color: l.now ? INK : SILVER, strands: l.now ? 2 : 1 }); });
    if (l.now) { (S.rests || []).forEach(p => { if (at[p]) thread(ctx, at[p], a, { seed: hash(p + l.name + "r"), width: 1.2, alpha: 0.6, t, color: INK, pulse: t * 0.9 + hash(p) }); }); glow(ctx, a.x, a.y, 24 * big, INK, 0.75); glow(ctx, a.x, a.y, 9 * big, [255, 255, 255], 0.95); }
    else { ctx.strokeStyle = rgba(SILVER, 0.6); ctx.lineWidth = 1; ctx.beginPath(); ctx.arc(a.x, a.y, 3 * big, 0, 7); ctx.stroke(); }
  });
  // places
  S.places.forEach(p => { const a = at[p.name], r = (2.6 + Math.sqrt(p.flow) * 0.75) * big; glow(ctx, a.x, a.y, r * 3.4, p.flow ? GOLD : INK, p.touched ? 0.9 : 0.4); ctx.fillStyle = rgba(p.flow ? [240, 214, 140] : INK, 0.95); ctx.beginPath(); ctx.arc(a.x, a.y, r * 0.55 + 0.8, 0, 7); ctx.fill(); if (S.picked === p.name) { ctx.strokeStyle = rgba(INK, 0.95); ctx.lineWidth = 1.2; ctx.beginPath(); ctx.arc(a.x, a.y, r + 6, 0, 7); ctx.stroke(); } });
  // the voice
  for (let k = 0; k < 3; k++) { const p = (t * 0.35 + k / 3) % 1; ctx.strokeStyle = rgba(INK, (1 - p) * (0.2 + 0.5 * (S.hot || 0))); ctx.lineWidth = 1; ctx.beginPath(); for (let i = 0; i <= 40; i++) { const a = i / 40 * Math.PI * 2, r = D.R * 0.13 * (0.2 + p) * (1 + 0.09 * noise(a * 1.5 + t * 0.6, k + 0.2)); const x = D.x + Math.cos(a) * r, y = D.y + Math.sin(a) * r; if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y); } ctx.stroke(); }
  glow(ctx, D.x, D.y, 12 * big, INK, 0.8);
  ctx.globalCompositeOperation = "source-over";
  return at;
}
/* Names beside the places that matter most just now, where there is room for them. */
function names(ctx, D, S, at, most) {
  const used = [], size = Math.max(11, D.font + 1), show = S.places.slice().sort((a, b) => (b.name === S.picked) - (a.name === S.picked) || b.touched - a.touched || b.flow - a.flow || b.i - a.i).slice(0, most);
  ctx.font = "500 " + size + "px 'IBM Plex Mono', ui-monospace, Menlo, monospace"; ctx.textBaseline = "middle"; ctx.textAlign = "center";
  for (const p of show) {
    const w = ctx.measureText(p.name).width + 8, a = at[p.name], box = [15, -15, 28, -28].map(d => ({ x: a.x - w / 2, y: a.y + d - size / 2 - 1, w, h: size + 3 })).find(b => !used.some(u => b.x < u.x + u.w && b.x + b.w > u.x && b.y < u.y + u.h && b.y + b.h > u.y));
    if (!box) continue;
    used.push(box); ctx.fillStyle = rgba(BG, 0.72); ctx.fillRect(box.x, box.y, box.w, box.h); ctx.fillStyle = rgba(INK, p.touched || p.name === S.picked ? 1 : 0.82); ctx.fillText(p.name, box.x + w / 2, box.y + box.h / 2 + 0.5);
  }
}
function clear(ctx, w, h, t) { ctx.fillStyle = rgba(BG, 1); ctx.fillRect(0, 0, w, h); for (let i = 0; i < 70; i++) { const x = hash("x" + i) * w, y = hash("y" + i) * h; ctx.fillStyle = rgba(SILVER, 0.05 + 0.13 * Math.abs(Math.sin(t * 0.3 + i))); ctx.fillRect(x, y, 1.2, 1.2); } }

/* The whole picture. One disc, or two and what passes between them once a life has been copied. */
function draw(ctx, w, h, S, t) {
  clear(ctx, w, h, t);
  if (!S.pair) { const font = w < 520 ? 10 : 12, R = Math.min(w / 2 - font * 4.7, h / 2 - font * 4.7), D = { x: w / 2, y: h / 2, R, font }, at = disc(ctx, D, S, t); names(ctx, D, S, at, w < 520 ? 7 : 14); return { D, at }; }
  const R = Math.min(w / 4 - 8, h / 2 - 40) * 1.04, A = { x: w * 0.25, y: h / 2, R, font: 9 }, B = { x: w * 0.75, y: h / 2, R, font: 9 };
  disc(ctx, A, S.pair[0], t, true); disc(ctx, B, S.pair[1], t, true);
  ctx.globalCompositeOperation = "lighter";
  const a = { x: A.x, y: A.y }, b = { x: B.x, y: B.y };
  if (S.talk) for (let i = 0; i < Math.min(4, S.talk + 1); i++) thread(ctx, a, b, { seed: 0.13 * i + 0.4, width: S.settled ? 2.2 : 1, alpha: S.settled ? 0.75 : 0.45, strands: S.settled ? 3 : 1, t, color: S.settled ? GOLD : INK, pulse: t * 0.5 + i * 0.3 });
  ctx.globalCompositeOperation = "source-over"; ctx.textAlign = "center"; ctx.fillStyle = rgba(INK, 0.9); ctx.font = "500 13px 'IBM Plex Mono', ui-monospace, monospace";
  ctx.fillText("six-left", A.x, A.y + R + 18); ctx.fillText("six-right", B.x, B.y + R + 18);
  return { D: A, at: {} };
}

/* DarkCity's fourteen districts where its own mycelium map has them. A thread is as thick as the work that was checked
   between two of them in the recorded run. A district where nothing runs yet has no thread. */
function districts(ctx, w, h, L, t, picked) {
  clear(ctx, w, h, t); ctx.globalCompositeOperation = "lighter";
  const at = {}, k = Math.min(w * 0.45, h * 0.62); L.forEach(d => { at[d.name] = { x: w / 2 + d.x * w * (w < 520 ? 0.44 : 0.4), y: h / 2 + d.y * h * 0.62 }; });
  L.forEach(d => (d.to || []).forEach(([n, f]) => thread(ctx, at[d.name], at[n], { seed: hash(d.name + n), width: 0.9 + f * 0.8, alpha: 0.7, strands: 4, t, color: GOLD, pulse: t * 0.35 + hash(n) })));
  L.forEach(d => { const a = at[d.name]; if (d.open) { glow(ctx, a.x, a.y, 24, GOLD, 0.8); ctx.fillStyle = rgba([240, 214, 140], 1); ctx.beginPath(); ctx.arc(a.x, a.y, 4, 0, 7); ctx.fill(); } else { ctx.strokeStyle = rgba(SILVER, 0.55); ctx.setLineDash([2, 3]); ctx.beginPath(); ctx.arc(a.x, a.y, 5, 0, 7); ctx.stroke(); ctx.setLineDash([]); } if (picked === d.name) { ctx.strokeStyle = rgba(INK, 1); ctx.beginPath(); ctx.arc(a.x, a.y, 11, 0, 7); ctx.stroke(); } });
  ctx.globalCompositeOperation = "source-over"; ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.font = "500 " + (w < 520 ? 12 : 14) + "px 'IBM Plex Mono', ui-monospace, monospace";
  L.forEach(d => { const a = at[d.name], m = ctx.measureText(d.name).width / 2 + 4; const x = Math.max(m, Math.min(w - m, a.x)); ctx.fillStyle = rgba(BG, 0.7); ctx.fillRect(x - m, a.y + 11, m * 2, 17); ctx.fillStyle = rgba(d.open ? INK : SILVER, d.open ? 1 : 0.85); ctx.fillText(d.name, x, a.y + 20); });
  return at;
}
module.exports = { draw, districts, spot, hash };
