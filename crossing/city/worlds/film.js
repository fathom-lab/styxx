// ---------------------------------------------------------------------------------------- being in there with them
/* The day is watched from inside the world, close to whoever is doing something. Each of them is a small ball wound out of its own
   words, the way the world is wound out of everyone's. It starts with what it kept in its notes, and grows as it speaks. What it says
   goes round it in a ring, and from there to whoever it is for, or to its own place on the wall. When it falls asleep the words that aren't in
   its notes go out. From inside, the writing on the wall would be back to front, so the world is drawn as in a mirror and they aren't */
const folk = new Map(), RB = 1.5, FULL1 = 460; let voice = null, parcels = [], shot = null, wink = null;
/* it is kept in the middle of what the words at the foot leave free */
let high1 = 0.24; const clear1 = () => { const h = $("foot").offsetHeight - 64, y = (54 + H - h) / 2 / H; return h > 60 && h < H * 0.85 ? 1 - 2 * y : tall ? 0.24 : 0.17; };
const mir = p => [-p[0], p[1], p[2]], filming = () => mode === "whole" && !!(day1 && day1.step === 1 || trial || tele || up1);
function one(by, who, awake) {
  let f = folk.get(by); if (!f) { const k = folk.size, a = 0.5 + k * 2.25, home = [Math.sin(a) * 5.2, 6.2 + (k % 3) * 0.8, Math.cos(a) * 5.2], from = trial ? trial.x.s1 : items[day1.l[0].n].s0, c = []; items.forEach(x => { if (x.by === by && x.k === "said" && x.s0 < from) x.w.forEach(([t, kept]) => { if (kept || trial && x === trial.x) chars(t + " ").forEach(q => c.push([q, 1])); }); }); f = { by, who, home, q: home, p: home.slice(), c: c.slice(-FULL1 * 0.7), n: 0, spin: 0, born: life, lit: 0, hurt: 0, slept: -1, ink: inkOf(by), ino: inkNo(by) }; if (trial && f.c.length) { const own = trial.x.w.flatMap(([t]) => chars(t + " ").map(q => [q, 1])); f.c = []; while (f.c.length < 300) f.c.push(...own); } /* somebody new has nothing yet but a name */ if (!f.c.length) { const own = chars(who + " ").map(q => [q, 1]); while (f.c.length < 90) f.c.push(...own); } f.n = f.c.length; folk.set(by, f); }
  return f;
}
const named = who => { const x = items.find(q => q.who === who && q.by >= 100); return x ? one(x.by, who) : null; }, push = (A, p, size, d, c, u, ink, al) => { if (c && al > 0.01) A.push(p[0], p[1], p[2], size, d[0], d[1], d[2], c, u[0], u[1], u[2], 0, ink, flying, -5, Math.min(1, al)); };
/* what it said is part of it from then on, also when somebody has gone on to the next moment before the end */
function feed(f, it) { if (it.k !== "said" || f.had && f.had.has(it.n)) return 0; (f.had = f.had || new Set()).add(it.n); const l = it.w.flatMap(([t, k]) => chars(t + " ").map(q => [q, k])), b = f.c.length; f.c = f.c.concat(l); return b; }
/* how long somebody needs to read it */
const takes = x => (x.q !== undefined || x.k === "say" ? clamp(2.6 + (x.q || x.t).length / 15, 4, 9.5) : clamp(2.4 + (x.cap || "").length / 17, 3.6, 6.5));
const caption = x => { const a = line2(x), said = x.q || (x.k === "say" ? x.t : ""); return [x.who + (x.to ? ", to " + x.to : x.k === "room" && !x.cap ? ", to everyone" : ""), said && !x.cap ? "\u201c" + short(said, 190) + "\u201d" : x.cap || (a[0] === x.who ? a[1] : a[0] + ".")]; };
/* which moments of a day are shown when nobody has picked them: what passes between two of them comes first */
const worth1 = x => ({ room: x.to ? 6 : 5, broke: 6, coin: 4, gift: 5, build: 4, held: 2, sleep: 2, wake: 2 })[x.k] || (x.k === "say" ? (x.t.length > 30 ? (x.to || [...folk.values()].some(f => x.t.includes(f.who)) ? 4 : 3) : 1) : x.k === "tool" && /^beats/.test(x.t) ? 4 : x.k === "job" || x.k === "page" || x.k === "tool" ? 1 : 0);
const picked = l => { const w = l.map(worth1); let k = 1; while (k < 6 && w.filter(v => v >= k).length > 20) k++; return l.filter((x, i) => w[i] >= k); };
function beat(x) {
  const f = x.by ? one(x.by, x.who) : null, it = items[x.n]; if (!f) { shot = shot || { p: () => [0, 6, 0], a: 0, d: 13 }; const p = spotAt((it.s0 + it.s1) / 2); ring(p, 0, 0.6); return; }
  const g = x.to ? named(x.to) : null, text = x.q || (x.k === "say" ? x.t : ""), spot = it.k === "made" ? it.mid : spotAt((it.s0 + it.s1) / 2), wall = mir(spot); drag.az = 0; drag.el = 0;
  if (voice && voice.f) voice.f.n = voice.f.c.length; voice = null; if (f.slept >= 0 && x.k !== "sleep") f.slept = -1; f.lit = 1; f.q = f.home; { const b = ups.get(x.by) || { n: 0 }; b.n++; b.at = life; ups.set(x.by, b); }
  if (x.k === "build" && it.k === "made") { const out = unit([wall[0], 0, wall[2]]), a = Math.atan2(-out[0], -out[2]) + 0.35, d = 6 + it.big * 1.3; f.q = add(wall, [0, it.big * 0.5 + 2.3, 0]); shot = { p: () => mixv(wall, f.p, 0.45), a, d, up: 0.16, made: it.n }; day1.next.push([life + takes(x) - 0.9, spot, f.ink, 1]); return; }
  const away = unit(sub(f.home, wall)), a = Math.atan2(away[0], away[2]) + 0.12; shot = { p: () => add(g ? mixv(f.p, g.p, 0.16) : f.p, [0, -0.45, 0]), a, d: tall ? (g ? 11.5 : 10) : 11.5, up: g ? 0.16 : 0.1 };
  /* the others stand back, to either side, so that nobody is in front of whoever it is about */
  let k1 = 0; const sideways = [Math.cos(a), 0, -Math.sin(a)], back1 = [-Math.sin(a), 0, -Math.cos(a)]; if (g) g.q = add(add(f.home, back1, 5), sideways, 2.6).map((v, i) => (i === 1 ? f.home[1] + 1.7 : v)); folk.forEach(o => { if (o === f || o === g) return; const n = k1++; o.q = add(add(f.home, back1, 11 + n * 1.5), sideways, (n % 2 ? 1 : -1) * (g ? -5.2 : 5) - (n > 1 ? 1.5 : 0)).map((v, i) => (i === 1 ? 5.2 + (n % 3) * 1.5 : v)); });
  const say1 = (t, more) => { voice = { f, g, t: chars(t), says: t, at: life + 0.7, x, ...more }; voice.rate = clamp(voice.t.length / Math.max(1.6, takes(x) - 3), 16, 34); };
  if (text && !x.cap) { say1(short(text, 190)); voice.it = it; return; }
  const send = (t, from, to, ink, size, end, wait = 0.9, dur = 1.5) => parcels.push({ t: chars(t), from, to, ink, size, at: life + wait, dur, end }), low = p => add(p, [0, -7, 0]), pays = (/(?:pays|gives) (\d+)/.exec(x.t) || [])[1];
  if (x.k === "broke" || x.k === "held") { send(x.said || (x.k === "broke" ? "broken" : "it holds"), () => f.p, () => (g || f).p, x.k === "broke" ? 3 : f.ink, 1, () => { if (g) { g.hurt = x.k === "broke" ? 1 : 0; g.lit = 1; } ring(spot, x.k === "broke" ? 3 : f.ink, 1); if (x.k === "broke") day1 && day1.next.push([life + 0.4, spot, 3, 0.9]); }); return; }
  if (x.k === "gift") { send(pays || "", () => f.p, () => (g ? g.p : low(f.p)), GOLD, 1.3, () => { if (g) g.lit = 1; ring(spot, GOLD, 0.8); }); return; }
  if (x.k === "coin") { send(x.amt + " " + coinName(), () => add(f.p, [0, 4, 0]), () => f.p, GOLD, 0.95, () => ring(spot, GOLD, 1), 0.6, 2.2); return; }
  if (x.k === "wake") { say1(f.who, { name: true }); f.born = life; return; }
  if (x.k === "sleep") { f.slept = life + 0.6; ups.delete(x.by); return; }
  const thing = (/\u201c([^\u201d]+)\u201d/.exec(x.t) || [])[1]; if (thing && (x.k === "tool" || x.k === "page")) send("\u201c" + thing + "\u201d", () => f.p, () => [0, FLOOR + 3, 0], f.ink, 0.8, () => ring(spot, f.ink, 0.8), 0.6, 2.2); if (pays) send("earns " + pays, () => low(f.p), () => add(f.p, [0, -2.1, 0]), GOLD, 0.62, () => { f.lit = 1; ring(spot, GOLD, 0.7); }, thing ? 1.6 : 0.9, 2.2);
}
/* the eye turns round whoever it is, with a hand on it too */
function filmEye() { const s = shot || { p: () => [0, 6, 0], a: 0, d: 13 }, p = s.p(), a = s.a + drag.az + Math.sin(life * 0.25) * 0.05, el = clamp((s.up || 0.1) + drag.el, -0.9, 1.2), d = s.d / clamp(drag.z, 0.7, 2.5), e = add(p, [Math.sin(a) * Math.cos(el) * d, Math.sin(el) * d, Math.cos(a) * Math.cos(el) * d]), r = len(e); return { e: r > R * 0.9 ? e.map(v => v * R * 0.9 / r) : e, l: p }; }
function company(dt) {
  folk.forEach(f => { f.spin += still ? 0 : dt * 0.22; f.lit *= Math.exp(-dt * 0.9); f.hurt *= Math.exp(-dt * 1.1); const k = 1 - Math.exp(-dt * 1.5); f.p = f.p.map((v, i) => lerp(v, f.q[i], k)); });
}
function folkInto(A) {
  if (!filming()) return; const F = unit(sub(eye.l, eye.e)), X = unit(cross(F, [0, 1, 0])), U1 = cross(X, F);
  folk.forEach(f => {
    const b = ease((life - f.born) / 1.4), rb = RB * (0.62 + 0.38 * Math.min(1, f.n / 260)) * b, sz = 0.29 * rb / RB, pit = 0.36 * rb / RB, gone = f.slept >= 0 ? clamp((life - f.slept) / 2.6, 0, 1) : 0, sh = f.hurt > 0.02 ? Math.sin(life * 38) * 0.14 * f.hurt : 0, px = f.p[0] + X[0] * sh, py = f.p[1] + (still ? 0 : Math.sin(life * 0.7 + f.by) * 0.08), pz = f.p[2] + X[2] * sh, ink = f.ink, burst = f.hurt > 0.03 ? f.hurt * f.hurt * 2.6 : 0; if (rb < 0.05) return;
    const low1 = Math.min(1.2, f.n * 0.0042 / (rb * rb) + 0.05); f.top = Math.min(1, low1) * rb; let lat = -low1, lon = f.spin; const from = Math.max(0, Math.floor(f.n) - FULL1);
    for (let i = from; i < f.n && lat < 1.3; i++) { const q = f.c[i], c = Math.cos(lat), w = adv(q[0]) * sz / (rb * c); lon += w / 2; const sl = Math.sin(lon), cl = Math.cos(lon), nx = c * sl, ny = Math.sin(lat), nz = c * cl, front = nx * (eye.e[0] - px) + ny * (eye.e[1] - py) + nz * (eye.e[2] - pz) > rb; let al = (front ? 0.95 : 0.2) * (0.88 + 0.4 * f.lit), dy = 0; if (gone && !q[1]) { const h = ((i * 7919) % 97) / 97, g = clamp(gone * 1.9 - h * 0.9, 0, 1); al *= 1 - g; dy = -g * g * (1.2 + 2.4 * h); }
      const rr = burst ? rb + burst * (((i * 7919) % 101) / 101) : rb; if (q[0] && al > 0.01) A.push(px + nx * rr, py + ny * rr + dy, pz + nz * rr, sz, cl, 0, -sl, q[0], -ny * sl, c, -ny * cl, 0, ink, flying, -5, Math.min(1, al)); lon += w / 2; lat += w * pit / (2 * Math.PI * rb); }
    if (!(voice && voice.f === f && voice.name)) { const t = chars(f.who), size = 0.42, W1 = t.reduce((a, q) => a + adv(q) * size, 0); let v = -W1 / 2; t.forEach(q => { v += adv(q) * size / 2; push(A, add(add([f.p[0], f.p[1] + (f.top || 0) + 0.34, f.p[2]], X, v), U1, 0), size, X, q, U1, f.ink, b * (gone ? 0.6 : 1)); v += adv(q) * size / 2; }); }
  });
  if (voice && life > voice.at) said1(A);
  parcels = parcels.filter(o => { const t = (life - o.at) / o.dur; if (t < 0) return true; const a = o.from(), z = o.to(), W1 = o.t.reduce((s, q) => s + adv(q) * o.size, 0), k = ease(t), p = add(mixv(a, z, k), [0, 1, 0], Math.sin(Math.PI * k) * 1.6), near = unit(sub(eye.e, p)); let v = -W1 / 2; o.t.forEach(q => { v += adv(q) * o.size / 2; push(A, add(add(p, X, v), near, 1.8), o.size, X, q, U1, o.ink, Math.min(1, 6 * t, 7 * (1 - t))); v += adv(q) * o.size / 2; }); if (t >= 1) { o.end && o.end(); return false; } return true; });
}
/* the ring: the newest words are in front, and what came before goes on round, and up */
function said1(A) {
  const v = voice, f = v.f, el = life - v.at, n = v.t.length, size = v.name ? 0.95 : 0.52, r0 = v.name ? 2.3 : 2.45, now = Math.min(n, el * v.rate), done = v.at + n / v.rate + (v.name ? 1.2 : 1.1), a0 = Math.atan2(eye.e[0] - f.p[0], eye.e[2] - f.p[2]), gap = 0; if (!v.s) { let s = 0; v.s = v.t.map(q => { const w = adv(q) * size, m = s + w / 2; s += w; return m; }); v.all = s; }
  if (v.base === undefined) v.base = v.it ? feed(f, v.it) || f.c.length : f.c.length; f.n = Math.max(f.n, lerp(v.base, f.c.length, Math.min(1, now / n)));
  const i0 = Math.floor(now), head = v.name ? v.all : i0 >= n ? v.all : (v.s[i0] || 0) - adv(v.t[i0]) * size / 2 + (now - i0) * adv(v.t[i0]) * size, lead = v.name ? v.all / r0 / 2 : 0.62, go1 = life - done, y0 = f.p[1] - (v.name ? -0.1 : 2.15);
  cross1(A, v, now, head, lead, a0, r0, y0);
  if (go1 > 0 && !v.off) { v.off = true; const p = spotAt((items[v.x.n].s0 + items[v.x.n].s1) / 2); if (!v.name) day1.next.push([life + 1.25, v.g ? mir(unit(v.g.p)) : p, f.ink, 1]); if (v.g) setTimeout(() => { v.g.lit = 1; }, 1200); }
  for (let i = 0; i < Math.min(n, Math.ceil(now)); i++) {
    const back = head - v.s[i], lon = a0 + lead - back / r0, turn = back / (2 * Math.PI * r0), sl = Math.sin(lon), cl = Math.cos(lon), front = Math.cos(lon - a0), p = [f.p[0] + sl * r0, y0 + turn * gap, f.p[2] + cl * r0], d = [cl, 0, -sl]; let al = (front > 0.15 ? 1 : 0.16) * Math.min(1, (now - i) * 0.7) * (v.name ? 1 : clamp((0.72 - turn) * 6, 0, 1)), sz = size; if (go1 <= 0 && al <= 0.01) continue;
    if (go1 > 0) { const t = clamp((go1 - i / n * 0.8) / 1.25, 0, 1), k = t * t * (3 - 2 * t); if (v.name) { push(A, p, sz * (1 + k * 0.5), d, v.t[i], [0, 1, 0], f.ink, al * (1 - k)); continue; }
      if (v.g) { const q = mixv(p, v.g.p, k); q[1] += Math.sin(Math.PI * k) * 0.9; push(A, q, lerp(sz, 0.2, k), d, v.t[i], [0, 1, 0], f.ink, Math.max(al, 0.6 * Math.min(1, t * 4)) * (t > 0.93 ? (1 - t) * 14 : 1)); }
      else { const it = v.it, s = it ? lerp(it.s0, Math.max(it.s0, it.s1 - 0.8), i / n) : 0, w = mir(it ? spotAt(s) : spotAt(items[v.x.n].s0)), w2 = it ? mir(spotAt(s + 0.4)) : w, dw = unit(sub(w2, w)); push(A, mixv(p, w.map(q => q * 0.985), k), lerp(sz, SIZE, k), len(dw) > 0.5 ? unit(mixv(d, dw, k)) : d, v.t[i], [0, 1, 0], f.ink, Math.max(al, 0.6 * Math.min(1, t * 4)) * (t > 0.96 ? (1 - t) * 25 : 1)); } continue; }
    push(A, p, sz, d, v.t[i], [0, 1, 0], f.ink, al);
  }
}
/* a word that is new here crosses to the other AI while it's said: its distances fall away from under it, and what the other one took it for comes up there */
function crossing1(v) { const k = shareOf(v.it), day = dayOf(v.it), l = []; if (!gave || !heardAt.has(k)) return null; let i = 0; v.says.split(" ").forEach(t => { const n = chars(t).length, w = asSaid(t), x = w && isNew(w, day) ? mind.find(w) : -1; if (x >= 0) { const y = hears(x, k, day); l.push({ a: i, b: i + n, x, y, w, k, t: chars(mind.word(y)) }); } i += n + 1; }); return l; }
function cross1(A, v, now, head, lead, a0, r0, y0) {
  if (!v.it || v.name) return; if (!v.new1) { v.new1 = crossing1(v); if (!v.new1) return; /* room under the ring for it */ if (v.new1.length && shot) { const far = v.says.length > 90 ? 1 : 0.75, p = shot.p; shot.p = () => add(p(), [0, -far, 0]); shot.d += far; } }
  /* it stays in front, where it can be read, while the ring goes on round */
  const size = 0.46, l = v.new1.filter((u, i, a) => a.findIndex(q => q.w === u.w) === i).slice(0, 3), end = v.at + v.t.length / v.rate + 1.1, wide = l.map(u => u.t.reduce((s, q) => s + adv(q) * size, 0)), all = wide.reduce((a, w) => a + w + 0.5, -0.5); let x0 = -all / 2;
  const put = (t, lon, y, sz, ink, al) => { const w = t.reduce((s, q) => s + adv(q) * sz, 0); let c = -w / 2; t.forEach(q => { c += adv(q) * sz / 2; const m = lon + c / r0; push(A, [v.f.p[0] + Math.sin(m) * r0, y, v.f.p[2] + Math.cos(m) * r0], sz, [Math.cos(m), 0, -Math.sin(m)], q, [0, 1, 0], ink, al); c += adv(q) * sz / 2; }); };
  l.forEach((u, i) => { const to = a0 + (x0 + wide[i] / 2) / r0; x0 += wide[i] + 0.5; if (now < u.b) return; if (u.at === undefined) { u.at = life; setTimeout(again, 1300); } const from = a0 + lead - (head - (v.s[u.a] + v.s[u.b - 1]) / 2) / r0, e = (life - u.at) / 1.1, d = mind.sends(u.x, u.k), right = u.y === u.x, gone = clamp((end + 0.9 - life) * 2, 0, 1);
    if (e < 1.2) for (let j = 0; j < 7; j++) { const f = e * 1.6 - j * 0.12; if (f > 0 && f < 1) put(chars(d[(j * 7) % u.k].toFixed(2)), lerp(from, to, f) + ((j % 3) - 1) * 0.13 * f, y0 - 0.12 - 0.5 * f, 0.19, 0, Math.sin(Math.PI * f)); }
    const b = ease((e - 0.6) / 0.6) * gone; if (b > 0) put(u.t, to, y0 - 0.66, size, right ? v.f.ink : 0, (right ? 1 : 0.55) * b); });
}
/* what crossed, in words, for whoever looks */
const crossed = () => { const l = (voice && voice.new1 || []).filter((u, i, a) => u.at !== undefined && life > u.at + 1.2 && a.findIndex(q => q.w === u.w) === i); if (!l.length) return ""; const w = l.slice(0, 2).map(u => "\u201c" + u.w + "\u201d").join(" and "), bad = l.slice(0, 2).filter(u => u.y !== u.x); return (l.length > 1 ? w + " are new here" : w + " is new here") + ". Another AI got only distances, and heard " + (bad.length ? bad.map(u => "\u201c" + mind.word(u.y) + "\u201d").join(" and ") : l.length > 1 ? "both right" : "it right") + "."; };
/* somebody who looks tries it on the finding itself: it goes in, and either the ball takes it or it flies apart */
function stage(x) { folk.clear(); parcels = []; voice = null; const f = one(x.by, x.who), wall = mir(spotAt((x.s0 + x.s1) / 2)), away = unit(sub(f.home, wall)); f.p = f.home.slice(); f.lit = 1; shot = { p: () => f.p, a: Math.atan2(away[0], away[2]) + 0.12, d: tall ? 9 : 8, up: 0.1 }; drag.az = drag.el = 0; }
function tried(x, t, ok) { const f = folk.get(x.by), spot = spotAt((x.s0 + x.s1) / 2); if (!f) return; parcels = [{ t: chars(t), from: () => add(f.p, [0, -6, 0]), to: () => f.p, ink: ok === false ? 3 : f.ink, size: t.length > 12 ? 0.5 : 1.3, at: life + 0.05, dur: 1.2, end: () => { if (ok === false) f.hurt = 1; else if (ok) f.lit = 1.6; ring(spot, ok === false ? 3 : f.ink, ok === null ? 0.4 : 1); } }]; }
/* from outside to inside, and back, is a cut, with the eyes closed for a moment */
function cut(fn) { wink = { t: 0, fn }; }
function blink(dt) { const v = $("veil"); if (!wink) return; wink.t += dt; if (wink.fn && !filming()) drag.z *= Math.exp(dt * 2.6); if (wink.t > 0.4 && wink.fn) { drag.z = 1;  const g = wink.fn; wink.fn = null; g(); eye.first = true; camera.f = 0; } v.style.opacity = wink.t < 0.4 ? wink.t / 0.4 : Math.max(0, 1 - (wink.t - 0.4) / 0.7); if (wink.t > 1.1) wink = null; }
