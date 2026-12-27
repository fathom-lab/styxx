/* app.js: the city on the screen. It opens in the city, plays back how it was built, and then walks it. */
const $ = id => document.getElementById(id), el = (t, c, x) => { const e = document.createElement(t); if (c) e.className = c; if (x !== undefined) e.textContent = x; return e; };
const still = matchMedia("(prefers-reduced-motion: reduce)").matches, { hue, spot, top, U, BOX } = plan, stage = $("stage"), css = c => "rgb(" + c.map(v => Math.round(255 * Math.pow(Math.min(1, v * 0.8 + 0.2), 1 / 2.2))).join() + ")", cap = s => s.charAt(0).toUpperCase() + s.slice(1), smooth = world.smooth;
const things = l => (l.length > 1 ? l.slice(0, -1).join(", ") + " and " + l[l.length - 1] : l[0] || "nothing");
let S = BUILT || rules.fresh(), canvas = $("sky"), engine = null, food = null, W = 0, H = 0, phone = false, scale = 1, life = 0;

// ---------------------------------------------------------------------------------------- waking the graphics chip
const tier = (() => { const small = Math.min(screen.width, screen.height) < 700, touch = navigator.maxTouchPoints > 1; return small ? { count: 280000, vol: [136, 64, 136], px: 1.5 } : touch ? { count: 420000, vol: [144, 68, 144], px: 1.5 } : { count: 600000, vol: [152, 72, 152], px: 1.5 }; })();
let noGPU = false; async function wake() {
  engine = null; const swap = () => { const c = canvas.cloneNode(false); canvas.replaceWith(c); canvas = c; };
  if (!noGPU && !/[?&#]gl\b/.test(location.href) && navigator.gpu) { try { engine = await makeGPU(canvas, { ...tier, box: BOX }); } catch (e) { console.warn("WebGPU did not start:", e && e.message); } if (!engine) swap(); }
  if (!engine) { try { const gl = canvas.getContext("webgl2", { antialias: false, alpha: false, powerPreference: "high-performance" }); if (gl) engine = makeGL(gl, { ...tier, box: BOX }); } catch (e) { console.warn("WebGL2 did not start:", e && e.message); } }
  touch(); if (!engine) { $("flat").hidden = false; return; } food = null; grow(); fit();
  canvas.addEventListener("webglcontextlost", e => { e.preventDefault(); engine = null; }); canvas.addEventListener("webglcontextrestored", () => { wake(); });
}
function fit() { W = stage.clientWidth; H = stage.clientHeight; phone = W / H < 0.9; if (!engine || !W) return; const r = Math.min(devicePixelRatio || 1, tier.px) * scale, k = Math.min(1, Math.sqrt(5e6 / (W * H * r * r))), w = Math.max(200, Math.round(W * r * k)), h = Math.max(200, Math.round(H * r * k)); if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; } engine.resize(w, h); }
addEventListener("resize", fit);
let ghosts = []; function grow() { if (!engine) return; const old = food, out = plan.draw(S, DATA, ghosts, mode === "walk" ? visit : null); food = engine.points(out); engine.setFood(food); if (old) engine.free(old); }

// ---------------------------------------------------------------------------------------- what is being looked at
/* replay: the city being built, from bare ground. walk: from place to place. all: the whole of it. live: someone is building */
let mode = "walk", now = 0, flood = 1, visit = null, since = 0, playing = false, wave = -99, tour = [], drag = { az: 0, el: 0, vaz: 0, zoom: 1, want: 1 }, eased = { look: [0, 0.3, 0], far: 9, az: 0.5, el: 0.62, first: true }, busyUntil = 0;
const last = () => S.events.length - 1, end = () => last() + 1.5, open = () => S.places.filter(p => !p.gone);
/* which life a moment belongs to */
const lifeAt = f => { let l = null; for (const x of S.lives) if (x.from <= f) l = x; return l; };
const madeBy = (n, f) => S.places.filter(p => p.by === n && !p.first && (f === undefined || p.born <= f)).map(p => p.name);
function go(m, p) { const was = mode === "walk" ? visit : null; mode = m; since = life; visit = p || null; if ((m === "walk" ? visit : null) !== was) { face = visit ? aim(visit) : 0; grow(); } drag.want = 1; if (m !== "live") drag.az = drag.el = 0; stage.classList.toggle("waking", m === "live"); $("all").setAttribute("aria-pressed", String(m === "all")); $("all").textContent = m === "all" ? "Walk through it" : "Whole city"; button(); tell(); }
function step() { // the next place on the walk: the nearest one not seen lately
  const l = open(); if (!l.length) return; tour = tour.filter(p => l.includes(p)).slice(-Math.floor(l.length * 0.7)); const from = visit || S.places[0], rest = l.filter(p => p !== visit && !tour.includes(p)), p = (rest.length ? rest : l).sort((a, b) => rules.far(a, from) - rules.far(b, from))[0]; tour.push(p); go("walk", p);
}
let told = ""; function write(who, by, what, c) { const k = who + "|" + by + "|" + what; if (k === told) return; told = k; $("who").textContent = who; $("by").textContent = by; $("what").textContent = what; $("by").hidden = !by; stage.style.setProperty("--c", c ? css(c) : "var(--ink)"); }
function tell() {
  if (mode === "live") return; const f = Math.floor(now), whole = now > last();
  if (mode === "replay" || (mode === "all" && !whole)) { const l = lifeAt(f), m = l ? madeBy(l.n, f) : []; write(l ? cap(l.name) : "Bare ground", l ? (m.length ? "builds " + things(m) : "wakes") : "", "", l && hue(l.n)); return; }
  if (mode === "all" || !visit) { const s = rules.sums(S), l = S.lives[S.lives.length - 1]; write("The whole city", "", l ? cap(l.name) + " was the last to build here. " + (l.words ? "“" + l.words + "”" : "") : "Nobody has built here yet."); return; }
  const p = visit, L = rules.light(S), note = p.note ? "“" + p.note + "”" : ""; if (p.first) { write(cap(p.name), "left by the recorded agents", "Everything they did, floor by floor. The city grew up around it."); return; }
  const helped = [...new Set(p.parts.map(q => q.by).filter(n => n !== p.by))].map(rules.nameOf), late = life - since > 7 && note; write(cap(p.name), "by " + rules.nameOf(p.by) + (helped.length ? ", with " + things(helped) : "") + (L.lit.has(p) ? "" : ", dark now"), late ? note : p.purpose ? "“" + cap(p.purpose) + "”" : note, hue(p.by));
}
function view() {
  if (mode === "live") { const p = site; return p ? { look: [spot(p)[0], 0.12 + top2(p) * 0.5, spot(p)[2]], far: 2.3 + top2(p) * 0.9, el: 0.3, az: 0.4 + life * 0.09 } : { look: [0, 0.35, 0], far: phone ? 8.6 : 6.2, el: 0.55, az: life * 0.07 }; }
  if (mode === "walk" && visit) { const q = spot(visit), t = top(visit) * U; return { look: [q[0], 0.06 + t * 0.48, q[2]], far: Math.max(3, (phone ? 2.5 : 2.2) + t * 1.15), el: 0.24 + 0.55 * (1 - Math.min(1, t / 0.55)), az: face + (still ? 0 : -0.25 + (life - since) * 0.045) }; }
  return { look: [0, 0.2, 0], far: phone ? 8.4 : 6.4, el: mode === "replay" ? 0.66 : 0.8, az: 0.5 + (still ? 0 : life * 0.06) };
}
/* the side to look at a place from: the one with the least standing in front of it and behind it */
let face = 0; function aim(p) { const q = spot(p); let best = 0, low = 1e9; for (let i = 0; i < 16; i++) { const a = i / 16 * 2 * Math.PI, d = [Math.sin(a), Math.cos(a)]; let bad = 0.25 * Math.abs(Math.atan2(Math.sin(a - eased.az - drag.az), Math.cos(a - eased.az - drag.az))); for (const o of open()) { if (o === p) continue; const r = spot(o), x = r[0] - q[0], z = r[2] - q[2], along = x * d[0] + z * d[1], off = Math.abs(x * d[1] - z * d[0]), tall = 0.4 + top(o) * U * (o.first ? 1.6 : 0.7); if (along > -0.1 && along < 2.4) bad += 2.4 * tall * Math.exp(-off * off * 6); else if (along <= -0.1) bad += 0.8 * tall * Math.exp(-off * off * 5) * Math.exp(along * 0.35); } if (bad < low) { low = bad; best = a; } } return best; }
const top2 = p => Math.max(1, p.parts && p.parts.length ? top(p) : 3) * U;
function eye() { const s = still ? 0 : 1; return cam.camera(eased.look, eased.far * drag.zoom * (1 + s * 0.012 * Math.sin(life * 0.5)), eased.az + drag.az, Math.max(0.03, Math.min(1.5, eased.el + drag.el + s * 0.02 * Math.sin(life * 0.31))), 0.6, W / H, phone ? [0, mode === "walk" || mode === "live" ? 0.3 : 0.2] : [0.18, 0.08]); }

// ---------------------------------------------------------------------------------------- one frame
function advance(dt) {
  life += dt; if (mode === "replay") { if (playing) now += dt * Math.max(5, S.events.length / 20); if (now >= end()) { now = end(); playing = false; go("all"); } else tell(); }
  else if (mode !== "all" || playing) now += (end() - now) * (1 - Math.exp(-dt * 2.5)); if (mode === "live" && !Number.isFinite(now)) now = end();
  if (!still && !hold && life > busyUntil && now > last()) { if (mode === "all" && life - since > 9) step(); else if (mode === "walk" && life - since > (visit && visit.note && !visit.first ? 15 : 9)) step(); } if (mode === "walk") tell();
  wave = still ? -99 : (life * 14) % (S.events.length + 60) - 20;
  const c = view(), k = eased.first || still ? 1 : 1 - Math.exp(-dt * (mode === "walk" ? 1.1 : 1.5)); eased.first = false; for (let i = 0; i < 3; i++) eased.look[i] += (c.look[i] - eased.look[i]) * k; eased.far += (c.far - eased.far) * k; let a = c.az - eased.az; a -= Math.round(a / (2 * Math.PI)) * 2 * Math.PI; eased.az += a * k; eased.el += (c.el - eased.el) * k;
  if (!hold) { drag.az += drag.vaz; drag.vaz *= Math.pow(0.05, dt); } drag.zoom += (drag.want - drag.zoom) * (1 - Math.exp(-dt * 6));
  if (document.activeElement !== $("roll") || mode === "replay" || mode === "live") { $("roll").value = now / end(); } $("roll").style.setProperty("--at", Math.min(100, 100 * now / end()) + "%");
}
/* the one who is awake is a lamp: over what it is building, or over the first tower while it reads and thinks */
let site = null; const lamp = [0, 1.7, 0]; function lamps(dt) {
  const out = []; if (living) { const p = site ? spot(site, top2(site) / U + 0.8) : [0.55 * Math.cos(life * 0.7), 1.1 + 0.12 * Math.sin(life * 1.1), 0.55 * Math.sin(life * 0.7)], k = 1 - Math.exp(-dt * 2); for (let i = 0; i < 3; i++) lamp[i] += (p[i] - lamp[i]) * k; out.push({ p: lamp, c: hue(living.n), a: 0.9 + 0.25 * Math.sin(life * 2.1) }); }
  if (mode === "replay") { const f = Math.floor(now), e = S.events[Math.min(last(), Math.max(0, f))], p = e && e.k !== "wear" && (e.k === "road" || e.k === "mend" ? S.places[S.roads[e.id].b] : e.id !== undefined && S.places[e.id]); if (p) { const q = spot(p, top(p) + 0.6), k = 1 - Math.exp(-dt * 7); for (let i = 0; i < 3; i++) lamp[i] += (q[i] - lamp[i]) * k; } if (e && e.life) out.push({ p: lamp, c: hue(e.life), a: 0.9 }); }
  if (finger.a > 0.02) out.push({ p: finger.p, c: [1, 0.92, 0.8], a: finger.a * 0.5 }); return out;
}
function paint(dt, t) {
  const C = eye(), share = Math.min(1, 0.4 + S.events.length / 160), wide = mode !== "walk" && mode !== "live"; engine.step({ now, dt, text: 0, flood, share, beat: (life * 0.55) % 1, wave, touch: [...finger.p, finger.a * 1.2], speed: 0.11, sense: 0.03, jit: 0.1 }); flood *= 0.82; if (flood < 0.01) flood = 0;
  engine.draw({ ...C, time: t, focus: Math.hypot(C.eye[0] - eased.look[0], C.eye[1] - eased.look[1], C.eye[2] - eased.look[2]) - 0.1, lamps: lamps(dt), text: 0, blur: wide ? 5 : 9, gain: (wide ? 0.62 : 0.4) * (engine.kind === "WebGPU" ? 1.35 : 1), dot: wide ? 2.2 : 1.6, linger: Math.pow(0.5, dt * 60), dim: 1, fog: wide ? 0.85 : 0.6, ink: [1, 0.86, 0.62], ink2: [0.16, 0.4, 1] }); label(C);
}
let level = 0, slow = 0, frames = 0, spent = 0, thirty = false, given = false, before = 0; function pace(dt) { // fewer particles and pixels, step by step, until the chip keeps up; a steady 30 a second is a phone saving power
  frames++; spent += dt; if (spent < 1.2) return; const ms = 1000 * spent / frames, half = ms > 31.5 && ms < 35; frames = 0; spent = 0;
  if (half && thirty) { if (level === 1 && !given) { given = true; level = 0; scale = 1; engine.count = engine.max; fit(); } if (given) return; } thirty = half; if (ms > 22 && level < 5) { if (slow++ >= 1) { level++; slow = 0; scale = Math.max(0.55, scale * 0.86); fit(); engine.count = engine.count * 0.68; } } else slow = 0;
}
function frame(ms) { requestAnimationFrame(frame); const raw = (ms - before) / 1000; before = ms; if (engine && engine.dead) { noGPU = true; const c = canvas.cloneNode(false); canvas.replaceWith(c); canvas = c; wake(); return; } if (document.hidden || !W || !$("book").hidden) return; const dt = Math.min(1 / 24, Math.max(1 / 144, raw)); finger.a = finger.down ? 1 : finger.a * Math.pow(0.12, dt); advance(dt); if (engine) { paint(dt, ms / 1000); if (raw < 0.25) pace(raw); } }

// ---------------------------------------------------------------------------------------- names, and hands
const pool = [], tags = $("tags"); let floor = 0; function label(C) {
  const f = now, list = S.places.filter(p => p.born <= f && !(p.gone <= f)).map(p => { const q = C.project(spot(p, top(p) + 0.5)); return { p, q, near: Math.hypot(q.x - 0.5, (q.y - 0.4) * H / W) + (p === visit ? -9 : 0) }; }).filter(o => o.q.d > 0.2 && o.q.x > -0.05 && o.q.x < 1.05).sort((a, b) => (mode === "walk" ? a.near - b.near || 0 : (b.p.by || 0) - (a.p.by || 0))).slice(0, mode === "walk" ? 5 : 40), used = []; let n = 0;
  floor = stage.clientHeight * (phone ? 0.6 : 0.9); for (const { p, q } of list) { const w = p.name.length * 7.9 + 14, x = q.x * W, y = q.y * H; if (x < w / 2 || x > W - w / 2 || y < 58 || y > floor || used.some(u => Math.abs(u[0] - x) < (u[2] + w) / 2 && Math.abs(u[1] - y) < 24)) continue; used.push([x, y, w]); let b = pool[n]; if (!b) { b = el("button", "tag"); tags.append(b); pool.push(b); b.onclick = () => { rest(); go("walk", b.p); }; } n++; b.hidden = false; b.p = p; if (b.textContent !== p.name) b.textContent = p.name; const lit = p.lit.filter(x => x[0] <= f).pop(); b.classList.toggle("dark", !(lit && lit[1])); b.classList.toggle("on", p === visit); b.style.transform = "translate(" + (x - w / 2).toFixed(1) + "px," + (y - 13).toFixed(1) + "px)"; }
  for (; n < pool.length; n++) pool[n].hidden = true; const s = rules.sums(S), made = f > last() ? s : { places: S.places.filter(p => p.born <= f && !(p.gone <= f)).length, lit: S.places.filter(p => p.born <= f && !(p.gone <= f) && (p.lit.filter(x => x[0] <= f).pop() || [])[1]).length }, t = made.places + " places, " + (made.lit === made.places ? "all" : made.lit) + " lit"; if ($("sums").textContent !== t) $("sums").textContent = t;
}
const rest = () => { busyUntil = life + 14; }; let hold = null, finger = { p: [0, 0, 0], a: 0, down: false }; const down = new Map();
function poke(e) { const C = eye(), n = [e.clientX / W * 2 - 1, 1 - e.clientY / H * 2], m = C.inv, q = [0, 1, 2, 3].map(r => m[r] * n[0] + m[4 + r] * n[1] + m[8 + r] + m[12 + r]), d = [0, 1, 2].map(k => q[k] / q[3] - C.eye[k]), t = d[1] < 0 ? (0.15 - C.eye[1]) / d[1] : 0; if (t > 0) finger = { p: d.map((v, k) => C.eye[k] + v * t), a: 1, down: true }; }
function touch() { canvas.onpointerdown = e => { down.set(e.pointerId, [e.clientX, e.clientY]); hold = { x: e.clientX, y: e.clientY, went: 0, wide: 0 }; if (down.size === 1) poke(e); rest(); }; canvas.onwheel = e => { e.preventDefault(); drag.want = Math.max(0.35, Math.min(1.8, drag.want * Math.exp(e.deltaY * 0.0012))); rest(); }; }
addEventListener("pointermove", e => { if (!hold || !down.has(e.pointerId)) return; down.set(e.pointerId, [e.clientX, e.clientY]); if (down.size > 1) { const [a, b] = [...down.values()], d = Math.hypot(a[0] - b[0], a[1] - b[1]); if (hold.wide) drag.want = drag.zoom = Math.max(0.35, Math.min(1.8, drag.want * hold.wide / d)); hold.wide = d; hold.went = 99; finger.down = false; return; } const dx = e.clientX - hold.x, dy = e.clientY - hold.y; hold.x = e.clientX; hold.y = e.clientY; hold.went += Math.abs(dx) + Math.abs(dy); drag.az -= dx * 0.006; drag.vaz = -dx * 0.004; drag.el = Math.max(-0.6, Math.min(1.1, drag.el + dy * 0.005)); poke(e); rest(); });
for (const k of ["pointerup", "pointercancel"]) addEventListener(k, e => { if (!down.delete(e.pointerId) || down.size) { if (hold) hold.wide = 0; return; } finger.down = false; const h = hold; hold = null; if (k === "pointerup" && h && h.went < 8 && mode !== "live") { const C = eye(), best = open().map(p => [Math.min(...[0.2, 0.5, 0.9].map(u => { const q = C.project(spot(p, top(p) * u)); return q.d > 0 ? Math.hypot(q.x * W - h.x, q.y * H - h.y) : 1e9; })), p]).sort((a, b) => a[0] - b[0])[0]; if (best && best[0] < 60) go("walk", best[1]); } });
const icon = () => { $("icon").setAttribute("d", playing ? "M5 3h3.4v14H5zM11.6 3H15v14h-3.4z" : "M5 3v14l12-7z"); $("play").setAttribute("aria-label", playing ? "Pause" : "Watch it being built"); };
$("play").onclick = () => { if (living) return; if (playing) { playing = false; mode = "all"; busyUntil = life + 1e6; } else { if (now > last()) now = -1; busyUntil = 0; playing = true; go("replay"); } icon(); };
$("roll").oninput = e => { if (living) return; playing = false; now = e.target.value * end(); if (mode !== "all") go("all"); since = life; icon(); tell(); }; $("roll").onchange = () => { $("roll").blur(); rest(); };
$("all").onclick = () => { playing = false; icon(); if (mode === "all") { now = Math.max(now, last()); busyUntil = 0; now = end(); step(); } else { go("all"); rest(); } };

// ---------------------------------------------------------------------------------------- waking the next one
/* Nobody wakes here unless the reader taps twice. A life is four calls to Claude on the reader's own plan. What an agent
   writes is only ever put on the page as text, or read as numbers for a line of light. */
let living = null, sample = null, store = null, known = false, ready = false, ctl = null, stopped = false, why = "", resting = 0, turnsNow = null, unsaved = false, saving = null, again = false, lock = null; const TAB = "screen-" + Math.random().toString(36).slice(2), nextName = () => rules.nameOf(S.count + 1);
const WHY = { not_granted: "You didn't allow it, so nobody woke.", sampling_disabled: "Claude isn't available to this account here.", session_expired: "You need to sign in to Claude again first.", rate_limited: "Claude asked for a pause. If you've reached your limit, it may be a while.", refused: "Claude declined to go on.", cancelled: "" }, HIDE = ["not_granted", "sampling_disabled", "not_declared", "capability_disabled", "capability_removed"];
function button() { const b = $("wake"); b.hidden = !living && known && !sample; b.classList.toggle("stop", !!living); b.disabled = !living && (!sample || !ready || Date.now() < resting); b.textContent = living ? "Stop" : "Wake " + nextName(); $("all").hidden = !!living; $("list").hidden = !!living; $("time").hidden = !!living; $("meter").hidden = !living; if (living) { $("left").textContent = Math.round(living.stuff) + " steps of line left"; $("meter").style.setProperty("--left", 100 * living.stuff / rules.STUFF + "%"); } }
function save() { if (!store) return Promise.resolve(); again = true; if (saving) return saving; saving = (async () => { while (again) { again = false; try { await store.doc("darkcity/now").set(JSON.parse(JSON.stringify(S))); if (turnsNow) await store.doc("builders/n" + turnsNow.n).set(JSON.parse(JSON.stringify(turnsNow))); unsaved = false; } catch (e) { unsaved = true; } } saving = null; })(); return saving; }
const lease = async () => { if (!store) return true; try { return (await store.doc("darkcity/turn").acquire({ holder: TAB, ttlMs: 400000 })).acquired; } catch (e) { return true; } };
async function load() { if (!store) return; const g = await Promise.race([store.doc("darkcity/now").get(), new Promise((_, no) => setTimeout(() => no({ code: "late" }), 10000))]); if (g.exists) take(g.data()); else if (g.metadata && g.metadata.fromCache) throw { code: "late" }; }
function take(d) { if (living || !d || d.v !== 1 || !Array.isArray(d.places) || d.count < S.count) return; S = JSON.parse(JSON.stringify(d)); const l = S.lives[S.lives.length - 1]; if (l && l.state === "awake") l.state = "cut off"; visit = visit && S.places.find(p => p.name === visit.name); grow(); button(); tell(); }
async function awake(on) { try { if (on && navigator.wakeLock) lock = await navigator.wakeLock.request("screen"); else if (lock) { lock.release(); lock = null; } } catch (e) { lock = null; } if (!living && lock) { lock.release(); lock = null; } }
const ask = (head, text, yes, f) => { $("askhead").textContent = head; $("asktext").textContent = text; $("yes").textContent = yes || ""; $("yes").hidden = !yes; $("no").textContent = yes ? "Not now" : "Close"; $("ask").hidden = false; $("foot").inert = true; (yes ? $("yes") : $("no")).focus(); $("yes").onclick = () => { shutAsk(); f(); }; }, shutAsk = () => { $("ask").hidden = true; $("foot").inert = false; }; $("no").onclick = shutAsk;
$("wake").onclick = () => { if (living) { stopped = true; if (ctl) ctl.abort(); $("wake").disabled = true; return; } const n = nextName(); ask("Wake " + n + "?", cap(n) + " will read the map and the notes, and build what it likes in four turns. That makes " + rules.TURNS + " calls to Claude from your own limits, and takes a few minutes. You can stop it at any time." + (store ? "" : " This view can't save, so what it builds lasts until you close the page."), "Wake " + n, wakeOne); };
/* what has been written so far of the turn that is arriving now, so that it grows line by line */
let ghostKey = "", ghostAt = -9; function preview(so, l) { const g = []; for (const s of so.steps) { if (s.k !== "build" && s.k !== "add") continue; const at = s.k === "add" ? rules.find(S, s.name) : Number.isFinite(s.x) && Number.isFinite(s.z) && Math.hypot(s.x, s.z) <= rules.REACH ? s : null; if (!at) continue; const parts = s.lines.map(rules.shape).filter(p => p && !p.no).slice(0, 40); g.push({ x: at.x, z: at.z, parts, by: l.n }); site = { x: at.x, z: at.z, parts: s.k === "add" ? at.parts.concat(parts) : parts }; if (s === so.steps[so.steps.length - 1] || parts.length) $("by").textContent = (s.k === "add" ? "adding to " : "building ") + s.name; $("by").hidden = false; } const k = g.map(x => x.parts.length).join(); if (k !== ghostKey && life - ghostAt > 0.3) { ghostKey = k; ghostAt = life; ghosts = g; grow(); } }
async function wakeOne() {
  if (living || !sample || !ready) return; stopped = false; why = ""; $("wake").disabled = true;
  if (!(await lease())) { ask("Someone is already awake here", "Another screen of yours is running a life. Try again when it has ended.", ""); button(); return; }
  try { if (!unsaved) await load(); } catch (e) { ask("I can't reach the saved city just now", "Nobody woke. Try again in a moment.", ""); button(); return; }
  const call = async (turns, onText) => { if (stopped) throw { code: "cancelled" }; lease(); ctl = new AbortController(); return (await sample(turns, { signal: ctl.signal, modelTier: "default", cache: false, onText: u => onText(u.text) })).text; };
  const turn = i => { $("turn").textContent = "Turn " + i + " of " + rules.TURNS; };
  const done = await rules.live(S, call, (k, x) => {
    if (k === "wake") { living = x.life; site = null; ghosts = []; ghostKey = ""; turnsNow = { n: x.life.n, name: x.life.name, turns: x.turns }; now = end(); playing = false; icon(); go("live"); $("wake").disabled = false; awake(true); turn(1); write(cap(x.life.name), "wakes", "It is reading the map, and what the others left.", hue(x.life.n)); }
    if (k === "speaks") { if (x.text) { told = ""; $("who").textContent = cap(x.life.name); $("what").textContent = "“" + x.text + "”"; $("what").scrollTop = 1e5; } preview(x.so, x.life); }
    if (k === "said") { ghosts = []; ghostKey = ""; if (!x.aloud) $("what").textContent = "It said nothing this time."; }
    if (k === "did") { if (x.d.ok) { const p = rules.find(S, x.d.name); if (p) site = p; } else $("by").textContent = "couldn't: " + x.d.why; grow(); button(); save(); }
    if (k === "told") { grow(); turn(x.i); $("by").hidden = false; $("by").textContent = "looks at what came of it"; button(); }
    if (k === "end") { ghosts = []; }
  });
  living = null; ctl = null; awake(false); if (done.unborn) turnsNow = null; else await Promise.race([save(), new Promise(r => setTimeout(r, 1500))]); if (HIDE.includes(done.why)) sample = null; if (done.why === "rate_limited") { resting = Date.now() + 60000; setTimeout(button, 60500); }
  grow(); told = ""; const mine = S.places.filter(p => p.by === done.n && !p.gone && !done.unborn).pop(); now = mine ? Math.min(now, end()) : end(); if (mine) { rest(); go("walk", mine); } else go("all"); fill();
  if (!done.unborn && !done.why) { told = ""; write(cap(done.name) + " is gone", "it left " + things(madeBy(done.n)), "“" + (done.words || done.said[done.said.length - 1]) + "”", hue(done.n)); since = life + 6; hush = life + 12; }
  if (done.why && done.why !== "cancelled") ask(done.unborn ? "Nobody woke" : cap(done.name) + " was cut off", (WHY[done.why] === undefined ? "The connection dropped." : WHY[done.why]) + (done.unborn ? "" : " What it had built stays."), ""); else if (unsaved) ask("This couldn't be saved", "What " + done.name + " built is here until you close the page.", ""); button();
}
let hush = 0; { const t = tell; tell = () => { if (life >= hush || mode === "live") t(); }; }

// ---------------------------------------------------------------------------------------- the builders, in words
function fill() {
  const l = $("lives"); l.replaceChildren(...S.lives.slice().reverse().map(x => { const d = el("div", "life"); d.style.setProperty("--c", css(hue(x.n))); d.append(el("h3", "", cap(x.name))); const made = S.places.filter(p => p.by === x.n && !p.first), helped = S.places.filter(p => p.by !== x.n && p.parts.some(q => q.by === x.n)), mended = S.roads.filter(r => r.by === x.n && r.mended).length; d.append(el("p", "made", "Built " + things(made.map(p => p.name)) + (helped.length ? ". Added to " + things(helped.map(p => p.name)) : "") + (mended ? ". Mended " + (mended === 1 ? "a road" : mended + " roads") : "") + ".")); x.said.filter(Boolean).forEach(t => d.append(el("p", "", "“" + t + "”"))); if (x.words && x.words !== x.said[x.said.length - 1]) d.append(el("p", "last", "“" + x.words + "”")); if (x.state !== "ended") d.append(el("p", "made", x.state === "stopped" ? "It was stopped there." : "It was cut off there.")); if (made.length) { const b = el("button", "", "See " + made[0].name); b.onclick = () => { shutBook(); hush = 0; now = end(); rest(); go("walk", made[0]); }; d.append(b); } return d; }));
  const n = BUILT ? BUILT.lives.length : 0; $("origin").textContent = n ? "The first " + (["", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"][n] || n) + ", eleven to " + rules.nameOf(n) + ", were real AI agents that lived by these same rules before anyone could be woken from this page." : ""; $("given").textContent = rules.wakeText(S, nextName());
}
const shutBook = () => { $("book").hidden = true; $("list").focus(); }; $("list").onclick = () => { fill(); $("book").hidden = false; $("book").scrollTop = 0; $("shut").focus(); }; $("shut").onclick = shutBook; addEventListener("keydown", e => { if (e.key === "Escape") { if (!$("book").hidden) shutBook(); else if (!$("ask").hidden) shutAsk(); } });

if (window.claude && claude.use) {
  const has = n => claude.use(n).catch(() => null); has("sample").then(x => { sample = x; known = true; button(); });
  has("db").then(async d => { store = d; try { await load(); } catch (e) { store = d; setTimeout(() => load().catch(() => {}), 6000); } ready = true; button(); });
} else known = true;
fit(); now = still ? end() : -1; playing = !still; go(still ? "all" : "replay"); icon(); fill();
wake().then(() => { fit(); if (engine) for (let i = 0; i < 40; i++) engine.step({ now, dt: 1 / 30, text: 0, flood: i < 4 ? 0.8 : 0, share: 1 }); before = performance.now(); requestAnimationFrame(frame); });
