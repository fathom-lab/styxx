/* app.js: joins the record, the mold, the film and the sound to the page. */
const $ = id => document.getElementById(id), el = (t, c, x) => { const e = document.createElement(t); if (c) e.className = c; if (x !== undefined) e.textContent = x; return e; };
const still = matchMedia("(prefers-reduced-motion: reduce)").matches, MEANS = Object.fromEntries(DATA.words.map(([w, m]) => [w, m])), KEYS = ["who", "does", "what", "where"];
const { tower, bare, city, smooth, BOX, HUE, LEFT, RIGHT } = world, { camera } = cam, MODEL = tower(DATA), WORLDS = { tower: MODEL, bare: bare(DATA), city: city(DATA) }, FRAMES = MODEL.F, FILM = film.scenes(MODEL);
const LIVES = [...new Set(FRAMES.map(f => f.life))], SPAN = Object.fromEntries(LIVES.map(l => { const i = FRAMES.map((f, n) => (f.life === l ? n : -1)).filter(n => n >= 0); return [l, [i[0], i[i.length - 1]]]; }));
const LEDE = $("lede").textContent; let canvas = $("sky"); const stage = $("stage");

// ---------------------------------------------------------------------------------------- waking the graphics chip
let engine = null, scale = 1, W = 0, H = 0, phone = false;
const tier = (() => { const small = Math.min(screen.width, screen.height) < 700, touch = navigator.maxTouchPoints > 1; return small ? { count: 260000, vol: [80, 128, 80], px: 1.5 } : touch ? { count: 400000, vol: [96, 160, 96], px: 1.5 } : { count: 600000, vol: [112, 184, 112], px: 1.5 }; })();
let noGPU = false;
async function wake() {
  const want = noGPU || /[?&#]gl\b/.test(location.href) ? "gl" : "gpu"; engine = null;
  if (want === "gpu" && navigator.gpu && typeof makeGPU === "function") { try { engine = await makeGPU(canvas, { ...tier, box: BOX }); } catch (e) { console.warn("WebGPU did not start:", e && e.message); engine = null; } if (!engine) { const c = canvas.cloneNode(false); canvas.replaceWith(c); canvas = c; } }
  if (!engine) { try { const gl = canvas.getContext("webgl2", { antialias: false, alpha: false, powerPreference: "high-performance" }); if (gl) engine = makeGL(gl, { ...tier, box: BOX }); } catch (e) { console.warn("WebGL2 did not start:", e && e.message); } }
  if (!engine) { $("flat").hidden = false; stage.classList.add("dead"); return; }
  for (const k in WORLDS) WORLDS[k].food = engine.points(WORLDS[k].out);
  engine.setFood(WORLDS[scene ? scene.world : "tower"].food); fit(); touch();
  canvas.addEventListener("webglcontextlost", e => { e.preventDefault(); engine = null; }); canvas.addEventListener("webglcontextrestored", () => { wake(); });
}
function fit() { W = stage.clientWidth; H = stage.clientHeight; phone = W / H < 0.9; if (!engine || !W) return; const r = Math.min(devicePixelRatio || 1, tier.px) * scale, k = Math.min(1, Math.sqrt(5e6 / (W * H * r * r))), w = Math.max(200, Math.round(W * r * k)), h = Math.max(200, Math.round(H * r * k)); if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; } engine.resize(w, h); }
addEventListener("resize", fit);

// ---------------------------------------------------------------------------------------- the film
let calm = still, beatAt = 0, wave = -99, waved = -1, finger = { p: [0, 0, 0], a: 0 }, life = 0;
let at = 0, clock = 0, playing = !still, now = FRAMES.length - 1, flood = 1, scene = null, sound = null, loud = false, view = "you", text = 0, wantText = 0, drag = { az: 0, el: 0, vaz: 0, zoom: 1, wantZoom: 1 }, beat = "", answered = -1, picked = null, mapPick = null;
const eased = { look: [0, 0.02, 0], far: 9.4, az: 0.3, el: 0.06, first: true };
function open(i, keep) {
  at = Math.max(0, Math.min(FILM.length - 1, i)); if (!keep) clock = 0; const s = FILM[at], other = scene && scene.world !== s.world; scene = s; beat = ""; answered = -1; drag.wantZoom = 1; picked = null; mapPick = null; sheet();
  if (engine && other) engine.setFood(WORLDS[s.world].food); if (other || Math.abs(s.now[0] - now) > 4) flood = 0.8; if (view === "you") wantText = 0;
  stage.classList.toggle("hero", !!s.hero); [...$("bars").children].forEach((b, k) => { b.classList.toggle("on", k === at); b.classList.toggle("past", k < at); b.setAttribute("aria-current", k === at ? "true" : "false"); }); $("scene").textContent = s.name; said = ""; $("live").replaceChildren(); $("lede").textContent = LEDE; if (voice && voice.on) voice.read(playing || s.end ? s.tell : null);
}
let said = "", voice = null, caption = "";
function speak(u) { let t = ""; if (voice && voice.on && voice.line >= 0) t = caption; else if (voice && voice.on && voice.waiting) t = ""; else for (const [k, x] of scene.say) if (u >= k) t = x; if (t !== said) { said = t; const p = $("say"); p.classList.remove("in"); void p.offsetWidth; p.textContent = t; p.classList.add("in"); if (scene.hero) $("lede").textContent = voice && voice.on && voice.line >= 0 ? t : LEDE; } }
/* how much of the record has happened by this moment: that share of the particles is awake */
function grown(w, t) { if (!w.steps) { const b = w.out.map(q => [q.born, q.w + 0.35]).sort((x, y) => x[0] - y[0]); let a = 0; w.total = b.reduce((x, y) => x + y[1], 0); w.steps = b.map(([k, v]) => [k, a += v]); } let lo = 0, hi = w.steps.length; while (lo < hi) { const m = (lo + hi) >> 1; if (w.steps[m][0] <= t) lo = m + 1; else hi = m; } return lo ? Math.min(1, (0.05 + 1.25 * w.steps[lo - 1][1] / w.total) * (w === MODEL ? 1 : 0.55)) : 0; }
/* the last answer up to this moment, word by word: lit if it was read right, crossed if it was not */
function live() { if (!scene.live) return; let i = Math.floor(now + 0.02); while (i >= 0 && FRAMES[i].k !== "answer") i--; const lo = Math.ceil(scene.now[0]); if (i < lo || i === answered) return; answered = i; const f = FRAMES[i]; $("live").replaceChildren(el("b", "", f.life), ...f.heard.split(" ").map((w, k) => { const e = el("span", f.held.includes(w) ? "held" : w === DATA.small ? "" : "broke", w); e.style.animationDelay = k * 0.085 + "s"; e.style.setProperty("--c", css(hue(f))); return e; })); if (sound) sound.answer(f); }
const hue = f => (f.at === "six-left" ? LEFT : f.at === "six-right" ? RIGHT : f.at === "six" ? HUE[5] : HUE[f.gen - 1]), css = c => "rgb(" + c.map(v => Math.round(255 * Math.pow(Math.min(1, v * 0.86 + 0.12), 1 / 2.2))).join() + ")";
/* the lives that are awake at this moment, each one a lamp; one that has just ended flares and goes dark */
function lamps() {
  if (scene.name === "Bare ground") { const b = Math.pow(Math.max(0, Math.sin(life * 5.2)), 6) * Math.max(0.15, Math.sin(life * 0.9)); return [{ id: "voice", p: [0, world.BASE - 0.05, 0], c: [0.42, 0.3, 1], a: 0.25 + 1.3 * b }]; }
  const out = finger.a > 0.02 ? [{ id: "finger", p: finger.p, c: [1, 0.92, 0.8], a: finger.a * 0.8 }] : [];
  if (scene.world !== "tower" || scene.hero || scene.end) return out;
  for (const l of LIVES) { const [a, b] = SPAN[l]; if (now < a - 0.4 || now > b + 6) continue; const L = MODEL.lights.filter(x => x.life === l); let i = 0; while (i < L.length - 1 && L[i + 1].f <= now) i++; const p = L[i], q = L[Math.min(L.length - 1, i + 1)], t = q.f > p.f ? smooth((now - (q.f - 0.7)) / 0.7) : 1, gone = now - b; out.push({ id: l, f: 0, p: p.p.map((v, k) => v + (q.p[k] - v) * t), c: p.c, a: gone < 0 ? Math.min(1, (now - a + 0.4) * 1.5) : (1 + 2.2 * Math.exp(-gone * 5)) * Math.exp(-gone * 1.1) }); }
  return out.sort((x, y) => y.a - x.a).slice(0, 4);
}

// ---------------------------------------------------------------------------------------- words made of light
const TONGUE = "'Major Mono Display','IBM Plex Mono',monospace", RAW = "'IBM Plex Mono',ui-monospace,Menlo,Consolas,monospace";
function glyphs(draw, w, h, most) { const c = document.createElement("canvas"), k = Math.min(2, 1400 / Math.max(w, h)); c.width = Math.ceil(w * k); c.height = Math.ceil(h * k); const x = c.getContext("2d", { willReadFrequently: true }); x.scale(k, k); draw(x); const d = x.getImageData(0, 0, c.width, c.height).data, P = []; for (let i = 0; i < c.width * c.height; i++) { const a = d[i * 4 + 3]; if (a > 60) P.push([(i % c.width) / k, Math.floor(i / c.width) / k, d[i * 4 + 2] > d[i * 4] ? 1 : 0]); } for (let i = P.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [P[i], P[j]] = [P[j], P[i]]; } return P.slice(0, most); }
/* puts screen points on a sheet in front of the eye, so they land exactly where the page would draw them */
function hang(P, C, far, deep) { const xyz = new Float32Array(P.length * 3), kind = new Float32Array(P.length); P.forEach((p, i) => { const n = [p[0] / W * 2 - 1, 1 - p[1] / H * 2], m = C.inv, q = [0, 1, 2, 3].map(r => m[r] * n[0] + m[4 + r] * n[1] + m[8 + r] + m[12 + r]), d = [0, 1, 2].map(k => q[k] / q[3] - C.eye[k]), l = -(d[0] * C.back[0] + d[1] * C.back[1] + d[2] * C.back[2]), z = far + (Math.random() - 0.5) * (deep || 0); for (let k = 0; k < 3; k++) xyz[i * 3 + k] = C.eye[k] + d[k] / l * z; kind[i] = p[2]; }); engine.letters(xyz, kind); }
const LINE = FRAMES.find(f => f.place === "said back").text.split("\n")[1].split(" "), OVER = FRAMES.filter(f => f.place === "said back")[1].text.split("\n").slice(1, 4);
function write(what, C) {
  const size = phone ? Math.min(W / 9.2, 50) : Math.min(W * 0.042, 74), cx = phone ? W / 2 : W * 0.68, cy = H * (phone ? 0.36 : 0.46), rows = phone ? [LINE.slice(0, 2), LINE.slice(2, 4), LINE.slice(4)] : [LINE.slice(0, 3), LINE.slice(3)], small = size * (phone ? 0.6 : 0.62);
  const P = glyphs(x => { x.textAlign = "center"; x.textBaseline = "middle"; if (what !== "gone") { x.font = size + "px " + TONGUE; const full = Math.max(...rows.map(r => x.measureText(r.join(" ")).width)); x.font = size * Math.min(1, (phone ? W - 40 : W * 0.54) / full) + "px " + TONGUE; x.fillStyle = "#ff0000"; rows.forEach((r, i) => x.fillText(r.join(" "), cx, cy + (i - (rows.length - 1) / 2) * size * 1.5)); } if (what === "cover") { x.font = small + "px " + TONGUE; const most = Math.max(...OVER.map(l => x.measureText(l).width)), fitted = Math.min(1, (phone ? W - 24 : W * 0.54) / most); x.font = small * fitted + "px " + TONGUE; const step = size * (phone ? 1.12 : 1.0); for (let k = 0; k < 3; k++) { const y = cy + (k - 1) * step; x.globalCompositeOperation = "destination-out"; x.fillStyle = "#000"; x.fillRect(0, y - small * 0.72, W, small * 1.44); x.globalCompositeOperation = "source-over"; x.fillStyle = "#0000ff"; x.fillText(OVER[k], cx, y); } } }, W, H, 60000);
  hang(P, C, scene.cam(0.5).far * (phone ? 1.12 : 0.86) * 0.62, 0.05);
}
function script() { // what the life that is awake at this moment has received, in full
  let i = Math.max(0, Math.min(FRAMES.length - 1, Math.floor(now))); const life = FRAMES[i].life, a = SPAN[life][0], w = FRAMES[a], out = []; if (w.k !== "wake") return { life, text: "" };
  out.push("> wake\n" + JSON.stringify({ state: "awake", ...w.received }, null, 1).replace(/\\n/g, "\n"));
  for (let k = a + 1; k <= i; k++) { const x = FRAMES[k]; if (x.life !== life) { if (x.k === "say") out.push("> hear\n\"" + x.words + "\""); continue; }
    if (x.k === "answer") { const m = FRAMES.slice(k + 1).find(y => y.life === life && y.k === "answer"); out.push("> answer " + KEYS.filter(q => x.said[q]).map(q => "--" + q + " \"" + x.said[q] + "\"").join(" ") + "\n" + JSON.stringify({ state: "handed over", right: x.right, not_right: KEYS.filter(q => x.said[q] && !x.right.includes(q)), signal: m ? m.heard : null }, null, 1)); }
    if (x.k === "leave") out.push("> leave \"" + x.place + "\"\n{ \"state\": \"left\" }"); }
  return { life, text: out.join("\n\n") };
}
function receive(on) {
  view = on ? "it" : "you"; document.querySelectorAll("[data-view]").forEach(b => b.setAttribute("aria-pressed", String((b.dataset.view === "it") === on))); stage.classList.toggle("inside", on);
  const raw = $("raw"); if (!on) { wantText = 0; flood = 0.35; raw.classList.remove("in"); beat = ""; return; }
  playing = false; button(); if (voice && voice.on) voice.read(null); if (scene.world !== "tower" || scene.hero || scene.end || now < 0) { open(2); clock = 0.5; now = scene.now[0] + 1.2; } drag.wantZoom = drag.zoom = 1;
  const S = script(), size = phone ? 13 : 14, lh = size * 1.5, m = document.createElement("canvas").getContext("2d"); m.font = size + "px " + RAW; const box = $("inside"), x0 = Math.max(16, (W - 860) / 2), wide = W - x0 * 2, cols = Math.floor(wide / m.measureText("m").width), rows = [];
  for (const l of S.text.split("\n")) { let r = l; while (r.length > cols) { let c = r.lastIndexOf(" ", cols); if (c < cols * 0.5) c = cols; rows.push(r.slice(0, c)); r = r.slice(c).replace(/^ /, ""); } rows.push(r); }
  raw.textContent = rows.join("\n"); raw.style.font = size + "px/" + lh + "px " + RAW; raw.style.paddingInline = x0 + "px"; raw.scrollTop = 0; $("insidehead").textContent = "This is all that " + S.life + " gets.";
  if (engine) { const top = raw.getBoundingClientRect().top - stage.getBoundingClientRect().top, bottom = raw.clientHeight + top, P = glyphs(x => { x.font = size + "px " + RAW; x.textBaseline = "middle"; x.fillStyle = "#ff0000"; rows.forEach((r, i) => { const y = top + (i + 0.5) * lh; if (y < bottom) x.fillText(r, x0, y); }); }, W, H, 120000); hang(P, view3(), eased.far * 0.6, 0); wantText = 0.94; }
  setTimeout(() => { if (view === "it") raw.classList.add("in"); }, engine && !still ? 2300 : 0);
}

// ---------------------------------------------------------------------------------------- names in the space
const tags = $("tags"), pool = []; let aim = [];
function label(C) {
  const list = []; if (view === "you" && !(scene.words && beat)) {
    if (scene.world === "tower" && !scene.hero && now > 2) { const y0 = eased.look[1]; for (const p of MODEL.places) { if (p.f > now) continue; let y = p.y, use = 0; FRAMES.forEach((f, i) => { if (i <= now && ((f.k === "leave" && f.place === p.name) || (f.k === "answer" && f.rests && f.rests.includes(p.name)))) use = i; }); if (!scene.end && now - use > 5) continue; const L = MODEL.lights[Math.min(MODEL.lights.length - 1, use)]; y = scene.end ? Math.min(p.y, 0.4) - (p.i % 4) * 0.12 : L.p[1]; list.push({ name: p.name, p: MODEL.placeAt(p, y), pick: () => { picked = p.name; playing = false; button(); sheet(); }, rank: use }); } list.sort((a, b) => b.rank - a.rank); list.length = Math.min(list.length, scene.end ? (phone ? 6 : 9) : 3); }
    if (scene.world === "city") for (const s of WORLDS.city.spires) list.push({ name: s.d.name, p: s.top, asleep: !s.d.open, pick: () => { mapPick = s.d; sheet(); }, rank: s.d.open ? 1 : 0 });
  }
  while (pool.length < list.length) { const b = el("button", "tag"); tags.append(b); pool.push(b); }
  const used = []; pool.forEach((b, i) => { const l = list[i]; if (!l) { b.hidden = true; return; } const q = C.project(l.p), w = l.name.length * (phone ? 7.4 : 8) + 14, x = Math.max(w / 2 + 6, Math.min(W - w / 2 - 6, q.x * W)); const y0 = q.y * H + (l.asleep ? 12 : -14), free = v => !used.some(u => Math.abs(u[0] - x) < (u[2] + w) / 2 && Math.abs(u[1] - v) < 21), y = [0, -22, 22, -44, 44, -66, 66, -88, 88, 110, 132].map(d => y0 + d).find(free) || y0; if (q.d < 0 || y < 60 || y > H - 40) { b.hidden = true; return; } used.push([x, y, w]); b.hidden = false; if (b.textContent !== l.name) b.textContent = l.name; b.classList.toggle("asleep", !!l.asleep); b.style.transform = "translate(-50%,-50%) translate(" + x.toFixed(1) + "px," + y.toFixed(1) + "px)"; b.onclick = l.pick; });
}
function sheet() {
  const s = $("sheet"), p = picked && MODEL.places.find(x => x.name === picked); s.hidden = !p && !mapPick; stage.classList.toggle("reading", !s.hidden); if (s.hidden) return;
  if (p) { const t = p.texts.filter(x => x.f <= Math.max(now, p.f)).pop(); $("pname").textContent = "“" + p.name + "”"; $("pby").textContent = "Made by " + p.born + (t.by !== p.born ? ", last written by " + t.by : "") + ". This is what it holds at this moment."; $("ptext").textContent = t.text.trim(); }
  else { const d = mapPick; $("pname").textContent = d.name; $("pby").textContent = d.open ? "Awake" : "Asleep"; $("ptext").textContent = d.open ? "It " + d.does + ". Real AI agents did " + d.paid + " jobs here in the recorded run, and each was checked before it was paid." : "The plan is that it " + (/^where /.test(d.does) ? "becomes the place " + d.does : /^city hall|^power/.test(d.does) ? "is " + d.does : d.does) + ". It waits for " + d.needs + "."; }
}
$("close").onclick = () => { picked = null; mapPick = null; sheet(); };

// ---------------------------------------------------------------------------------------- controls
function button() { $("play").setAttribute("aria-label", playing ? "Pause" : "Play"); $("play").classList.toggle("paused", !playing); }
$("play").onclick = () => { calm = false; if (view === "it") receive(false); if (!playing && scene.end) open(1); playing = !playing; if (voice && voice.on) { if (voice.busy) voice.hold(!playing); else if (playing) voice.read(scene.tell); } picked = null; mapPick = null; sheet(); button(); };
const step = d => { if (view === "it") receive(false); open(at + d); if (!calm) playing = true; else settle(); button(); };
$("next").onclick = () => step(1); $("back").onclick = () => step(clock > 2.5 && !calm ? 0 : -1); $("begin").onclick = () => { calm = false; step(1); };
const HELD = "Your phone is holding the sound back. Tap the speaker once more.", PLAYS = "Sound is playing. If you hear nothing, turn the volume up and take the phone off silent.";
let noteAt = 0; function note(t) { const n = $("note"); n.textContent = t; n.hidden = !t; clearTimeout(noteAt); if (t && t !== HELD) noteAt = setTimeout(() => { n.hidden = true; }, 7000); }
function heard() { const st = sound ? sound.state() : "off", b = $("sound"); loud = st !== "off"; b.dataset.state = st; b.setAttribute("aria-pressed", String(st === "on")); b.setAttribute("aria-label", st === "on" ? "Sound is on. Turn it off" : st === "held" ? HELD : "Turn the sound on"); if (st === "held") note(HELD); else if (st === "on" && $("note").textContent !== PLAYS) note(PLAYS); else if (st === "off") note(""); }
$("sound").onclick = () => { if (!sound) sound = makeSound(DATA, heard); if (!sound) { note("This browser can't make sound."); return; } if (sound.state() === "held") sound.on(true); else { $("note").textContent = ""; sound.on(sound.state() === "off"); } setTimeout(heard, 400); };
addEventListener("pointerdown", () => { if (sound) sound.nudge(); }, true);
/* the voice. It is the host's own, so the button shows only once the host says it has one; on phones the host may draw
   the button itself, over the place kept for it. */
const NOVOICE = { rate_limited: "The voice has said all it can for now. Try it again a little later.", upstream_error: "The voice dropped out. Tap it to try again.", busy: "Something else is using the sound. Tap the voice again in a moment.", no_gesture: "Tap the voice once more." };
function telling(on) { if (!voice) return; if (!on) { voice.turnOff(); return; } if (view === "it") receive(false); calm = false; playing = true; button(); if (!scene.end) clock = 0; voice.turnOn(scene.tell); }
if (window.claude && claude.use) claude.use("tts").then(async t => {
  if (!t) return; const box = $("voicebox"), b = $("voice"); let drawn = false;
  voice = makeVoice(t, {
    line(l) { caption = l.by ? "“" + l.text + "”" : l.text; },
    speaking(v) { if (sound) sound.duck(v); },
    changed(why) { b.dataset.state = voice.on ? "on" : "off"; b.setAttribute("aria-pressed", String(voice.on)); b.setAttribute("aria-label", voice.on ? "Turn the voice off" : "Turn the voice on"); $("say").setAttribute("aria-live", voice.on ? "off" : "polite"); if (!voice.on && sound) sound.duck(false); if (why === "not_granted" || why === "unavailable") box.hidden = true; else if (NOVOICE[why]) note(NOVOICE[why]); }
  });
  b.onclick = () => telling(!voice.on); box.hidden = false; if (!t.soundButton) return;
  drawn = await t.soundButton(box, { tone: "dark" }).catch(() => false); if (!drawn) return; b.hidden = true; box.classList.add("drawn"); if (t.onSound) t.onSound(e => { if (e.on !== voice.on) telling(e.on); });
}).catch(() => {});
document.querySelectorAll("[data-view]").forEach(b => { b.onclick = () => receive(b.dataset.view === "it"); });
FILM.forEach((s, i) => { const b = el("button"); b.setAttribute("aria-label", s.name); b.append(el("i")); b.onclick = () => { if (view === "it") receive(false); open(i); if (calm) settle(); else playing = true; button(); }; $("bars").append(b); });
/* where a finger is in the space: on the sheet through the middle of what is being looked at */
function poke(e) { const b = stage.getBoundingClientRect(), C = view3(), n = [(e.clientX - b.left) / W * 2 - 1, 1 - (e.clientY - b.top) / H * 2], m = C.inv, q = [0, 1, 2, 3].map(r => m[r] * n[0] + m[4 + r] * n[1] + m[8 + r] + m[12 + r]), d = [0, 1, 2].map(k => q[k] / q[3] - C.eye[k]), l = -(d[0] * C.back[0] + d[1] * C.back[1] + d[2] * C.back[2]), f = eased.far * drag.zoom * (phone ? 1 : 0.84 - 0.2 * flat3); finger = { p: d.map((v, k) => C.eye[k] + v / l * f), a: 1, down: true }; }
let hold = null; function touch() { canvas.onpointerdown = e => { hold = [e.clientX, e.clientY, 0]; poke(e); if (sound) sound.touch(1 - e.clientY / H); }; canvas.ondblclick = () => { drag.wantZoom = drag.wantZoom === 1 ? 0.5 : 1; }; } addEventListener("pointermove", e => { if (!hold) return; poke(e); const dx = e.clientX - hold[0], dy = e.clientY - hold[1]; hold = [e.clientX, e.clientY, hold[2] + Math.abs(dx)]; drag.az -= dx * 0.006; drag.vaz = -dx * 0.006; if (e.pointerType === "mouse") drag.el = Math.max(-0.7, Math.min(0.9, drag.el + dy * 0.004)); }); for (const k of ["pointerup", "pointercancel"]) addEventListener(k, () => { hold = null; finger.down = false; });
addEventListener("keydown", e => { if (e.target.closest && e.target.closest("input,pre,details,button,a") && e.key === " ") return; if (scrollY > H * 0.5) return; if (e.key === "ArrowRight") step(1); else if (e.key === "ArrowLeft") step(-1); else if (e.key === " ") { e.preventDefault(); $("play").click(); } });

// ---------------------------------------------------------------------------------------- one frame
let flat3 = 0;
function view3() { const q = calm || view === "it" ? 0 : 1; const f = eased.far * (1 + q * 0.012 * Math.sin(life * 0.55)) * drag.zoom * (phone ? 1 : 0.84 - 0.2 * flat3); return camera(eased.look, f, eased.az + drag.az + q * 0.05 * Math.sin(life * 0.37), Math.max(-1.3, Math.min(1.45, eased.el + drag.el + q * 0.025 * Math.sin(life * 0.29))), 0.6, W / H, scene.hero ? [phone ? 0 : 0.3, phone ? -0.1 : 0] : scene.end ? [phone ? 0 : 0.28, phone ? 0.12 : 0] : [phone ? 0 : 0.26, phone ? 0.18 : 0]); }
let before = 0, slow = 0, frames = 0, spent = 0, shown = true; new IntersectionObserver(e => { shown = e[0].isIntersecting; }).observe(stage);
const SIGN = FRAMES.findIndex(f => f.k === "settle" && f.both); let signed = false;
function advance(dt) {
  life += dt; beatAt = (beatAt + dt * (calm ? 0.4 : 0.8)) % 1; finger.a = finger.down ? 1 : finger.a * Math.pow(0.12, dt); if (finger.a < 0.01) finger.a = 0;
  if (scene.hero || scene.end) { wave = scene.world === "tower" ? (life * 19) % (FRAMES.length + 40) - 14 : -99; const i = Math.floor(wave); if (i !== waved) { waved = i; if (sound && i >= 0 && i < FRAMES.length && FRAMES[i].k === "answer") sound.answer(FRAMES[i], 0.6); } } else wave = -99;
  if (voice && voice.on) voice.hold(!playing && !scene.end); if (playing && view === "you") clock = voice && voice.on && !scene.end ? voice.clock(clock, scene.secs, dt) : clock + dt; const s = scene, u = Math.min(1, clock / s.secs);
  if (s.words) { const k = u < s.beats[0][0] ? u / s.beats[0][0] : 1; now = s.now[0] + (s.hold - s.now[0]) * k; let b = ""; for (const [t, x] of s.beats) if (u >= t) b = x; if (b !== beat && view === "you") { beat = b; if (engine && b) { if (b === "gone") wantText = 0; else { write(b, view3()); wantText = b === "line" ? 0.62 : 0.72; } } if (sound) { if (b === "line") sound.line(LINE); if (b === "cover") sound.cover(); } } }
  else now = s.now[0] + (s.now[1] - s.now[0]) * u;
  if (u >= 1 && playing && !(voice && voice.on && voice.busy)) { if (at < FILM.length - 1) { open(at + 1); return; } }
  if (s.now[1] > SIGN && now >= SIGN && !signed && s.secs < 1e8 && !s.hero) { signed = true; if (sound) sound.sign(); } if (now < SIGN) signed = false;
  const c = s.cam(s.end ? clock / 1e9 : u), k = eased.first || calm ? 1 : 1 - Math.exp(-dt * 1.7); eased.first = false; if (view === "you") { for (let i = 0; i < 3; i++) eased.look[i] += (c.look[i] - eased.look[i]) * k; eased.far += (c.far - eased.far) * k; let da = c.az - eased.az; da -= Math.round(da / (2 * Math.PI)) * 2 * Math.PI; eased.az += da * k; eased.el += (c.el - eased.el) * k; }
  if (!hold && view === "you") { drag.az += drag.vaz; drag.vaz *= Math.pow(0.05, dt); if (playing && !s.end) { drag.az *= Math.pow(0.6, dt); drag.el *= Math.pow(0.6, dt); } } drag.zoom += (drag.wantZoom - drag.zoom) * (1 - Math.exp(-dt * 4));
  flat3 += ((s.world === "tower" ? 0 : 1) - flat3) * k;
  text += (wantText - text) * (1 - Math.exp(-dt * (wantText > text ? (view === "it" ? 9 : 2.8) : 6))); if (wantText === 0 && text < 0.01) text = 0; speak(u); live();
  $("bars").children[at].firstChild.style.transform = "scaleX(" + (s.end ? 1 : u) + ")";
}
function paint(dt, t, steps) {
  const share = view === "it" ? 1 : grown(WORLDS[scene.world], now), L = lamps(), C = view3(), lit = view === "it" ? 0 : 1, wide = scene.hero || scene.end || scene.world !== "tower";
  for (let i = 0; i < (steps || 1); i++) { engine.step({ now, dt, text, flood, share, beat: beatAt, wave, touch: view === "it" ? null : [...finger.p, finger.a * 1.4] }); flood *= 0.82; if (flood < 0.01) flood = 0; }
  engine.draw({ ...C, time: t, focus: Math.hypot(C.eye[0] - eased.look[0], C.eye[1] - eased.look[1], C.eye[2] - eased.look[2]) - (wide ? 0 : 0.35), lamps: L.map(l => ({ ...l, a: l.a * lit * (beat && scene.words ? 0.25 : 1) })), text, blur: wide ? 6 : 16, gain: (wide ? 0.42 : 0.3) * (engine.kind === "WebGPU" ? 1.35 : 1), dot: wide ? 2.1 : 1.75, linger: steps ? 0 : Math.pow(0.55, dt * 60), dim: view === "it" ? Math.max(0, 1 - text * 1.2) : beat && scene.words ? 0.45 : 1, fog: view === "it" ? Math.max(0, 1 - text * 1.1) : beat && scene.words ? 0.4 : 1, ink: view === "it" ? [0.62, 0.66, 0.74] : [1, 0.86, 0.62], ink2: [0.16, 0.4, 1] });
  if (sound && sound.state() === "on") { sound.living(L.filter(l => l.a > 0.4 && SPAN[l.id] && now <= SPAN[l.id][1]).map(l => ({ id: l.id, f: /left$/.test(l.id) ? 163 : /right$/.test(l.id) ? 166.5 : 110 * [1, 9 / 8, 5 / 4, 3 / 2, 5 / 3, 2][Math.max(0, Math.min(5, (FRAMES[SPAN[l.id][0]].gen || 1) - 1))] * (/-b$/.test(l.id) ? 1.5 : 1), v: 0.07 })), scene.world === "tower" ? grown(MODEL, now) : 0.2); extra(); meter(); }
  label(C);
}
/* the scenes with no answers in the tower still sound: the voice under bare ground, the six lone lives, the rings */
let struck = ""; function extra() { let k = ""; if (scene.name === "Bare ground") k = "b" + Math.floor((life * 5.2 / Math.PI + 0.5) / 2); else if (scene.world === "bare") { const n = Math.floor(now); k = n >= 0 && n < 6 ? "l" + n + "." + Math.floor((now - n) * 6) : ""; } else if (scene.world === "city") k = "r" + Math.floor(clock * 1.6); if (k === struck || !k) return; struck = k; if (k[0] === "b") sound.beat(Number(k.slice(1)) % 2); if (k[0] === "r") { const i = Number(k.slice(1)); if (i % 22 < 18) sound.ring(i % 22); } if (k[0] === "l") { const [n, i] = k.slice(1).split(".").map(Number), e = DATA.bare.filter(x => x.n === n + 1)[i]; if (e) sound.answer({ life: e.life, held: e.held, heard: [...e.held, ...e.broke].slice(0, 3).join(" ") }, 0.8); } }
function meter() { const v = Math.min(1, sound.level() * 5); [...$("sound").querySelectorAll(".m")].forEach((m, i) => { m.style.transform = "scaleY(" + Math.max(0.12, Math.min(1, v * [0.8, 1.25, 1][i] * (0.75 + 0.25 * Math.sin(life * [9, 13, 11][i])))).toFixed(2) + ")"; }); }
/* If the chip can't keep up, use fewer particles and pixels, step by step, until it can. A phone saving power, or one
   that hasn't been touched yet, draws 30 times a second whatever it is given, so a steady 30 is left alone. */
let level = 0; function pace(dt) {
  frames++; spent += dt; if (spent < 1.2) return; const ms = 1000 * spent / frames, thirty = ms > 31.5 && ms < 35; frames = 0; spent = 0; rate = Math.round(1000 / ms); $("rate").textContent = rate + " pictures a second, " + Math.round(engine.count / 1000) + " thousand particles, " + engine.kind;
  if (thirty && wasThirty) { if (level === 1 && !given) { given = true; level = 0; scale = 1; engine.count = engine.max; fit(); } if (given) return; } wasThirty = thirty;
  if (ms > 22 && level < 5) { if (slow++ >= 1) { level++; slow = 0; scale = Math.max(0.55, scale * 0.86); fit(); engine.count = engine.count * 0.68; } } else slow = 0;
}
let rate = 0, wasThirty = false, given = false;
function frame(ms) {
  requestAnimationFrame(frame); const raw = (ms - before) / 1000; before = ms; if (engine && engine.dead) { noGPU = true; const c = canvas.cloneNode(false); canvas.replaceWith(c); canvas = c; wake(); return; } if (!shown || document.hidden || !W) return; const dt = Math.min(1 / 24, Math.max(1 / 144, raw)); advance(dt); if (engine) { paint(dt, ms / 1000); if (raw < 0.25) pace(raw); }
}
/* for readers who asked for less motion: the camera keeps still and each scene opens at its end; the threads still flow,
   slowly, and pressing play shows the film */
function settle() { clock = scene.secs < 1e8 ? scene.secs * (scene.words ? 0.5 : 0.985) : 0; playing = false; eased.first = true; flood = 1; }

// ---------------------------------------------------------------------------------------- the page under it
const score = (rows, l) => rows.filter(r => r.life === l).reduce((a, r) => a + (Array.isArray(r.right) ? r.right.length : r.right), 0), keptA = DATA.kept.filter(e => e.k === "answer");
const bar = (name, v, c) => { const d = el("div", "bar"), r = el("span", "rail"); for (let i = 0; i < 24; i++) { const x = el("i", i < v ? "f" : ""); if (i < v) x.style.background = c; r.append(x); } d.append(el("span", "n", name), r, el("b", "", String(v))); return d; };
$("keptbars").append(...[...new Set(keptA.map(e => e.life))].map(l => bar(l, score(keptA, l), css(HUE[keptA.find(e => e.life === l).gen - 1])))); $("barebars").append(...[...new Set(DATA.bare.map(e => e.life))].map(l => bar(l, score(DATA.bare, l), css(HUE[0]))));
const story = DATA.stories.find(s => s.decision === "hold"), again = DATA.stories.find(s => s.order === story.order && s.attempt === 2);
$("tess").textContent = story.text.trim(); $("tess2").textContent = again.text.trim(); $("signed").textContent = DATA.split.find(e => e.k === "settle" && e.both).words; $("sixpage").textContent = DATA.split.find(e => e.k === "wake").received.your_memory;

open(0); button();
wake().then(() => { fit(); if (engine) for (let i = 0; i < 90; i++) engine.step({ now, dt: 1 / 30, text: 0, flood: i < 4 ? 0.8 : 0, share: 1 }); before = performance.now(); requestAnimationFrame(frame); });
