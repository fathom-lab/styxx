/* ride.js: going through the city by following a thought. Goes into app.js. travel.js finds the way */
let trip = null; const GROW = 3.4, OVERALL = 1.05;
function pickPage() { // where to
  if (living) return; playing = false; now = end(); icon(); if (mode !== "log" && mode !== "all") go("log"); $("go").hidden = false; foot(); const C = corpus();
  $("seeds").replaceChildren(...travel.common(C, S, 5, S.day + Math.floor(life / 20)).map(w => { const b = el("button", "pill", w); b.onclick = () => follow(w); return b; }));
  $("faces").replaceChildren(...(S.residents || []).map(r => { const q = C.of(100 + r.id), b = el("button", "face", r.name); b.style.setProperty("--c", css(hue(100 + r.id))); b.prepend(el("i")); b.onclick = () => rideTo(q); b.disabled = !q; return b; })); $("nowhere").textContent = "";
}
const shutPick = () => { $("go").hidden = true; foot(); };
/* everywhere somebody said it */
function follow(t) {
  if (living) return; const C = corpus(), h = travel.find(C, t, 5); $("thought").value = ""; $("thought").blur();
  if (!h.length) { if ($("go").hidden) pickPage(); $("nowhere").replaceChildren("Nobody here has said anything near that. "); const b = el("button", "word", "Ask them about it"); b.onclick = () => { shutPick(); askPage(); $("yours").value = t; }; if (sample) $("nowhere").append(b); $("thought").value = t; return; }
  depart(h.map(x => ({ p: x.s.p, s: x.s, marks: [...x.m] })), String(t).trim().slice(0, 40));
}
const rideTo = q => { if (q && !living) depart([{ p: q }], ""); };
function depart(stops, word) { // the mould gets its meals, and the picture goes up to watch it grow
  shutBook(); $("go").hidden = true; const from = trip && trip.phase === "go" && trip.leg ? nearest(eased.look) : visit && !visit.shared && visit.gone === undefined ? visit : S.places[0], T = travel.trip(S, home.reach(S), from, stops); playing = false; icon(); ghosts = [];
  trip = { word, from, stops: T.order, legs: T.legs, G: T.G, i: -1, phase: "grow", t: 0, leg: null, first: T.order[0] }; visit = null; mode = "ride"; since = life; drag.want = 1; drag.az = drag.el = drag.vaz = 0; now = end(); trip.pts = T.legs.length ? mould(trip) : null; grow(); if (still || !T.legs.length) stopAt(0); tellRide(); foot(); rest();
}
const nearest = q => open().filter(p => !p.shared).sort((a, b) => Math.hypot(spot(a)[0] - q[0], spot(a)[2] - q[2]) - Math.hypot(spot(b)[0] - q[0], spot(b)[2] - q[2]))[0];
/* every way the mould tried, as points of light: each comes when the growth gets there, and goes when it dies back */
function mould(T) {
  const out = [], G = T.G, N = S.events.length + 1.5, o = T.from, R = travel.ROUNDS, on = new Set(T.legs.flatMap(l => l.over)), gold = [1, 0.8, 0.42], pale = [0.55, 0.75, 0.95];
  G.E.forEach((e, i) => { const a = G.N[e.a], b = G.N[e.b], d = Math.hypot((a.x + b.x) / 2 - o.x, (a.z + b.z) / 2 - o.z) / home.reach(S), born = N + Math.min(1.5, d * 0.62); let k = e.was.findIndex((v, j) => j > 4 && v < travel.THIN * 3); const lives = k < 0 || on.has(e), dies = lives ? 1e9 : Math.max(born + 0.45, N + 1.2 + k / R * 2.6), w = on.has(e) ? 2 : lives ? 0.9 : 0.5, n = on.has(e) ? 2 : 1, [f, t] = Math.hypot(a.x - o.x, a.z - o.z) < Math.hypot(b.x - o.x, b.z - o.z) ? [a, b] : [b, a]; for (let j = 0; j < n; j++) world.line(out, spot(f, 0.14), spot(t, 0.14), { seed: (i * 0.37 + j * 0.31) % 1, born, takes: 0.4, dies, w, c: on.has(e) ? gold : lives ? gold : pale, wob: 0.014, gap: lives ? 0.012 : 0.022 }); }); return out;
}
/* a point of the way, `u` of it done, and a little above the ground */
function along(l, u) { const P = l.P, d = Math.max(0, Math.min(1, u)) * l.long; let i = 1; while (i < P.length - 1 && l.D[i] < d) i++; const a = l.D[i - 1], k = (d - a) / Math.max(1e-6, l.D[i] - a); return [P[i - 1][0] + (P[i][0] - P[i - 1][0]) * k, P[i - 1][2] + (P[i][2] - P[i - 1][2]) * k]; }
function setOff() { // the next leg
  const k = trip.i + 1, to = trip.stops[k], L = trip.legs.find(l => l.to === to); if (!to) return; if (!L || still) { stopAt(k); return; } const P = L.line.map(q => spot({ x: q[0], z: q[1] }, 0)), D = [0]; for (let i = 1; i < P.length; i++) D.push(D[i - 1] + Math.hypot(P[i][0] - P[i - 1][0], P[i][2] - P[i - 1][2])); const long = D[D.length - 1]; trip.leg = { P, D, long, takes: Math.max(2.6, Math.min(7, long / 0.42)), k }; trip.phase = "go"; trip.t = 0; drag.az = drag.el = drag.vaz = 0; if (visit) { visit = null; grow(); } tellRide(); foot();
}
function stopAt(k) { trip.i = k; trip.phase = "stop"; trip.t = 0; trip.leg = null; visit = trip.stops[k].p; since = life; face = visit.first ? aim(visit) : eased.az; if (still) face = aim(visit); told = ""; grow(); tellRide(); foot(); rest(); }
function rideOn(dt) { trip.t += dt; if (trip.phase === "grow") { now = S.events.length + 1.5 + Math.min(trip.t, GROW + 1); if (trip.t > GROW) setOff(); } else if (trip.phase === "go" && trip.t >= trip.leg.takes) stopAt(trip.leg.k); }
/* where the eye is: high up while it grows, on the thread while you ride, and round the place when you get there */
function rideView() {
  const T = trip; if (T.phase === "grow") { const P = [T.from, ...T.stops.map(s => s.p)].map(p => spot(p)), c = [0, 2].map(k => (Math.min(...P.map(q => q[k])) + Math.max(...P.map(q => q[k]))) / 2), r = Math.max(0.5, ...P.map(q => Math.hypot(q[0] - c[0], q[2] - c[1]))); return { look: [c[0], 0.05, c[1]], far: Math.min(8.6, Math.max(4.6, (phone ? 4.6 : 2.9) * r + 1.8)), el: OVERALL, az: eased.az + 0.12, fov: 0.6, k: 1.7 }; }
  if (T.phase === "go") { const l = T.leg, u = world.smooth(Math.min(1, T.t / l.takes)), a = along(l, u), b = along(l, Math.min(1, u + 0.42 / l.long)), e = [a[0], 0.15, a[1]], f = [b[0], 0.13, b[1]], d = Math.hypot(e[0] - f[0], e[2] - f[2]), rise = Math.min(1, T.t / 0.9); if (d > 0.06) T.turn = Math.atan2(e[0] - f[0], e[2] - f[2]); return { look: f, far: Math.max(0.3, d), el: 0.1, az: T.turn === undefined ? eased.az : T.turn, fov: 1.05, k: 1.2 + 4.6 * rise * rise }; } return null;
}
const rideLamps = () => { const T = trip, out = []; if (T.phase === "go") { const u = world.smooth(Math.min(1, T.t / T.leg.takes)), q = along(T.leg, Math.min(1, u + 0.5 / T.leg.long)); out.push({ p: [q[0], 0.11, q[1]], c: [1, 0.86, 0.55], a: 0.2 }); } T.stops.slice(T.phase === "stop" ? T.i + 1 : Math.max(0, T.i + 1)).slice(0, 3).forEach(s => out.push({ p: spot(s.p, top(s.p) + 0.5), c: hue(s.s ? s.s.by : s.p.by), a: T.phase === "grow" ? Math.min(1, T.t) * (0.8 + 0.2 * Math.sin(life * 3)) : 0.6 })); return out; };
/* what it says while you're on the way, and what was said there when you arrive */
function tellRide() {
  const T = trip, n = T.stops.length, C = corpus(); $("near").replaceChildren(); const s = T.stops[T.phase === "stop" ? T.i : T.phase === "go" ? T.leg.k : 0], who = s.s ? s.s.who : nameOf(s.p.by);
  if (T.phase !== "stop") { const k = [...new Set(T.stops.map(x => (x.s ? x.s.who : nameOf(x.p.by))))]; stage.style.setProperty("--c", "var(--cool)"); $("whole").hidden = true; if (T.phase === "grow") write(T.word ? "“" + T.word + "”" : cap(s.p.name), "", T.word ? things(k) + (k.length > 1 ? " have" : " has") + " said something near it. A slime mould is finding the way there." : "A slime mould is finding the way there."); else write(cap(s.p.name), "", (s.p.home !== undefined ? "where " + nameOf(s.p.by) + " lives" : "made by " + nameOf(s.p.by)) + (T.word ? ". On the way for “" + T.word + "”" : "")); $("what").className = ""; }
  else if (s.s) { const all = log.sentences(s.s.all); let t = s.s.t, i = s.s.i; while (all[i + 1] && t.length + all[i + 1].length < 150) t += " " + all[++i]; const x = { f: "r" + T.i, by: s.s.by, who, how: s.s.how, day: s.s.day, say: s.s.all, p: s.p }; voice(x, { t: t.length > 260 ? log.gist(t, 250).t : t, marks: s.marks, day: !!s.s.day }); }
  else { const q = s.p, x = { f: "p" + T.i + q.name, by: q.by, who, how: "", say: q.note || q.purpose || q.name, day: 0 }; if (q.first) { write(cap(q.name), "left by the recorded agents", "Everything they did, floor by floor. The city grew up around it."); $("what").className = ""; } else { voice(x); $("by").replaceChildren(el("i"), el("b", "", who), (q.home !== undefined ? " lives here, at " : " made ") + q.name); $("whole").hidden = !log.gist(x.say).cut; } }
  if (T.phase === "stop") { const more = T.i + 1 < n, b = el("button", "go", more ? "Ride on, " + (T.i + 2) + " of " + n : "Another thought"); b.onclick = () => { rest(); if (more) setOff(); else pickPage(); }; const q = (S.places || []).find(o => o !== s.p && o.gone === undefined && !o.first && o.by === s.p.by && !T.stops.some(z => z.p === o)); $("rides").replaceChildren(b, ...(more ? [other()] : q ? [toward(q)] : []), leave()); } else { const b = el("button", "", "Skip ahead"); b.onclick = () => stopAt(T.phase === "go" ? T.leg.k : 0); $("rides").replaceChildren(b, leave()); }
}
const other = () => { const b = el("button", "", "Another"); b.onclick = pickPage; return b; }, toward = q => { const b = el("button", "", "To " + q.name); b.onclick = () => rideTo(q); return b; }, leave = () => { const b = el("button", "", "Done"); b.onclick = endRide; return b; };
function endRide() { trip = null; at = V.length; go("log"); grow(); rest(); voiceNow(); }
