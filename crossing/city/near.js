/* near.js: near and far. Goes into app.js. One gesture takes you from the whole city down into one agent: spread two
   fingers, turn the wheel, or press + and -. 0 is all of it, 1 a street, 2 one home, and 3 the agent itself (body.js) */
const zoom = { z: 2, want: 2 }; let self = null, holdZoom = false; const live2 = [], bodyOf = r => plan.over(S, r), homeRes = p => (p && p.home !== undefined ? S.residents[p.home] : null);
const mixv = (a, b, k) => a.map((v, i) => v + (b[i] - v) * k), logm = (a, b, k) => Math.exp(Math.log(a) * (1 - k) + Math.log(b) * k);
/* where the eye is for each step in, with the place being looked at, and what lies between two steps */
function nearView() {
  const p = visit && !visit.shared ? visit : null, r = homeRes(p), z = zoom.z, spin = still ? 0 : life * 0.05, A = { look: [0, 0.2, 0], far: phone ? 8.2 : 6.2, el: 0.76, az: 0.5 + spin }; if (!p) return z > 1 ? { ...A, far: A.far * 0.86 } : { ...A, far: logm(A.far, A.far * 0.6, z) };
  const q = spot(p), t = top(p) * plan.U, b = r && bodyOf(r), turn = face + (still ? 0 : (life - since) * 0.045), up = b ? b[1] + 0.12 : t, C = { look: [q[0], 0.05 + up * 0.52, q[2]], far: Math.max(2.1, (phone ? 1.75 : 1.6) + up * 1.5), el: 0.32 + 0.4 * (1 - Math.min(1, t / 0.55)), az: turn - 0.25 }, B = { look: mixv(A.look, C.look, 0.7), far: phone ? 4.9 : 3.9, el: 0.56, az: turn - 0.4 }, D = b ? { look: b, far: phone ? 1.22 : 0.95, el: 0.16, az: turn - 0.2 } : { look: C.look, far: C.far * 0.55, el: 0.24, az: C.az }, L = [A, B, C, D], i = Math.min(2, Math.floor(z)), k = z - i, m = L[i], n = L[i + 1]; let d = n.az - m.az; d -= Math.round(d / 6.28319) * 6.28319; return { look: mixv(m.look, n.look, k), far: logm(m.far, n.far, k), el: m.el + (n.el - m.el) * k, az: m.az + d * k, k: 2.2 };
}
const stuck = () => living || mode === "replay" || trip && trip.phase !== "stop" || !$("go").hidden;
/* in or out by `d`, towards what is at x, y on the screen when you are far enough out to choose */
function zoomBy(d, x, y) {
  if (stuck()) return; rest(); if (playing) { playing = false; now = end(); icon(); } if (d > 0 && x !== undefined && zoom.want < 1.3) { const C = eye(), l = (S.residents || []).map(r => { const q = C.project(bodyOf(r)); return [q.d > 0 ? Math.hypot(q.x * W - x, q.y * H - y) : 1e9, r]; }).sort((a, b) => a[0] - b[0])[0], h = l && l[1].home !== null && S.places[l[1].home]; if (h && h !== visit && h.gone === undefined) { visit = h; face = aim(h); since = life; grow(); } }
  zoom.want = Math.max(0, Math.min(3, zoom.want + d)); settle();
}
/* what it means to be this near: the whole of it, a place, or somebody */
function settle() {
  const z = zoom.want, r = homeRes(visit), m = z < 0.6 ? "all" : z > 2.5 && r ? "self" : "log"; if (mode === "ride" && m === "log" || m === mode && !(m === "self" && self && self.r !== r)) { foot(); return; } holdZoom = true;
  if (m === "self") meet(r); else { const was = self; self = null; if (m === "log") { const x = was && V.indexOf(was.x) >= 0 ? was.x : r ? V.filter(v => v.by === 100 + r.id).pop() : null; if (x) at = V.indexOf(x); told = ""; go("log", visit); grow(); if (x) { voice(x, { day: true }); foot(); } else voiceNow(); } else { told = ""; go("all", visit); foot(); } } holdZoom = false;
}
/* face to face with one of them. `x` is what they are saying: their latest, or any other time they spoke */
function meet(r, x) { if (!r || living) return; const h = r.home !== null && S.places[r.home]; playing = false; now = end(); icon(); rest(); shutBook(); const mine = V.filter(v => v.by === 100 + r.id); self = { r, mine, x: x || mine[mine.length - 1] }; const at0 = visit; if (h && h !== at0) { visit = h; face = aim(h); } holdZoom = true; go("self", h || visit); holdZoom = false; zoom.want = 3; tellSelf(); }
function tellSelf() { const s = self, n = S.lives.filter(l => l.by === 100 + s.r.id).length; told = ""; if (s.x) voice(s.x, { day: true }); else { write(s.r.name, "", "Hasn't said anything yet.", hue(100 + s.r.id)); } $("near").replaceChildren(p(s.r.name + (s.r.builds ? " writes this city's code, and lives in it. " : " has been awake for " + (n === 1 ? "one day" : n + " days") + ". ") + "Each loop of light is a turn it was awake. The days don't touch: only its own notes, the knot in the middle, run through them all.", "small")); grow(); foot(); }
function turnSelf(d) { const s = self, i = Math.max(0, Math.min(s.mine.length - 1, s.mine.indexOf(s.x) + d)); s.x = s.mine[i]; rest(); tellSelf(); }
/* how open each of them is: folded while it sleeps, and open while it's the one you are hearing */
function open2(dt) { const now2 = living && mode === "live" ? living.by : shown && sees() ? shown.by : mode === "self" ? 100 + self.r.id : -1; (S.residents || []).forEach(r => { const to = now2 === 100 + r.id ? 1 : mode === "all" ? 0.42 : 0.16, v = live2[r.id]; live2[r.id] = v === undefined || still ? to : v + (to - v) * (1 - Math.exp(-dt * 1.7)); }); }
/* the names of its days, each at the tip of its longest loop */
function dayTags(C) { const r = self.r, b = bodies.body(S, r), c = bodyOf(r), o = live2[r.id] || 0; return [...new Set(b.loops.filter(l => !l.called).map(l => l.day))].slice(-8).map(d => { const v = bodies.tip(b, d, o, still ? 0 : life), q = C.project(c.map((k, i) => k + v[i] * plan.SIZE)); return { name: "day " + d, q, on: self.x && self.x.day === d, go: () => { const x = self.mine.filter(m => m.day === d); if (x.length) { self.x = self.x && self.x.day === d ? x[(x.indexOf(self.x) + 1) % x.length] : x[0]; rest(); tellSelf(); } } }; }); }
