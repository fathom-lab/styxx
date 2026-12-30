/* read.js: standing in front of a wall and reading it. Goes into app.js. The city's walls are written on by those who made them
   (scene.js cuts the lines), so a tap on a building goes up to the side nearest to you. A finger moves the eye up and down it,
   and across goes round to the next side */
let wallAt = null; const sidesOf = p => { const l = (sight && sight.walls.get(p.shared ? -1 : S.places.indexOf(p))) || []; return l.length ? l : null; };
function readAt(p) {
  const l = p && !living && sidesOf(p); if (!l) return false; const e = eye().eye, q = spot(p), best = l.map(x => [x.n[0] * (e[0] - q[0]) + x.n[2] * (e[2] - q[2]) - 0.001 * x.w, x]).sort((a, b) => b[0] - a[0])[0][1], mine = l.filter(x => x.i === best.i);
  playing = false; icon(); now = end(); const high = Math.max(...mine.map(x => x.hi)); wallAt = { p, i: best.i, n: 1 + Math.max(...l.map(x => x.i)), y: high, went: 0 }; go("read", p); wallAt.y = high - 0.42 * tall1(); told = ""; tellWall(); foot(); rest(); return true;
}
const panel = () => { const l = sidesOf(wallAt.p) || [], m = l.filter(x => x.i === wallAt.i).sort((a, b) => a.lo - b.lo); return m.find(x => wallAt.y <= x.hi + 1e-6) || m[m.length - 1]; }, fit1 = x => Math.max(...sidesOf(wallAt.p).filter(q => q.i === x.i).map(q => q.w)) * (phone ? 0.56 : 0.5) / (Math.tan(0.3) * Math.min(1.25, W / H)), tall1 = () => { const x = panel(); return x ? 2 * fit1(x) * Math.tan(0.3) * (phone ? 0.6 : 0.8) : 0.2; };
function readView() { const x = panel(); if (!x) return null; const l = sidesOf(wallAt.p), top1 = Math.max(...l.map(q => q.hi)); wallAt.y = Math.max(0.03, Math.min(top1, wallAt.y)); return { look: [x.mid[0], wallAt.y, x.mid[2]], far: fit1(x), el: 0.02, az: Math.atan2(x.n[0], x.n[2]), fov: 0.6, k: 3.2 }; }
function readMove(dx, dy) { const x = panel(); if (!x) return; wallAt.went += dx; if (Math.abs(dx) < Math.abs(dy) * 1.2) wallAt.y += dy * 2 * fit1(x) * Math.tan(0.3) / H; if (Math.abs(wallAt.went) > 70) { round1(wallAt.went < 0 ? 1 : -1); wallAt.went = -1e9; } }
function round1(d) { const l = sidesOf(wallAt.p) || [], has = new Set(l.map(x => x.i)); for (let k = 0; k < wallAt.n; k++) { wallAt.i = (wallAt.i + d + wallAt.n) % wallAt.n; if (has.has(wallAt.i)) break; } rest(); }
function tellWall() {
  const p = wallAt.p, r = p.home !== undefined && S.residents[p.home]; write(cap(p.name), "", p.first ? "Words from everyone who has lived here. Drag to read on. Tap a word to light it up." : (r ? r.name + " lives here, and these are " + r.name + "'s words. " : "Made by " + cap(nameOf(p.by)) + ", and these are " + cap(nameOf(p.by)) + "'s words. ") + "Drag to read on. Tap a word to light it up.", p.first ? null : hue(p.by));
  const b = (t, f, c) => { const x = el("button", c || "", t); x.onclick = f; return x; };
  if (word1 && !word1.off && word1.k >= 0) { const n = word1.way.length; write(cap(p.name), "", "\u201c" + word1.w + "\u201d, " + (word1.k + 1) + " of " + n + (p.first ? "." : ", on " + (r ? r.name : cap(nameOf(p.by))) + "'s walls."), p.first ? null : hue(p.by)); $("rides").replaceChildren(...(n > 1 ? [b("Next one", () => hitAt(word1.k + 1), "go")] : []), b("See them all", overCity)); return; }
  $("rides").replaceChildren(b("Next side", () => round1(1), "go"), ...(r && r.named ? [b("Meet " + r.name, () => { wallAt = null; meet(r); })] : []), b("Back", () => { wallAt = null; told = ""; zoom.want = 0; go("all"); rest(); }));
}
