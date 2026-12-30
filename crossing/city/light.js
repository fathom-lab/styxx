/* light.js: one word, everywhere it was written. Goes into app.js. A tap on a word puts out every other light in the city, so that
   what is left shows who else used it. Which letters are lit is one bit beside each letter, so it costs the picture nothing */
let word1 = null; const bare2 = w => travel.stem(String(w).toLowerCase().replace(/^[^a-z]+|[^a-z]+$/g, "")), plain2 = w => String(w).toLowerCase().replace(/^[^a-z]+|[^a-z]+$/g, "");
function hitsOf(st) {
  const side = new Map(), out = []; for (const [id, l] of sight.walls) for (const x of l) side.set(x.base, [id, x]);
  for (const m of sight.marks) { if (m.st === undefined) m.st = bare2(m.w); if (m.st !== st) continue; const s = side.get(m.base); if (!s || !S.places[s[0]] || S.places[s[0]].gone !== undefined) continue; const x = s[1], q = m.at - m.base, row = Math.floor(q / x.cols), u = (q % x.cols + m.w.length / 2) * x.size, at = x.from.map((v, i) => v + x.along[i] * u + x.n[i] * 0.012); at[1] -= (row + 0.5) * 2 * x.size; out.push({ p: S.places[s[0]], x, at, m }); }
  return out;
}
/* who said it is counted in what they said, and not on the walls, where a sentence can stand more than once */
const saidBy = st => new Set(V.filter(x => x.by && x.say.split(/\s+/).some(w => bare2(w) === st)).map(x => x.by)).size;
function lightUp(w, from) {
  const st = bare2(w); if (!st || !sight || living) return false; const hits = hitsOf(st); if (!hits.length) return false;
  /* the ones to go and read: one for each building, each time the nearest that is left */
  const left = new Map(); hits.forEach(h => { const k = left.get(h.p); if (!k || (h.at[1] - 0.2) ** 2 < (k.at[1] - 0.2) ** 2) left.set(h.p, h); }); const way = []; let here = from || S.places[0], l = [...left.values()]; while (l.length) { l.sort((a, b) => rules.far(a.p, here) - rules.far(b.p, here)); const n = l.shift(); way.push(n); here = n.p; } if (from && way.length > 1 && way[0].p === from) way.push(way.shift());
  word1 = { w: plain2(w), st, hits, way, by: saidBy(st), k: -1, a: word1 ? word1.a : 0, off: false, leave: 0, on: new Set(way.map(h => h.p)) }; engine.light(hits.map(h => [h.m.at, h.m.w.length])); return true;
}
const unlight = () => { if (word1) word1.off = true; };
function relight() { if (!word1) return; const w = word1, a = w.a, k = w.k; if (!lightUp(w.w)) { word1 = null; engine.light([]); return; } word1.a = a; word1.k = Math.min(k, word1.way.length - 1); word1.off = w.off; }
function litOn(dt) { if (!word1) return; const w = word1; w.a += ((w.off ? 0 : 1) - w.a) * (still ? 1 : 1 - Math.exp(-dt * (w.off ? 4 : 2.6))); if (w.leave && life > w.leave) { w.leave = 0; if (mode === "read") overCity(); } if (w.off && w.a < 0.02) { word1 = null; engine.light([]); } }
function overCity() { wallAt = null; told = ""; zoom.want = 0; go("all"); foot(); rest(); }
/* the word as a light over the roofs, so that it can be found from far off */
const sparks = () => (!word1 || mode === "read" ? [] : word1.hits.slice(0, 160).map((h, i) => [h.at, 0.03 * word1.a * (1 + 0.35 * Math.sin(life * 1.6 + i * 2.4))]));
const lots2 = n => (n === 1 ? "One of them" : cap(NUMBER[n] || String(n)) + " of them");
function tellWord() {
  const w = word1, n = w.way.length; write("\u201c" + w.w + "\u201d", "", (w.by ? lots2(w.by) + " wrote it. " : "") + "It's on " + (n === 1 ? "one building." : n + " buildings."));
  const b = (t, f, c) => { const x = el("button", c || "", t); x.onclick = f; return x; }; $("rides").replaceChildren(b(n === 1 ? "Read it" : "Read them", () => hitAt(0), "go"), b("Another word", () => { const l = some2(8).filter(x => bare2(x) !== w.st); if (l.length) lightUp(l[Math.floor(life * 7) % l.length]); told = ""; tell(); rest(); }), b("Done", () => { unlight(); told = ""; tell(); foot(); rest(); }));
}
function hitAt(k) { const w = word1, h = w.way[(k + w.way.length) % w.way.length], l = sidesOf(h.p); if (!l) return; w.k = (k + w.way.length) % w.way.length; playing = false; icon(); now = end(); wallAt = { p: h.p, i: h.x.i, n: 1 + Math.max(...l.map(x => x.i)), y: h.at[1], went: 0 }; go("read", h.p); wallAt.y = h.at[1]; told = ""; tellWall(); foot(); rest(); }
/* words that several of them used and that stand on several buildings */
function some2(n) { if (!sight) return []; const C = corpus(), l = travel.common(C, S, 24, S.day + Math.floor(life / 45)); const c = l.map(w => [w, new Set(hitsOf(bare2(w)).map(h => h.p)).size]).filter(x => x[1] > 2).sort((a, b) => b[1] - a[1]).slice(0, 12); /* the ones on most buildings, and not the same ones every time */ const o = Math.floor(life / 45) % Math.max(1, c.length - n); return c.slice(o, o + n).map(x => x[0]); }
function offer2() { if (mode !== "all" || word1 && !word1.off || !sight || $("what").querySelector("button")) return; const l = some2(3); if (!l.length) return; $("what").append(" Or light up a word: "); l.forEach((w, i) => { const b = el("button", "word", w); b.onclick = () => { if (lightUp(w)) { told = ""; tell(); foot(); rest(); } }; $("what").append(b, i === l.length - 1 ? "." : i === l.length - 2 ? " or " : ", "); }); }
/* which word is under a finger on the wall being read */
function wordAt(px, py) {
  const C = eye(), n = [px / W * 2 - 1, 1 - py / H * 2], m = C.inv, q = [0, 1, 2, 3].map(r => m[r] * n[0] + m[4 + r] * n[1] + m[8 + r] + m[12 + r]), d = [0, 1, 2].map(k => q[k] / q[3] - C.eye[k]); let best = null;
  for (const x of sidesOf(wallAt.p) || []) { const den = d[0] * x.n[0] + d[2] * x.n[2]; if (den >= -1e-6) continue; const t = ((x.from[0] - C.eye[0]) * x.n[0] + (x.from[2] - C.eye[2]) * x.n[2]) / den, h = [0, 1, 2].map(k => C.eye[k] + d[k] * t), u = (h[0] - x.from[0]) * x.along[0] + (h[2] - x.from[2]) * x.along[2], c = Math.floor(u / x.size), r = Math.floor((x.from[1] - h[1]) / (2 * x.size)); if (t > 0 && c >= 0 && c < x.cols && r >= 0 && r < x.rows && (!best || t < best.t)) best = { t, at: x.base + r * x.cols + c, base: x.base }; }
  if (!best) return null; const k = sight.marks.find(q => q.base === best.base && best.at >= q.at - 1 && best.at <= q.at + q.w.length); return k ? k.w : null;
}
function tapWord(px, py) { const w = wordAt(px, py); if (!w || !lightUp(w, wallAt.p)) return; if (still) overCity(); else word1.leave = life + 0.9; rest(); }
