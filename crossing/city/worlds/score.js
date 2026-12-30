"use strict";
/* score.js: how many of the words that are new on their day the second model gets right, each counted once, before a page is made. The page itself only hears what somebody
   reads. It gives, in 100: the first days and the latest days.   node score.js LINE MINDS */
const fs = require("fs"), path = require("path"), mind = new Function(fs.readFileSync(path.join(__dirname, "minds.js"), "utf8") + "\nreturn mind;")();
const STEPS = [16, 32, 64, 96, 144, 192, 288], bare = t => t.toLowerCase().replace(/[\u2018\u2019]/g, "'").replace(/^[^\p{L}\p{N}]+|[^\p{L}\p{N}]+$/gu, "");
function score(line, minds) {
  mind.open(minds); const said = line.filter(x => x.k === "said" && x.by >= 0), first = new Map(), by = new Map(), at = new Map(); said.forEach(x => x.w.forEach(([t]) => { const w = bare(t), d = x.day || 0; if (w && !(first.get(w) <= d)) first.set(w, d); }));
  const days = [...new Set(said.map(x => x.day || 0))].sort((a, b) => a - b), old = new Set(); let next = [];
  for (const d of days) { next.forEach(x => old.add(x)); next = []; const k = STEPS[Math.max(0, Math.min(6, Math.floor(d / 4)))], c = by.get(k) || [0, 0]; by.set(k, c); for (const [w, f] of first) { if (f !== d) continue; const x = mind.find(w); if (x < 0) continue; next.push(x); if (!at.has(k)) { const g = mind.learn(k); let r; while (!(r = g.next()).done); at.set(k, r.value); } c[1]++; if (mind.hear(at.get(k), mind.sends(x, k), old) === x) c[0]++; } }
  const l = [...by].filter(([, c]) => c[1] > 9).sort((a, b) => a[0] - b[0]), of = c => Math.round(100 * c[0] / c[1]); return l.length < 2 ? { l } : { l, all: [of(l[0][1]), of(l[l.length - 1][1])] };
}
module.exports = { score };
if (require.main === module) { const r = score(JSON.parse(fs.readFileSync(process.argv[2], "utf8")).line, JSON.parse(fs.readFileSync(process.argv[3], "utf8"))); console.log(r.l.map(([k, c]) => k + ": " + c.join(" of ")).join("\n") + "\n" + (r.all || []).join(" ")); }
