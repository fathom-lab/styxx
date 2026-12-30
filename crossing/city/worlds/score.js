"use strict";
/* score.js: how much of a line the second model gets right, counted before a page is made. The page itself only hears what somebody
   reads. It gives, in 100: the first days, the latest days, and the whole line.   node score.js LINE MINDS */
const fs = require("fs"), path = require("path"), mind = new Function(fs.readFileSync(path.join(__dirname, "minds.js"), "utf8") + "\nreturn mind;")();
const STEPS = [16, 32, 64, 96, 144, 192, 288], bare = t => t.toLowerCase().replace(/[\u2018\u2019]/g, "'").replace(/^[^\p{L}\p{N}]+|[^\p{L}\p{N}]+$/gu, "");
function score(line, minds) {
  mind.open(minds); const by = new Map(), at = new Map(), was = new Map(); for (const x of line) if (x.k === "said" && x.by >= 0) { const k = STEPS[Math.max(0, Math.min(6, Math.floor((x.day || 0) / 4)))], c = by.get(k) || [0, 0]; by.set(k, c); for (const [t] of x.w) { const w = mind.find(bare(t)); if (w < 0) continue; if (!at.has(k)) { const g = mind.learn(k); let r; while (!(r = g.next()).done); at.set(k, r.value); } const id = w * 1000 + k; if (!was.has(id)) was.set(id, mind.hear(at.get(k), mind.sends(w, k))); c[1]++; if (was.get(id) === w) c[0]++; } }
  const l = [...by].sort((a, b) => a[0] - b[0]), of = c => Math.round(100 * c[0] / Math.max(1, c[1])); if (l.length < 2) return { l }; return { l, all: [of(l[0][1]), of(l[l.length - 1][1]), of(l.reduce((a, [, c]) => [a[0] + c[0], a[1] + c[1]], [0, 0]))] };
}
module.exports = { score };
if (require.main === module) { const r = score(JSON.parse(fs.readFileSync(process.argv[2], "utf8")).line, JSON.parse(fs.readFileSync(process.argv[3], "utf8"))); console.log(r.l.map(([k, c]) => k + ": " + c.join(" of ")).join("\n") + "\n" + (r.all || []).join(" ")); }
