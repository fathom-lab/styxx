"use strict";
/* seq.js: the city's record as one line of writing, in the order it happened: what was said, and what was drawn between the
   sentences. Everything in it is already open to anyone who looks at the city. A word is kept when it is written down
   somewhere that lasts: in its writer's own notes where those are open, at a place it made, or on a page it put in the library.
   node seq.js CITY OUT */
const h = require("../home"), R = require("../rules"), log = require("../log"), T = require("../travel"), P = require("../plan");
const r2 = v => Math.round(v * 100) / 100, plain = t => String(t || "").replace(/[\u2018\u2019]/g, "'").replace(/\u2014/g, "\u2013").replace(/\s+/g, " ").trim(), heavy = t => T.sound(plain(t)), cap = s => s.charAt(0).toUpperCase() + s.slice(1);
function seq(S) {
  const who = n => cap(n >= 100 ? S.residents[n - 100].name : h.who(S, n)), things = [...S.places.filter(p => !p.first && p.gone === undefined), ...(S.works || [])], down = new Map(), put = (by, t) => { if (!down.has(by)) down.set(by, new Set()); for (const s of heavy(t)) down.get(by).add(s); };
  S.residents.forEach((r, i) => put(100 + i, r.pages)); S.places.forEach(p => { if (!p.first) { put(p.by, p.purpose); put(p.noteBy === undefined ? p.by : p.noteBy, p.note); } }); (S.library || []).forEach(p => { if (p.by !== undefined) put(p.by < 100 && p.by >= 0 && S.residents[p.by] ? 100 + p.by : p.by, p.text || p.t || ""); });
  const memo = new Map(), kept = (by, w) => { let s = memo.get(w); if (s === undefined) memo.set(w, (s = heavy(w)[0] || "")); const k = down.get(by); return s && k && k.has(s) ? 1 : 0; }, from = S.lives.map(l => [l.from, l.day || 0]).sort((a, b) => a[0] - b[0]), day = f => { let d = 0; for (const [a, b] of from) { if (a > f) break; if (b > d) d = b; } return d; };
  const spoke = log.lines(S).filter(x => x.by).flatMap(x => x.k !== "sleep" ? (x.say ? [x] : []) : x.t.startsWith("sleeps") ? [...(x.say ? [{ ...x, k: "said" }] : []), { ...x, say: "" }] : []);
  /* what code paid them for checked work, and what they gave each other. Numbers out of the record, and nobody's words */
  const paid = log.lines(S).filter(x => x.by).flatMap((x, i) => { const p = x.k === "pay" && /pays (\d+)/.exec(x.t), g = /^gives (\d+) credits? to (.+)$/.exec(x.t), n = +((p || g || [])[1] || 0); return n ? [{ f: x.f, o: 5e3 + i, k: "paid", by: x.by, who: x.who, day: x.day, amt: n, ...(g ? { to: g[2] === "the fund" ? "the fund they share" : g[2] } : {}) }] : []; });
  const L = [...paid, ...spoke.map((x, i) => ({ f: x.f, o: i, k: x.say ? "said" : "sleep", by: x.by, who: x.who, day: x.day, w: x.say ? plain(x.say).split(" ").map(w => [w, kept(x.by, w)]) : undefined })), ...things.flatMap((p, i) => p.parts.map((q, n) => ({ f: q.f, o: 1e4 + i * 100 + n, k: "made", by: q.by, who: who(q.by), day: day(q.f), p: i, l: R.drawn(q).map(l => l.map(v => v.map(r2))) })))].sort((a, b) => a.f - b.f || a.o - b.o);
  const line = []; for (const x of L) { const z = line[line.length - 1]; if (x.k === "made" && z && z.k === "made" && z.by === x.by && z.p === x.p) z.l.push(...x.l); else if (x.k === "paid" && z && z.k === "paid" && !z.to && !x.to && z.by === x.by && z.day === x.day) z.amt += x.amt; else { const { f, o, ...y } = x; line.push(y); } }
  line.forEach(x => { if (x.k === "paid") x.w = (x.to ? "gives " + x.amt + " to " + x.to : "earns " + x.amt).split(" ").map(w => [w, 1]); });
  return { day: S.day, line, places: things.map(p => ({ name: p.name, x: p.x || 0, z: p.z || 0, by: p.by, say: plain(p.purpose), note: plain(p.note), top: r2(P.top(p)) })), up: (S.up || []).map(i => S.residents[i] && cap(S.residents[i].name)).filter(Boolean) };
}
module.exports = { seq };
if (require.main === module) { const fs = require("fs"), o = seq(h.unpack(JSON.parse(fs.readFileSync(process.argv[2], "utf8")))); fs.writeFileSync(process.argv[3], JSON.stringify(o)); console.log(o.line.length, "items", o.line.filter(x => x.k === "made").length, "made", o.line.filter(x => x.k === "sleep").length, "sleeps", fs.statSync(process.argv[3]).size, "bytes"); }
