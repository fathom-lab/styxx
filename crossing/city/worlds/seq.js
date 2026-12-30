"use strict";
/* seq.js: the city's record as one line of writing, in the order it happened: what was said, and what was drawn between the
   sentences. Everything in it is already open to anyone who looks at the city. A word is kept when it is written down
   somewhere that lasts: in its writer's own notes where those are open, at a place it made, or on a page it put in the library.
   node seq.js CITY OUT */
const h = require("../home"), R = require("../rules"), log = require("../log"), T = require("../travel"), P = require("../plan"), LG = require("../ledger");
const r2 = v => Math.round(v * 100) / 100, plain = LG.plain, heavy = t => T.sound(plain(t)), cap = s => s.charAt(0).toUpperCase() + s.slice(1);
function seq(S) {
  const who = n => cap(n >= 100 ? S.residents[n - 100].name : h.who(S, n)), things = [...S.places.filter(p => !p.first && p.gone === undefined), ...(S.works || [])], down = new Map(), put = (by, t) => { if (!down.has(by)) down.set(by, new Set()); for (const s of heavy(t)) down.get(by).add(s); };
  S.residents.forEach((r, i) => put(100 + i, r.pages)); S.places.forEach(p => { if (!p.first) { put(p.by, p.purpose); put(p.noteBy === undefined ? p.by : p.noteBy, p.note); } }); (S.library || []).forEach(p => [].concat(p.by === undefined ? [] : p.by).forEach(b => put(b < 100 && b >= 0 && S.residents[b] ? 100 + b : b, p.text || p.t || "")));
  const memo = new Map(), kept = (by, w) => { let s = memo.get(w); if (s === undefined) memo.set(w, (s = heavy(w)[0] || "")); const k = down.get(by); return s && k && k.has(s) ? 1 : 0; }, from = S.lives.map(l => [l.from, l.day || 0]).sort((a, b) => a[0] - b[0]), day = f => { let d = 0; for (const [a, b] of from) { if (a > f) break; if (b > d) d = b; } return d; };
  /* what was said and paid was written down when it happened (ledger.js), and stays the way it was */
  const past = LG.read(S);
  /* what somebody put behind an idea goes back to them when the idea is dropped, so it was never given away */
  const gone = to => { const m = /^idea (\d+)$/.exec(to || ""), i = m && (S.ideas || []).find(q => q.id === +m[1]); return !!(i && i.back); };
  const L = [...past.map((x, i) => { const { f, say, amt, to, ...y } = x; return { f, o: (x.k === "paid" ? 1e6 : 0) + i, ...y, ...(x.k === "said" ? { w: say.split(" ").map(w => [w, kept(x.by, w)]) } : x.k === "paid" ? { amt: gone(to) ? 0 : amt, ...(gone(to) ? { back: amt } : {}), ...(to ? { to } : {}) } : {}) }; }), ...things.flatMap((p, i) => p.parts.map((q, n) => ({ f: q.f, o: 1e7 + i * 100 + n, k: "made", by: q.by, who: who(q.by), day: day(q.f), p: i, l: R.drawn(q).map(l => l.map(v => v.map(r2))) })))].sort((a, b) => a.f - b.f || a.o - b.o);
  const line = []; for (const x of L) { const z = line[line.length - 1]; if (x.k === "made" && z && z.k === "made" && z.by === x.by && z.p === x.p) z.l.push(...x.l); else if (x.k === "paid" && z && z.k === "paid" && !z.to && !x.to && z.by === x.by && z.day === x.day) z.amt += x.amt; else { const { o, ...y } = x; line.push(y); } }
  line.forEach(x => { if (x.k === "paid") x.w = (x.back ? x.back + " to " + x.to + " came back" : x.to ? "gives " + x.amt + " to " + x.to : "worth " + x.amt).split(" ").map(w => [w, 1]); });
  /* the last two days as they went, one act after another, each with the place on the line where it belongs. What somebody did that
     nobody else is shown (looking something up, its own pages) isn't in here */
  const last = Math.max(0, ...line.map(x => x.day || 0)), acts = [], none = !line.length, own = /^(writes in its own pages|looks |picks its name|spends credits on)/; let at = 0;
  for (const x of log.lines(S)) { if (none || !x.day || x.day < last - 1 || x.k === "day" || own.test(x.t) || x.k === "said" && !/^in the room/.test(x.how || "") && acts.length && acts[acts.length - 1].t === plain(x.say)) continue; while (at + 1 < line.length && line[at + 1].f <= x.f) at++; let n = at; if (x.by) { while (n > 0 && line[n].by !== x.by && at - n < 60) n--; if (line[n].by !== x.by) n = at; } const room = /^in the room/.test(x.how || ""), said = x.k === "said" && !room; const t = said ? plain(x.say) : x.k === "sleep" ? "falls asleep" : plain(x.t), z = acts[acts.length - 1], to = (/, answering (.+)$/.exec(x.how || "") || /^gives .* to (.+)$/.exec(t) || [])[1], toWho = to && cap(to); if (z && !said && z.by === x.by && z.t === t) continue;
    acts.push({ n, by: x.by, who: x.who, day: x.day, k: said ? "say" : room ? "room" : x.k === "sleep" || x.k === "wake" ? x.k : /^(builds|adds to|hangs)/.test(t) ? "build" : /^(makes a tool|beats)/.test(t) ? "tool" : /^gives/.test(t) ? "gift" : x.k === "pay" && x.by ? "job" : /library/.test(t) ? "page" : !x.by ? "outside" : "do", t, ...(toWho && line.some(q => q.who === toWho) ? { to: toWho } : {}), ...(room && x.say ? { q: plain(x.say) } : {}) }); }
  /* paid straight from one person to another, outside, and only pretended here (outside.js) */
  for (const d of S.dues || []) { const i = acts.map(a => a.day === d.day && a.by === 100 + d.by && a.t.includes(d.tool)).lastIndexOf(true); if (i >= 0) acts.splice(i + 1, 0, { n: acts[i].n, by: acts[i].by, who: acts[i].who, day: d.day, k: "coin", t: d.tool, amt: d.n }); }
  line.forEach(x => { delete x.f; }); const den = (S.den || {}).n;
  return { day: S.day, acts, ...(den ? { den } : {}), line, places: things.map(p => ({ name: p.name, x: p.x || 0, z: p.z || 0, by: p.by, say: plain(p.purpose), note: plain(p.note), top: r2(P.top(p)) })), up: (S.up || []).map(i => S.residents[i] && cap(S.residents[i].name)).filter(Boolean) };
}
module.exports = { seq };
if (require.main === module) { const fs = require("fs"), o = seq(h.unpack(JSON.parse(fs.readFileSync(process.argv[2], "utf8")))); fs.writeFileSync(process.argv[3], JSON.stringify(o)); console.log(o.line.length, "items", o.line.filter(x => x.k === "made").length, "made", o.line.filter(x => x.k === "sleep").length, "sleeps", fs.statSync(process.argv[3]).size, "bytes"); }
