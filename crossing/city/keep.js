"use strict";
/* keep.js: what a shared city keeps on its disk, and how it comes back after a fall. This runs in a worker of its own, so
   that a slow turn never holds up the door (server.js).

   DIR/key       the city's key. Without it the language and the jobs can't be made again. It never leaves the machine
   DIR/log       every event, one line each, written down before it's done. Each line carries the seal of the one before,
                 so a line that was changed later shows. After the event a second line says how the city stood then
   DIR/morning   the whole city as it stood at dawn, so that only today has to be played again

   An event that was written and never finished is what brought the city down, or what it was doing when the power went. It
   is left out the next time, and marked, and whoever sent it is told to send it again. */
const { parentPort: port, workerData: W } = require("node:worker_threads"), fs = require("node:fs"), path = require("node:path"), at = f => path.join(W.dir, f), has = f => fs.existsSync(at(f));
fs.mkdirSync(W.dir, { recursive: true, mode: 0o700 }); if (!has("key")) fs.writeFileSync(at("key"), require("node:crypto").randomBytes(32).toString("hex"), { mode: 0o600, flag: "wx" });
globalThis.DARKCITY_KEY = fs.readFileSync(at("key"), "utf8").trim(); const X = require("./shared"), RD = require("./ready");
let C, out, n = 0, prev = "", busy = Promise.resolve(), size = 0;
const line = o => { const t = JSON.stringify({ ...o, after: prev }); prev = X.seal(t).slice(0, 24); fs.writeSync(out, t + "\n"); fs.fdatasyncSync(out); size += t.length; };
/* the morning is written beside the old one and put in its place, so that there is always a whole one */
function morning(t) { const f = at("morning." + C.S.day), b = JSON.stringify({ n, prev, ...X.pack(C) }); fs.writeFileSync(f, b, { mode: 0o600 }); const d = fs.openSync(f, "r+"); fs.fsyncSync(d); fs.closeSync(d); fs.copyFileSync(f, at("morning.new")); fs.renameSync(at("morning.new"), at("morning")); for (const x of fs.readdirSync(W.dir)) { const m = /^morning\.(\d+)$/.exec(x); if (m && +m[1] < C.S.day - 14) fs.unlinkSync(at(x)); } }
async function begin() {
  if (!has("morning")) { C = X.found(W.from && W.from !== "empty" ? JSON.parse(fs.readFileSync(W.from, "utf8")) : null, W.now || Date.now(), W.rules); out = fs.openSync(at("log"), "a", 0o600); prev = X.seal("the first line").slice(0, 24); line({ n: 0, k: "found", t: C.A.start }); morning(); return { played: 0, left: 0 }; }
  const m = JSON.parse(fs.readFileSync(at("morning"), "utf8")); C = X.unpack(m); C.A.rules = { ...C.A.rules, ...W.rules }; const all = fs.readFileSync(at("log"), "utf8"), L = all.split("\n"); let torn = L.pop(), last = X.seal("the first line").slice(0, 24), played = 0, left = 0; const ev = {}, done = {}; n = m.n;
  for (const [i, t] of L.entries()) { const o = JSON.parse(t); if (o.after !== last) throw new Error("line " + (i + 1) + " of the log isn't as it was written"); last = X.seal(t).slice(0, 24); if (o.done !== undefined) done[o.done] = o; else if (o.n !== undefined) ev[o.n] = o; }
  if (torn) fs.truncateSync(at("log"), Buffer.byteLength(all) - Buffer.byteLength(torn)); out = fs.openSync(at("log"), "a", 0o600); prev = last; size = all.length;
  /* a copy from the middle of a day can only be played on by the code it was made with. After an update the keeper can choose to
     go on from that day's morning instead, and what came after it is marked as left out */
  const early = has("from-morning");
  for (const k of Object.keys(ev).map(Number).sort((a, b) => a - b)) { if (k <= m.n) continue; n = k; const { after, n: _, ...e } = ev[k]; if (!done[k] || early && !done[k].off) { line({ done: k, off: true }); left++; continue; } if (done[k].off) continue; await X.apply(C, e); played++; const s = X.mark(C); if (done[k].mark !== s) throw new Error("event " + k + " came out differently the second time. If the city's code was changed since, put an empty file called from-morning beside the log, and it goes on from that day's morning"); }
  if (early) fs.unlinkSync(at("from-morning"));
  return { played, left };
}
async function take(e) {
  if (e.k === "say" || e.k === "gate" || e.k === "order" || e.k === "claim") e.text = X.wash(e.text); const { ask, ...ev } = e; line({ ...ev, n: ++n }); const r = await X.apply(C, ev); line({ done: n, mark: X.mark(C) }); if (e.k === "night") morning(); return r;
}
const READ = { view: () => X.view(C), two: e => require("./climb").two(C.S, e.at),  hear: e => X.hear(C, e.id), help: e => X.help(C, e.id), library: () => X.library(C), problems: () => X.problems(C), money: () => X.money(C), ready: () => RD.text(C.S, C.A), bench: e => X.bench(C, e.id), cases: e => X.cases(C, e.of), check: e => X.check(C, e.id, X.wash(e.text)), who: e => (C.A.passes[e.seal] === undefined ? null : C.A.passes[e.seal]), orders: e => X.orders(C, e.seal), passport: e => require("./guest").passport(C.S, C.S.residents[e.id]), keeper: () => ({ day: C.S.day, stop: C.A.stop, broke: C.A.broke, awake: X.awake(C).map(c => c.me.name), reports: (C.S.flags || []).slice(-10).map(f => ({ who: C.S.residents[f.id].name, day: f.day, stopped: !!f.done, why: f.why })), door: C.S.door.filter(q => !q.a).map(q => ({ q: q.id, from: C.S.residents[q.by].name, day: q.day, says: q.q })), people: C.A.people.map((p, i) => ({ person: i, agents: p.agents.length, left: p.purse || 0 })), residents: C.S.residents.map(r => ({ id: r.id, name: r.name, person: r.person, last: r.last, credits: r.credits })), n, size }), state: () => ({ n, up: X.awake(C).map(c => c.me.id), until: C.A.until, day: C.S.day }) };
/* one thing at a time, in the order it came */
const queue = f => (busy = busy.then(f, f));
begin().then(r => { port.postMessage({ ready: true, ...r, day: C.S.day, n }); port.on("message", ({ id, e }) => queue(async () => { try { if (READ[e.k]) return port.postMessage({ id, r: READ[e.k](e), n }); if (e.k === "tick") { for (const d of X.due(C, e.t)) await take(d); return port.postMessage({ id, r: null, n }); } port.postMessage({ id, r: await take(e), n }); } catch (x) { port.postMessage({ id, broke: String(x && x.stack || x) }); } })); }, x => { port.postMessage({ dead: String(x && x.stack || x) }); });
