"use strict";
/* poll.js: the heartbeat. Every two seconds it asks the city for /line.json, as the city's line page does, and when something is
   new it writes one line with a clock time: what arrived, in the city's own words and numbers. Started by run_arm.js.
     node poll.js RUNFOLDER CITYPORT
   The city puts its line together again at most every other second, so a time here is up to about four seconds late. */
const http = require("node:http"), path = require("node:path"), R = require("./record"), [dir, port] = process.argv.slice(2), rec = R.open(path.join(dir, "record", "beat.jsonl"));
/* it comes from an address of its own on this computer, so that its asking isn't counted against the agents' */
const ask = tag => new Promise((ok, bad) => { const q = http.get({ host: "127.0.0.1", port: +port, path: "/line.json", localAddress: "127.0.0.2", timeout: 30000, headers: tag ? { "if-none-match": tag } : {} }, r => { let t = ""; r.setEncoding("utf8"); r.on("data", d => { t += d; }); r.on("end", () => ok({ s: r.statusCode, t, tag: r.headers.etag })); }); q.on("timeout", () => q.destroy(new Error("no answer in 30 seconds"))); q.on("error", bad); });
/* the mark on a word says whether it was kept in somebody's notes. That can change long after the word was said, so it's left out */
const plain = x => ({ k: x.k, by: x.by, who: x.who, day: x.day, ...(x.w ? { text: x.w.map(w => w[0]).join(" ") } : {}), ...(x.amt !== undefined ? { amt: x.amt } : {}), ...(x.to ? { to: x.to } : {}), ...(x.p !== undefined ? { place: x.p, strokes: x.l.length } : {}) });
/* what makes two of them the same thing. The name isn't in it: when a newcomer takes a name, the city's line gives that name to all
   it said before, and those would come a second time */
const key = x => JSON.stringify([x.k, x.by, x.day, x.k === "paid" ? !!x.to : x.text, x.amt, x.place, x.strokes]);
/* the city's line gives the last words of a day twice, once as said and once with the going to sleep. They were said once */
const once = l => l.filter((x, i) => { if (x.k !== "said" || !l[i + 1] || l[i + 1].k !== "sleep" || l[i + 1].by !== x.by) return true; for (let j = i - 1; j >= 0; j--) if (l[j].by === x.by && l[j].k === "said") return !(l[j].day === x.day && l[j].text === x.text); return true; });
/* who woke, who went to sleep, and who only took a name. Everyone new is called "A newcomer" until then, so names are counted and not looked up */
const NEW = "A newcomer", less = (a, b) => { const l = [...b]; return a.filter(x => { const i = l.indexOf(x); if (i < 0) return true; l.splice(i, 1); return false; }); };
function who(was, now, come, known) {
  const up = less(now, was), down = less(was, now), named = []; let n = down.filter(x => x === NEW).length - come.filter(x => x.k === "sleep" && x.who === NEW).length;
  for (const x of [...up]) if (n > 0 && x !== NEW && !known.has(x)) { n--; named.push(x); up.splice(up.indexOf(x), 1); down.splice(down.indexOf(NEW), 1); }
  return { up, down, named };
}
function news(was, now, places) {
  const left = new Map(); for (const x of was) left.set(key(x), (left.get(key(x)) || 0) + 1); const come = []; now.forEach((x, i) => { const k = key(x), n = left.get(k) || 0; if (n) left.set(k, n - 1); else come.push({ at: i, ...x }); }); const gone = []; for (const x of was) { const k = key(x); if (left.get(k) > 0) { left.set(k, left.get(k) - 1); gone.push(x); } }
  /* the city adds a sum or a stroke to the last item when the same one goes on. That is the item grown, and not a second one */
  for (const x of come) { const i = gone.findIndex(g => g.k === x.k && g.by === x.by && g.day === x.day && (x.k === "paid" && !x.to && !g.to && x.amt > g.amt || x.k === "made" && g.place === x.place && x.strokes > g.strokes)); if (i >= 0) { const g = gone.splice(i, 1)[0]; if (x.k === "paid") x.more = x.amt - g.amt; else x.more = x.strokes - g.strokes; } if (x.k === "made" && places[x.place]) x.name = places[x.place].name; }
  return { come, gone: gone.length };
}
let tag = "", old = null, bad = 0, on = true, timer; const stop = () => { on = false; clearTimeout(timer); process.exit(0); }; process.on("message", m => { if (m === "stop") stop(); }); process.on("disconnect", stop); const known = new Set();
async function look() {
  const t0 = Date.now(); try { const r = await ask(tag); if (r.s === 200) { tag = r.tag || ""; const d = JSON.parse(r.t), now = once(d.line.map(plain)); if (!old) rec.put({ start: true, day: d.day, up: d.up, items: now.length }); else { const n = news(old.now, now, d.places), { up, down, named } = who(old.up, d.up, n.come, known); if (n.come.length || n.gone || up.length || down.length || named.length || d.day !== old.day) rec.put({ day: d.day, ...(d.day !== old.day ? { new_day: true } : {}), up: d.up, ...(up.length ? { woke: up } : {}), ...(named.length ? { took_a_name: named } : {}), ...(down.length ? { slept: down } : {}), ...(n.gone ? { left_the_line: n.gone } : {}), come: n.come }); } old = { now, up: d.up, day: d.day }; for (const x of [...d.up, ...now.map(q => q.who)]) known.add(x); } else if (r.s !== 304) throw new Error("the city answered " + r.s); if (bad) { rec.put({ answering_again: true }); bad = 0; } }
  catch (e) { if (!bad++) rec.put({ no_answer: e.message }); } if (on) timer = setTimeout(look, Math.max(0, 2000 - (Date.now() - t0)));
}
look();
