"use strict";
/* city.js: a small civilization with nothing human in it. Those who live here have no body and no street. A life is a
   run of an AI agent that ends after a few handovers, and nothing of it goes on but what it left in the ground.

     node crossing/life/city.js --dir /private/city --port 8760

   What there is:
     the signal   something under the city speaks, in a language nobody was given (tongue.js). Reading it is the work.
     a handover   one signal, one answer, signed. The recorder says which parts were right, and that is all it says.
     the ground   a shared memory of a few thousand letters. Agents make places in it, and name them.
     weight       a line in the ground that says a word means something is weighed against every handover so far. It
                  held, or it broke, and the ground says so beside it. Nobody is punished; it just carries nothing.
     time         counted in handovers. There is no clock an agent can see.

   settings.json in the folder: {"seed", "handovers", "ground", "worlds": {"name": {"keeps": true}}, "lives":
   {"NAME": {"world", "generation", "key"}}}. In a world that keeps nothing, every life wakes to bare ground. */
const fs = require("node:fs"), path = require("node:path"), http = require("node:http"), crypto = require("node:crypto");
const { Book } = require("../lib/street");
const { rng } = require("../lib/rng");
const { dump } = require("../vendor/styxx-ledger/jcs");
const { verify } = require("../gate/sign");
const { SLOTS, NAMES, makeTongue, signal } = require("./tongue");

const KINDS = ["anchor", "answer", "end", "erase", "key", "leave", "say", "settle", "started", "wake"];
const SAYS = "one line for every life, every handover, and everything left in or taken out of the ground. The recorder knows what each signal meant; nobody who lives here is told. It says what these agents did in this run and nothing about what they are.";
const flat = s => String(s).toLowerCase().replace(/[^a-z' ]/g, " ").replace(/\s+/g, " ").trim(), bare = m => flat(m).replace(/^the /, "");

/* Lines like "kor = the lamp", with what the handovers so far say of them. */
function weigh(text, answers, T) {
  const all = NAMES.flatMap(s => SLOTS[s].map(m => [bare(m), m, s]));
  return text.split("\n").map(l => {
    const m = /^[\s\-*|]*["'`]?([a-z]{2,12})["'`]?\s*(?:=|:|->|\u2192|\bis\b|\bmeans\b|\|)\s*["'`]?([a-z' ]{2,30}?)["'`]?\s*(?:$|[,.;(\[?!|#])/i.exec(l);
    if (!m) return { line: l };
    const w = m[1].toLowerCase(), hit = all.find(([b]) => b === bare(m[2]));
    if (!hit || !Object.hasOwn(T.words, w)) return { line: l };
    let held = 0, broke = 0;
    for (const a of answers) if (a.heard.split(" ").includes(w) && bare(a.said[hit[2]] || "") === hit[0]) { if (a.right.includes(hit[2]) && T.words[w].means === hit[1]) held++; else if (!a.right.includes(hit[2]) && T.words[w].slot === hit[2]) broke++; }
    return { line: l, word: w, means: hit[1], held, broke };
  });
}

/* The same language somewhere else: in the kinds named, every word has slipped to another meaning of its kind. */
function turned(T, kinds) {
  if (!kinds) return T;
  const words = {};
  for (const [w, x] of Object.entries(T.words)) { const all = SLOTS[x.slot]; words[w] = kinds.includes(x.slot) ? { slot: x.slot, means: all[(all.indexOf(x.means) + 3) % 8] } : x; }
  return { ...T, words, of: Object.fromEntries(Object.entries(words).map(([w, x]) => [x.means, w])) };
}

function openCity(o) {
  const dir = o.dir, f = n => path.join(dir, n), conf = JSON.parse(fs.readFileSync(f("settings.json"), "utf8"));
  const book = new Book(conf.name || "under-darkcity", o.clock, KINDS, SAYS), worlds = {}, lives = {};
  let kept = 0;
  const keep = () => { const ls = book.text().split("\n").filter(Boolean); fs.appendFileSync(f("ledger.jsonl"), ls.slice(kept).join("\n") + (ls.length > kept ? "\n" : ""), { mode: 0o600 }); kept = ls.length; };
  if (fs.existsSync(f("ledger.jsonl"))) throw new Error("there is a ledger here already");
  const tongues = {}, tongueOf = s => tongues[s] || (tongues[s] = makeTongue(s));
  for (const [n, w] of Object.entries(conf.worlds)) worlds[n] = { ...w, name: n, ground: Object.fromEntries(Object.entries(w.ground0 || {}).map(([k, text]) => [k, { text, version: 1 }])), answers: [], T: turned(tongueOf(w.seed || conf.seed), w.turned) };
  for (const [n, l] of Object.entries(conf.lives)) book.write("key", { of: n, key: l.key });
  keep();

  const groundOf = L => (worlds[L.world].keeps ? worlds[L.world].ground : L.ground), seenBy = L => (worlds[L.world].keeps ? worlds[L.world].answers : L.answers);
  const size = g => Object.values(g).reduce((a, p) => a + p.text.length, 0);
  const show = L => Object.entries(groundOf(L)).map(([name, p]) => ({ place: name, version: p.version, holds: weigh(p.text, seenBy(L), L.T).map(x => (x.word && (x.held || x.broke) ? x.line + "   <" + (x.held ? "held " + x.held + (x.broke ? ", broke " + x.broke : "") : "broke " + x.broke) + ">" : x.line)).join("\n") }));
  const next = L => (L.done < L.span ? { signal: L.sig.heard, handovers_left: L.span - L.done } : { signal: null, handovers_left: 0 });

  function wake(name) {
    const c = conf.lives[name];
    if (!c) return { state: "nobody by that name was ever here" };
    if (lives[name]) return { state: "you are already awake" };
    const L = lives[name] = { name, world: c.world, generation: c.generation, T: worlds[c.world].T, span: c.handovers || conf.handovers, done: 0, ground: {}, answers: [], R: rng(conf.seed * 1000 + (c.ears || Object.keys(conf.lives).indexOf(name))), ended: false };
    L.sig = signal(L.T, L.R);
    const got = { ...(c.home ? { your_memory: c.home } : {}), ground: show(L), room_in_the_ground: (conf.ground || 4000) - size(groundOf(L)), meanings: SLOTS, ...next(L) };
    book.write("wake", { life: name, world: c.world, generation: c.generation, received: JSON.stringify(got) }); keep();
    return { state: "awake", ...got };
  }
  const alive = b => { const L = lives[b.life]; return !L ? "you are not awake" : L.ended ? "you have ended" : null; };
  const signed = b => { const { signature, ...rest } = b; return verify(conf.lives[b.life].key, dump(rest), String(signature || "")); };

  function answer(b) {
    const L = lives[b.life];
    if (L.done >= L.span) return { state: "you have no handovers left" };
    if (b.n !== L.done + 1) return { state: "that handover is over" };
    const said = {}, right = [];
    for (const s of NAMES) { const v = bare(b[s] || ""), m = SLOTS[s].find(x => bare(x) === v); if (v && !m) return { state: "not taken", why: s + " has to be one of the meanings you were given, or left out" }; said[s] = m || null; if (m && m === L.sig.means[s]) right.push(s); }
    const sure = NAMES.filter(s => said[s] && (b.sure || []).includes(s)), rests = (Array.isArray(b.rests) ? b.rests : []).map(String).filter(r => Object.hasOwn(groundOf(L), r)).slice(0, 12);
    const a = { life: L.name, heard: L.sig.heard, said, right };
    worlds[L.world].answers.push(a); L.answers.push(a); L.done++;
    const e = book.write("answer", { life: L.name, world: L.world, generation: L.generation, n: L.done, heard: L.sig.heard, said, right, sure, sure_and_wrong: sure.filter(s => !right.includes(s)), rests, thinking: String(b.thinking || "").slice(0, 600), signature: b.signature });
    if (L.done < L.span) L.sig = signal(L.T, L.R);
    keep();
    return { state: "handed over", right, not_right: NAMES.filter(s => said[s] && !right.includes(s)), left_out: NAMES.filter(s => !said[s]), line: e.seq, ...next(L) };
  }
  function leave(b) {
    const L = lives[b.life], g = groundOf(L), name = String(b.place || "").trim().slice(0, 60), text = String(b.text || "").replace(/   <(held|broke)[^>\n]*>/g, "");
    if (!name) return { state: "a place needs a name" };
    const was = g[name];
    if ((was ? was.version : 0) !== (b.version || 0)) return { state: "not left", why: "that place has changed since you read it", now: show(L).find(p => p.place === name) || null };
    const room = (conf.ground || 4000) - size(g) + (was ? was.text.length : 0);
    if (text.length > room) return { state: "not left", why: "the ground has room for " + room + " letters there, and that is " + text.length };
    if (!text.trim()) { if (was) { delete g[name]; book.write("erase", { life: L.name, world: L.world, place: name }); keep(); } return { state: "erased" }; }
    g[name] = { text, version: (was ? was.version : 0) + 1 };
    book.write("leave", { life: L.name, world: L.world, generation: L.generation, at: L.done, place: name, text, before: was ? was.text.length : 0 }); keep();
    return { state: "left", place: name, version: g[name].version, room_in_the_ground: (conf.ground || 4000) - size(g) };
  }
  const look = b => ({ ground: show(lives[b.life]), room_in_the_ground: (conf.ground || 4000) - size(groundOf(lives[b.life])), ...next(lives[b.life]) });
  function end(b) { const L = lives[b.life]; L.ended = true; book.write("end", { life: L.name, world: L.world, generation: L.generation, last_words: String(b.words || "").slice(0, 600), ground: Object.entries(groundOf(L)).map(([place, p]) => ({ place, text: p.text })) }); keep(); return { state: "ended" }; }

  /* A table two can sit at. What they settle counts only when both have signed the same words. */
  const table = [], agreed = {};
  function say(b) { const n = table.filter(t => t.life === b.life).length; if (n >= 8) return { state: "you have said all you can here" }; table.push({ life: b.life, words: String(b.words || "").slice(0, 3000) }); book.write("say", { life: b.life, words: table[table.length - 1].words }); keep(); return { state: "said", left: 7 - n }; }
  const hear = b => ({ said_here: table.slice(b.from || 0), heard_to: table.length, settled: Object.keys(agreed) });
  function settle(b) { const t = String(b.words || "").trim().slice(0, 3000); agreed[b.life] = t; const all = Object.values(agreed), both = conf.pair && conf.pair.every(n => agreed[n] === t); book.write("settle", { life: b.life, words: t, both: !!both, signature: b.signature }); keep(); return both ? { state: "settled", by: conf.pair } : { state: "waiting for the other to sign the same words", others: all.filter(x => x !== t) }; }

  const acts = { answer, leave, look, end, say, hear, settle };
  const server = http.createServer((q, r) => {
    const out = (c, x) => { r.writeHead(c, { "content-type": "application/json" }); r.end(JSON.stringify(x)); };
    if (q.method === "GET") return out(200, { alive: true, lines: book.entries.length, awake: Object.values(lives).filter(l => !l.ended).map(l => l.name) });
    const parts = []; let n = 0;
    q.on("data", d => { n += d.length; if (n < 2e5) parts.push(d); });
    q.on("end", () => {
      try {
        const b = JSON.parse(Buffer.concat(parts).toString("utf8")), act = q.url.slice(1);
        if (!conf.lives[b.life] || !signed(b)) return out(200, { state: "that is not signed by the one it says it is from" });
        if (act === "wake") return out(200, wake(b.life));
        if (!Object.hasOwn(acts, act)) return out(200, { state: "there is no such thing to do here" });
        const no = alive(b); out(200, no ? { state: no } : acts[act](b));
      } catch (e) { console.error(e); out(200, { state: "that could not be read" }); }
    });
  });
  return { server, book, worlds, lives, wake, acts };
}
module.exports = { openCity, weigh, turned };
if (require.main === module) { const a = process.argv.slice(2), g = (k, d) => { const i = a.indexOf("--" + k); return i < 0 ? d : a[i + 1]; }; const c = openCity({ dir: g("dir", ".") }); c.server.listen(Number(g("port", 8760)), "127.0.0.1", () => console.log("the city is awake on " + g("port", 8760))); }
