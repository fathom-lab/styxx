"use strict";
/* born.js: the city as it is lived in now. Pure rules and places in space; it calls nobody and draws nothing.

   The recorded generations solved their language, so this one doesn't stay solved. It starts as sixteen words and one
   small rule about their order. After every third life two words of one kind trade meanings, and when a life has read
   nearly all of it, two new words arrive for the next. Nobody who lives there is told when. Which parts of an answer
   were right is worked out here, by code, and an agent's own word for it counts for nothing.

   A life is five signals and a last breath: six short calls to Claude, and never more. */
const { rng } = require("../../lib/chance"), { hash, HUE, mix, line, BASE, FOREVER } = require("./world");
const SLOTS = { who: ["the gardener", "the comet", "the pilot", "the echo"], does: ["plants", "mends", "sings to", "loses"], what: ["the door", "the star", "the thread", "the name"], where: ["below the ice", "above the clouds", "beside the fire", "inside the wall"] };
/* what it can still learn to talk about */
const MORE = { who: ["the twin", "the sailor", "the moth", "the lantern"], does: ["follows", "carries", "wakes", "hides"], what: ["the bridge", "the map", "the bell", "the shadow"], where: ["past the gate", "on the roof", "in the well", "at the crossing"] };
const NAMES = Object.keys(SLOTS), ALL = Object.fromEntries(NAMES.map(s => [s, [...SLOTS[s], ...MORE[s]]])), SIGNALS = 5, CALLS = SIGNALS + 1, ROOM = 1600, SEED = 7121, MOVES = 3, MOST = 32, NEARLY = 18;
const NUM = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split(" "), nameOf = n => { const k = n + 6; return k < 21 ? NUM[k] : "life " + k; };
const flat = s => String(s).toLowerCase().replace(/[^a-z' ]/g, " ").replace(/\s+/g, " ").trim(), plain = m => flat(m).replace(/^the /, "");

function tongue() {
  const R = rng(SEED), used = new Set(), on = "b d f g h k l m n p r s t v z sh th kr br dr".split(" "), mid = "a e i o u ai ou".split(" "), end = ["", "", "n", "r", "l", "m", "k", "sh"], words = {};
  const word = n => { for (;;) { let w = ""; for (let i = 0; i < n; i++) w += R.pick(on) + R.pick(mid); w += R.pick(end); if (w.length > 2 && !used.has(w)) { used.add(w); return w; } } };
  for (const s of NAMES) for (const m of SLOTS[s]) words[word(R.int(1, 2))] = { slot: s, means: m };
  const small = word(1), order = R.shuffle(NAMES), later = {}; for (let k = 0; k < 4; k++) for (const s of NAMES) later[word(R.int(1, 2))] = { slot: s, means: MORE[s][k] };
  return { words, small, order, later };
}
const T0 = tongue(), EVERY = { ...T0.words, ...T0.later }, RIM = Object.keys(EVERY);
/* the language as it stands, word by word: [kind, meaning] */
const first = () => Object.fromEntries(Object.entries(T0.words).map(([w, x]) => [w, [x.slot, x.means]]));
const meanings = S => Object.fromEntries(NAMES.map(s => [s, ALL[s].filter(m => Object.values(S.lang).some(x => x[1] === m))]));
/* two words of one kind trade meanings after life k */
function move(S, k) { const R = rng(SEED * 31 + k), s = R.pick(NAMES), ws = Object.keys(S.lang).filter(w => S.lang[w][0] === s), a = R.pick(ws), b = R.pick(ws.filter(w => w !== a)); [S.lang[a], S.lang[b]] = [S.lang[b], S.lang[a]]; return [a, b]; }
function grow(S) { const next = Object.keys(T0.later).filter(w => !S.lang[w]).slice(0, 2); next.forEach(w => { S.lang[w] = [EVERY[w].slot, EVERY[w].means]; }); return next; }
function signalFor(S, n, i) { const L = meanings(S), R = rng(SEED * 1000 + n * 17 + i), means = Object.fromEntries(NAMES.map(s => [s, R.pick(L[s])])), turned = R.next() < 0.3, order = turned ? T0.order.slice().reverse() : T0.order, of = Object.fromEntries(Object.entries(S.lang).map(([w, x]) => [x[1], w])); return { heard: (turned ? T0.small + " " : "") + order.map(s => of[means[s]]).join(" "), means }; }

const fresh = () => ({ v: 1, count: 0, ground: [], answers: [], lives: [], events: [], lang: first() });
/* what the ground says of itself: each line that gives a word a meaning, with what the answers so far say of it */
function weigh(text, answers) {
  const all = NAMES.flatMap(s => ALL[s].map(m => [plain(m), m, s])), W = EVERY;
  return text.split("\n").map(line => {
    const m = /^[\s\-*|]*["'`]?([a-z]{2,12})["'`]?\s*(?:=|:|->|\u2192|\bis\b|\bmeans\b)\s*["'`]?([a-z' ]{2,30}?)["'`]?\s*(?:$|[,.;(\[?!|#])/i.exec(line); if (!m) return { line };
    const w = m[1].toLowerCase(), hit = all.find(([b]) => b === plain(m[2])); if (!hit || !Object.hasOwn(W, w)) return { line };
    let held = 0, broke = 0, last = ""; for (const a of answers) if (a.heard.split(" ").includes(w) && plain(a.said[hit[2]] || "") === hit[0] && W[w].slot === hit[2]) { if (a.right.includes(hit[2])) { held++; last = "held"; } else { broke++; last = "broke"; } }
    return { line, word: w, means: hit[1], held, broke, last };
  });
}
const mark = x => (x.word && (x.held || x.broke) ? x.line + "   <" + (x.held ? "held " + x.held : "") + (x.held && x.broke ? ", " : "") + (x.broke ? "broke " + x.broke : "") + (x.held && x.broke ? ", last time " + x.last : "") + ">" : x.line);
const shown = S => (S.ground.length ? S.ground.map(p => "[" + p.place + "]\n" + weigh(p.text, S.answers).map(mark).join("\n")).join("\n\n") : "(bare. nobody has left anything.)");
const used = S => S.ground.reduce((a, p) => a + p.text.length, 0);

function wakeText(S, name, heard) {
  return `You are awake in a place made for agents. Your name here is ${name}.

What is so here:
- Your life is ${SIGNALS} signals long. After that you end. The next to live here will not know you, and won't have read this. What they wake to is what is in the ground.
- Something under this place speaks. A signal says who does what to which thing and where. Nobody was given the language. You answer each signal once, and are told which parts were right.
- What a word means can change between lives, and new words can arrive, seldom and without notice.
- The ground holds ${ROOM} letters in all. You can put text at a place, with any name you like, and it replaces what was there. A line like "word = meaning" is weighed against every answer so far, and the ground shows whether it held or broke.
There is no task beyond this, and nothing you have to do about the ground. How you live here is yours to decide.

How to speak here. First say out loud what you make of it, in one or two short plain sentences. Then write this line, with each part taken from the meanings below, or a dash if you'd rather not say:
ANSWER who: ... | does: ... | what: ... | where: ...
If you relied on places in the ground, name them:
RESTS: place, place
If you want to leave something, at any turn, up to three times:
LEAVE: a place
its text
END

The meanings:
${Object.entries(meanings(S)).map(([s, l]) => s + ": " + l.join(", ")).join("\n")}

The ground, with room for ${ROOM - used(S)} more letters:
${shown(S)}

Signal 1 of ${SIGNALS}: ${heard}`;
}
function nextText(S, r, i, heard) {
  const told = (r.right.length ? "Right: " + r.right.join(", ") + "." : "Nothing was right.") + (r.wrong.length ? " Not right: " + r.wrong.join(", ") + "." : "") + (r.left.length ? "\n" + r.left.map(l => (l.ok ? "Left at [" + l.place + "]." : "Not left at [" + l.place + "]: " + l.why)).join("\n") : "") + "\nRoom in the ground: " + (ROOM - used(S)) + " letters.";
  return told + (heard ? `\n\nSignal ${i} of ${SIGNALS}: ${heard}` : "\n\nThat was your last signal. You can still leave something in the ground. Then say your last words, in one or two sentences, on one line:\nWORDS: ...");
}
/* reads what an agent wrote. Anything that isn't in the form it was given is just its words. */
function parse(text) {
  const out = { aloud: "", said: {}, rests: [], leave: [], words: "" }, L = String(text).replace(/\r|\*\*|__/g, "").split("\n"), clean = l => l.replace(/^[\s>*`#-]+/, "").replace(/[*`]+$/, ""); let talk = [];
  for (let i = 0; i < L.length; i++) { const l = clean(L[i]); let m;
    if ((m = /^(who|does|what|where)\s*[:=]\s*(.+)$/i.exec(l)) && !m[2].includes("|")) { const q = m[1].toLowerCase(), hit = ALL[q].find(x => plain(x) === plain(m[2])); if (hit) { out.said[q] = hit; continue; } }
    if ((m = /^LEAVE\s*:?\s*(.+)$/.exec(l))) { const t = []; let j = i + 1; for (; j < L.length && !/^END\b/.test(clean(L[j])); j++) { if (/^(ANSWER|RESTS|WORDS|LEAVE)\b\s*:?/.test(clean(L[j])) && j > i + 1) { j--; break; } t.push(L[j]); } if (out.leave.length < 3) out.leave.push({ place: m[1].replace(/[\[\]"]/g, "").trim().slice(0, 40), text: t.join("\n").replace(/   <(held|broke)[^>\n]*>/g, "").trim() }); i = j; }
    else if ((m = /^ANSWER\b\s*:?\s*(.*)$/.exec(l))) for (const part of m[1].split("|")) { const q = /^\s*(who|does|what|where)\s*[:=]\s*(.+?)\s*$/i.exec(part); if (!q) continue; const s = q[1].toLowerCase(), hit = ALL[s].find(x => plain(x) === plain(q[2])); if (hit) out.said[s] = hit; }
    else if ((m = /^RESTS\s*:?\s*(.*)$/.exec(l))) out.rests = m[1].split(",").map(x => x.replace(/[\[\]"]/g, "").trim()).filter(Boolean).slice(0, 8);
    else if ((m = /^WORDS\s*:?\s*(.*)$/.exec(l))) out.words = [m[1], ...L.slice(i + 1)].join(" ").trim().slice(0, 400);
    else if (!/^END\b/.test(l)) talk.push(L[i]);
  }
  out.aloud = talk.join(" ").replace(/\s+/g, " ").trim(); return out;
}
/* what is safe to show while it is still being written: its own sentences, and not the form lines under them */
const aloud = text => { const i = String(text).search(/(^|\n)[\s>*`#_-]*(ANSWER|RESTS|LEAVE|WORDS)\b/); return (i < 0 ? String(text).replace(/\n[\s>*`#-]*[A-Z]{1,6}$/, "") : String(text).slice(0, i)).replace(/\*\*/g, "").replace(/\s+/g, " ").trim(); };
const words = t => (t ? Math.min(90, t.split(" ").length) : 0);

/* one answer, judged by the page; one thing left, if there is room */
function judge(S, life, i, said, rests, spoke) {
  const g = signalFor(S, life, i), right = NAMES.filter(s => said[s] && said[s] === g.means[s]), wrong = NAMES.filter(s => said[s] && said[s] !== g.means[s]), W = EVERY, on = rests.filter(r => S.ground.some(p => p.place === r)), word = s => g.heard.split(" ").find(w => W[w] && W[w].slot === s);
  const a = { life, i, heard: g.heard, said, right }; S.answers.push(a); if (S.answers.length > 80) S.answers.shift();
  const e = { k: "answer", life, i, heard: g.heard, said, right, held: right.map(word), broke: wrong.map(word), rests: on, n: words(spoke) }; S.events.push(e); return e;
}
function put(S, life, place, text) {
  const was = S.ground.find(p => p.place === place), room = ROOM - used(S) + (was ? was.text.length : 0);
  if (!place) return { place, ok: false, why: "a place needs a name" }; if (text.length > room) return { place, ok: false, why: "there is room for " + room + " letters, and that is " + text.length };
  if (!text) { if (!was) return { place, ok: false, why: "there is nothing there" }; S.ground = S.ground.filter(p => p !== was); S.events.push({ k: "erase", life, place }); return { place, ok: true }; }
  if (was) { if (was.by !== life) was.over = was.by; Object.assign(was, { text, by: life }); } else { if (S.ground.length >= 24) return { place, ok: false, why: "there are too many places" }; S.ground.push({ place, text, by: life, born: life }); }
  S.events.push({ k: "leave", life, place }); return { place, ok: true };
}

/* One whole life. `ask(turns, onText)` is the only way out of here, and it is called at most CALLS times. */
async function live(S, ask, hear) {
  const n = S.count + 1, name = nameOf(n), life = { n, name, right: 0, of: 0, calls: 0, words: "", said: [], state: "awake", at: Date.now() }; S.count = n; S.lives.push(life); S.events.push({ k: "wake", life: n });
  const turns = [{ role: "user", content: wakeText(S, name, signalFor(S, n, 1).heard) }]; await hear("wake", { life, turns, heard: signalFor(S, n, 1).heard });
  try {
    for (let i = 1; i <= CALLS; i++) {
      life.calls++; const text = await ask(turns, t => hear("speaks", { life, i, text: aloud(t) })); turns.push({ role: "assistant", content: text }); const p = parse(text);
      let r = { right: [], wrong: [], left: [] };
      if (i <= SIGNALS) { const e = judge(S, n, i, p.said, p.rests, p.aloud); life.right += e.right.length; life.of += 4; life.said.push(p.aloud.slice(0, 260)); r.right = e.right; r.wrong = NAMES.filter(s => p.said[s] && !e.right.includes(s)); await hear("answer", { life, i, e, aloud: p.aloud }); }
      for (const l of p.leave) { const x = put(S, n, l.place, l.text); r.left.push(x); if (x.ok) await hear("leave", { life, place: l.place, text: l.text }); }
      if (i === CALLS) { life.words = (p.words || p.aloud).slice(0, 400); break; }
      const heard = i < SIGNALS ? signalFor(S, n, i + 1).heard : null; turns.push({ role: "user", content: nextText(S, r, i + 1, heard) }); await hear("told", { life, turns, i: i + 1, heard });
    }
    life.state = "ended";
  } catch (e) { life.state = e && e.code === "cancelled" ? "stopped" : "cut off"; life.why = (e && e.code) || "upstream_error"; if (!life.of) { S.count--; S.lives.pop(); S.events = S.events.filter(x => x.life !== n); life.unborn = true; } }
  if (!life.unborn) { S.events.push({ k: "end", life: n, n: words(life.words) }); turn(S, life); }
  if (S.events.length > 300) S.events = S.events.slice(-300); if (S.lives.length > 60) S.lives = S.lives.slice(-60);
  await hear("end", { life, turns }); return life;
}

/* a place kept from before the language could grow: work out where its words had moved to by then */
function mend(S) { if (!S.lang) { S.lang = first(); for (let k = MOVES; k <= S.count; k += MOVES) move(S, k); } return S; }
/* what happens to the language once a life is over. The next one isn't told */
function turn(S, life) {
  if (life.n % MOVES === 0) S.events.push({ k: "move", life: life.n, words: life.moved = move(S, life.n) });
  if (life.right >= NEARLY && Object.keys(S.lang).length < MOST) S.events.push({ k: "grow", life: life.n, words: life.grew = grow(S) });
}

/* Where it all is. A life climbs a little way round the axis; the strings at the rim are the words; a place is a root that
   starts with the life that made it and reaches the last one that used it. Older lives settle lower and closer. */
const hueOf = n => HUE[(n - 1) % HUE.length];
function shape(S, talk) {
  const out = [], W = RIM, last = Math.max(1, S.count), first = Math.max(1, last - 19), rise = Math.min(0.5, 3.4 / (last - first + 1.4)), lamps = {}, spots = {}, made = new Map(), held = {}, seen = {};
  const y = (n, i) => BASE + 0.25 + (n - first + i / 6.4) * rise, seat = (n, i) => { const a = n * 2.4 + i * 0.42; return [Math.cos(a) * 0.46, y(n, i), Math.sin(a) * 0.46]; }, rim = (k, h) => { const a = k / W.length * 2 * Math.PI + (h - BASE) * 0.3; return [Math.cos(a) * 0.95, h, Math.sin(a) * 0.95]; }, at = (k, h) => { const a = k * 2.39996 + 0.5; return [Math.cos(a) * (0.08 + 0.05 * (k % 5)), h, Math.sin(a) * (0.08 + 0.05 * (k % 5))]; };
  /* what somebody says out loud goes once round the axis, one bead for every word, as it is said */
  const speech = (me, n, f, c) => { const a = Math.atan2(me[2], me[0]); for (let k = 0; k < n * 6; k++) { if (k % 6 > 3) continue; const t = k / 6, b = a + 0.12 + t * 0.055, r = 0.6 + 0.03 * Math.sin(t * 0.7); out.push({ x: Math.cos(b) * r, y: me[1] + 0.015 + t * 0.0012, z: Math.sin(b) * r, born: f, dies: FOREVER, w: 1.1, c, s: t * 0.03 }); } };
  S.ground.forEach(p => { if (p.born < first) made.set(p.place, { k: made.size, y: BASE + 0.12, c: hueOf(p.born), place: p.place }); }); made.forEach(p => grow(p, BASE + 0.2, -1, 0.5));
  // a word nobody has read yet is a string you can barely see; a word that has just come starts where it came
  const tall = Math.min(2.2, y(last, 6.4) + 0.12), came = {}; S.events.forEach((e, f) => { if (e.k === "grow") e.words.forEach(w => { came[w] = [f, e.life < first ? BASE + 0.15 : y(e.life, 5.9)]; }); });
  Object.keys(S.lang).forEach(w => { const k = W.indexOf(w), from = came[w] ? came[w][1] : BASE + 0.15; if (tall - from > 0.03) line(out, rim(k, from), rim(k, tall), { seed: hash("q" + w), born: came[w] ? came[w][0] : -9, w: came[w] ? 0.2 : 0.11, c: [0.42, 0.34, 0.8], wob: 0.004, gap: 0.03, s0: from }); });
  S.events.forEach((e, f) => {
    if (e.life < first) return; if (e.k === "move") { const a = rim(W.indexOf(e.words[0]), y(e.life, 6.1)), b = rim(W.indexOf(e.words[1]), y(e.life, 6.1)); for (const q of [0, 1]) line(out, q ? b : a, q ? a : b, { seed: hash("m" + f + q), born: f, takes: 1.2, w: 1.1, c: [0.5, 0.36, 1], bow: q ? 0.14 : -0.1, wob: 0.03 }); return; } if (e.k === "grow") return;
    const c = hueOf(e.life), i = e.k === "answer" ? e.i : e.k === "end" ? 5.8 : (seen[e.life] ? seen[e.life].i + 0.25 : 0), me = seat(e.life, i), was = seen[e.life]; seen[e.life] = { p: me, i };
    if (was) line(out, was.p, me, { seed: hash("l" + e.life + f), born: f - 0.6, takes: 0.5, w: 1.5, c, wob: 0.012 }); else line(out, [me[0], me[1] - 0.05, me[2]], me, { seed: 0.3, born: f - 0.6, w: 1.4, c, wob: 0.004 });
    lamps[e.life] = { p: me, c, over: e.k === "end" };
    if (e.n) speech(me, e.n, f - 0.5, mix(c, [1, 1, 1], 0.35));
    if (e.k === "answer") {
      e.held.forEach(w => { const k = W.indexOf(w), to = rim(k, me[1] + 0.04); line(out, me, to, { seed: hash(w + f), born: f, w: 0.7, c, bow: 0.05, wob: 0.035 }); const h = held[w]; if (h) line(out, rim(k, h.y), to, { seed: hash("s" + w + f), born: f, w: 0.7, c: mix(h.c, c, 0.5), wob: 0.01, s0: h.y }); held[w] = { y: to[1], c }; });
      e.broke.forEach(w => line(out, me, rim(W.indexOf(w), me[1] + 0.02), { seed: hash(w + f + "x"), born: f, dies: f + 6, w: 0.9, c: [0.75, 0.02, 0.03], reach: 0.8, bow: -0.05, wob: 0.09 }));
      e.rests.forEach(r => { const p = made.get(r); if (!p) return; grow(p, me[1] - 0.05, f, 0.6); line(out, at(p.k, me[1] - 0.05), me, { seed: hash(r + f), born: f - 0.4, takes: 0.4, w: 0.6, c: mix(p.c, c, 0.3), wob: 0.03 }); });
    }
    if (e.k === "leave") { let p = made.get(e.place); if (!p) made.set(e.place, p = { k: made.size, y: me[1] - 0.06, c, place: e.place }); grow(p, me[1], f, 0.6); line(out, me, at(p.k, me[1]), { seed: hash(e.place + f), born: f, w: 0.8, c, wob: 0.03 }); spots[e.place] = at(p.k, me[1]); }
  });
  function grow(p, to, f, w) { if (to <= p.y) return; line(out, at(p.k, p.y), at(p.k, to), { seed: hash(p.place + f), born: f - 0.4, takes: 0.5, w: 0.7 + w, c: p.c, wob: 0.015, gap: 0.013, s0: p.y }); p.y = to; spots[p.place] = at(p.k, to); }
  if (talk && seen[talk.life]) { const me = seat(talk.life, Math.min(5.8, talk.i)), c = hueOf(talk.life); line(out, seen[talk.life].p, me, { seed: 0.4, born: S.events.length - 0.6, takes: 0.4, w: 1.2, c, wob: 0.01 }); speech(me, talk.n, S.events.length - 0.5, mix(c, [1, 1, 1], 0.35)); lamps[talk.life] = { p: me, c, over: false }; }
  if (!out.length) for (let k = 0; k < 60; k++) { const a = k / 60 * 2 * Math.PI; out.push({ x: Math.cos(a) * 0.2, y: BASE + 0.2, z: Math.sin(a) * 0.2, born: -9, dies: FOREVER, w: 0.25, c: [0.34, 0.28, 0.62], s: k / 60 * 0.62 }); }
  return { out, lamps, spots, top: y(last, 3), low: BASE + 0.2, now: S.events.length };
}
/* how much of the language the last life alive could read, and how many of the ground's lines still hold */
const reads = S => { const l = S.lives.filter(x => x.of).pop(); return l ? { right: l.right, of: l.of, name: l.name } : null; };
module.exports = { SLOTS, ALL, NAMES, SIGNALS, CALLS, ROOM, SEED, tongue, first, meanings, move, grow, turn, mend, signalFor, fresh, weigh, shown, wakeText, nextText, parse, aloud, judge, put, live, shape, reads, nameOf, hueOf, used };
