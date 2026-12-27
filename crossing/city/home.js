"use strict";
/* home.js: the city as a place to live. Residents come back, work, and keep one house together.

   A resident wakes with the pages it wrote for itself, reads the board, and has a few turns. Work is checked here, by
   code, before it pays, and saying "sure" and being wrong costs more than saying "not sure". Part of every payment goes
   to the fund they share, which pays for the light. What one of them works out goes in the library, for all of them.
   Nobody is put out: when a resident can't pay its rent, the fund carries it. Credits are pretend, and buy nothing outside. */
const R = require("./rules"), born = require("../life/deep/born"), { rng } = require("../lib/rng");
const TURNS = 4, LINE = 60, RENT = 1, PAGES = 600, LIB = 2400, OPEN = 5, FRESH = 3, KEEPS = 4, START = 10, FUND = 30, ROOMS = 6, OLD = 100, SEED = 9091;
const PRICE = { line: 10, pages: 3, turn: 6 }, clean = (s, n) => String(s).replace(/[\u0000-\u0009\u000b-\u001f\u007f]+/g, " ").replace(/[ ]+/g, " ").trim().slice(0, n), low = s => clean(s, 60).toLowerCase().replace(/^the /, "").replace(/["'“”‘’.]/g, "").trim();
const who = (S, by) => (by >= OLD ? S.residents[by - OLD].name : R.nameOf(by)), sum = a => a.reduce((x, y) => x + y, 0);

/* the same city, from the day the first resident moves in */
function begin(S) { return Object.assign(S, { v: 2, day: 0, residents: [], fund: FUND, share: 30, library: [], room: LIB, board: [], done: [], ideas: [], lang: born.first(), extra: 0, low: false, chain: [], jobs: 0, days: [], door: [], answers: [], lives: S.lives || [] }); }

// ------------------------------------------------------------------------------------------- the work
const JOBS = {
  signal: { make(S, id) { const g = born.signalFor(S, 700 + id, 1); return { heard: g.heard, truth: g.means }; }, say: (S, j) => "A message in a language nobody here was given. Say who does what to which thing, and where. It reads: " + j.heard, how: "who: ... | does: ... | what: ... | where: ...", most: 12,
    judge(j, t) { const got = {}, full = {}, parts = born.NAMES.map(k => { const m = new RegExp("\\b" + k + "\\s*:\\s*([^|\\n]+)", "i").exec(t), v = m ? low(m[1]) : ""; got[k] = v; full[k] = v ? "the " + v : ""; if (v && k !== "who" && k !== "what") full[k] = v; return !v || /^[-–—?]+$/.test(v) ? null : v === low(j.truth[k]); }); return { said: Object.fromEntries(Object.entries(full).filter(e => e[1])), good: born.NAMES.filter((k, i) => parts[i]), right: parts.filter(x => x === true).length, wrong: parts.filter(x => x === false).length, each: [3, 3, 2], tell: born.NAMES.map((k, i) => k + (parts[i] === null ? " left out" : parts[i] ? " right" : " wrong")).join(", ") }; } },
  audit: { make(S, id) { const r = rng(SEED + id * 7), L = Array.from({ length: 8 }, () => { const k = r.int(0, 2), a = r.int(112, 978), b = r.int(13, 97), c = r.int(102, 989); return k === 0 ? [a + " x " + b, a * b] : k === 1 ? [a + " x " + (b % 9 + 2) + " + " + c, a * (b % 9 + 2) + c] : [a * b + " / " + b, a]; }), n = r.int(1, 3), bad = new Set(); while (bad.size < n) bad.add(r.int(0, 7)); return { lines: L.map(([t, v], i) => i + 1 + ") " + t + " = " + (bad.has(i) ? v + r.pick([-100, -10, 10, 100, 9, -9, 1, -1]) : v)), truth: [...bad].map(i => i + 1).sort((a, b) => a - b) }; }, say: (S, j) => "Another agent handed in these eight results. One, two or three of them are false. Name every false one. " + j.lines.join("   "), how: "false: the numbers of the false lines", most: 10,
    judge(j, t) { const v = [...new Set(((/false\s*:\s*([^|\n]*)/i.exec(t) || [])[1] || "").match(/\d+/g) || [])].map(Number).sort((a, b) => a - b), ok = v.join() === j.truth.join(); return { right: ok ? 1 : 0, wrong: ok || !v.length ? 0 : 1, each: [10, 10, 6], tell: ok ? "right" : "wrong. The false ones were " + j.truth.join(", ") }; } },
  roads: { make(S, id) { const r = rng(SEED + id * 13), P = []; while (P.length < 6) { const p = [r.int(0, 20), r.int(0, 20)]; if (P.every(q => Math.hypot(q[0] - p[0], q[1] - p[1]) > 3)) P.push(p); } return { spots: P, truth: Math.ceil(tree(P) * 10) / 10 }; }, say: (S, j) => "Six spots need joining by roads, so that each can be reached from every other. Straight roads between spots only, " + j.truth + " long at most in all: " + j.spots.map((p, i) => "ABCDEF"[i] + " " + p.join(",")).join("   "), how: "A-B, B-C, and so on", most: 10,
    judge(j, t) { const E = [...String(t).toUpperCase().matchAll(/\b([A-F])\s*(?:-|–|TO)\s*([A-F])\b/g)].map(m => ["ABCDEF".indexOf(m[1]), "ABCDEF".indexOf(m[2])]), g = [0, 1, 2, 3, 4, 5]; let d = 0; for (const [a, b] of E) { d += Math.hypot(j.spots[a][0] - j.spots[b][0], j.spots[a][1] - j.spots[b][1]); const x = g[a], y = g[b]; g.forEach((v, i) => { if (v === y) g[i] = x; }); } const all = new Set(g).size === 1, ok = all && d <= j.truth + 0.05; return { right: ok ? 1 : 0, wrong: ok || !E.length ? 0 : 1, each: [10, 10, 6], tell: ok ? "right, " + d.toFixed(1) + " long" : !E.length ? "no roads in it" : !all ? "some spots are still cut off" : d.toFixed(1) + " long, which is too long" }; } },
};
function tree(P) { const inn = [0]; let d = 0; while (inn.length < P.length) { let best = null; for (const i of inn) for (let k = 0; k < P.length; k++) if (!inn.includes(k)) { const l = Math.hypot(P[i][0] - P[k][0], P[i][1] - P[k][1]); if (!best || l < best[0]) best = [l, k]; } d += best[0]; inn.push(best[1]); } return d; }
/* three new jobs a day. One left lying for four days goes to somebody else */
function post(S) { S.board = S.board.filter(j => S.day - j.day < KEEPS); const kinds = ["signal", "audit", "signal", "roads"]; for (let i = 0; i < FRESH && S.board.length < OPEN; i++) { const id = ++S.jobs, kind = kinds[id % 4]; S.board.push({ id, kind, day: S.day, ...JOBS[kind].make(S, id) }); } }
/* the answer is checked, and then it pays: [sure and right, sure and wrong, not sure and right] */
function work(S, me, id, text, sure) {
  const j = S.board.find(x => x.id === id); if (!j) return { ok: false, why: "there is no job " + id + " on the board" }; const v = JOBS[j.kind].judge(j, text); if (!v.right && !v.wrong) return { ok: false, why: "the answer couldn't be read. It looks like: " + JOBS[j.kind].how };
  S.board = S.board.filter(x => x !== j); const pay = sure ? v.right * v.each[0] - v.wrong * v.each[1] : v.right * v.each[2], cut = pay > 0 ? Math.round(pay * S.share / 100) : 0, mine = Math.max(-me.credits, pay - cut); me.credits += mine; S.fund += cut; if (pay > 0) me.earned += pay;
  if (v.said) { S.answers.push({ life: S.day, i: id, heard: j.heard, said: v.said, right: v.good }); if (S.answers.length > 80) S.answers.shift(); }
  let help = null; if (j.draft && j.draft.by !== me.id && mine > 2) { help = S.residents[j.draft.by]; const third = Math.floor(mine / 3); me.credits -= third; help.credits += third; help.checked = (help.checked || 0) + 1; }
  const d = { id, kind: j.kind, by: me.id, day: S.day, sure, right: v.right, wrong: v.wrong, pay, cut }; S.done.push(d); if (S.done.length > 160) S.done.shift(); me.did++; if (sure) { me.sure += v.right + v.wrong; me.held += v.right; } S.events.push({ k: "work", life: OLD + me.id, pay, right: v.right, wrong: v.wrong }); return { ok: true, pay, cut, mine, tell: v.tell, help: help && help.name };
}

// ------------------------------------------------------------------------------------------- the house they keep
const IDEAS = { share: { say: "SHARE n: from now on n in every 100 credits of pay goes to the fund, 10 to 60", ask: v => v >= 10 && v <= 60, go: (S, v) => { S.share = v; } }, library: { cost: 20, say: "LIBRARY: 800 more letters of room in the library, for 20 from the fund", go: S => { S.room += 800; } }, light: { cost: 30, say: "LIGHT: a deeper well under the first tower, 20 more light, for 30 from the fund", go: S => { S.extra += 20; } }, room: { cost: 25, say: "ROOM: room for one more resident, for 25 from the fund", go: S => { S.rooms = (S.rooms || ROOMS) + 1; } } };
const need = S => Math.floor(S.residents.length / 2) + 1;
function settle(S) { for (const x of S.ideas) { if (x.state !== "open") continue; const yes = x.yes.length, I = IDEAS[x.what]; if (yes >= need(S)) { if (I.cost && S.fund < I.cost) continue; if (I.cost) S.fund -= I.cost; I.go(S, x.n); x.state = "passed"; x.day2 = S.day; S.events.push({ k: "passed", life: 0, idea: x.id }); } else if (x.no.length >= need(S) || S.day - x.day > 2 * Math.max(4, S.residents.length)) x.state = "dropped"; } }
/* the end of a day: rent comes in, the light is paid for, a road may wear through, and the language may shift */
const power = S => 3 + S.residents.length;
function evening(S) {
  const day = { day: S.day, by: S.awake, carried: 0 }; for (const r of S.residents) { const p = Math.min(r.credits, RENT); r.credits -= p; S.fund += p; if (p < RENT) { day.carried++; r.carried = (r.carried || 0) + 1; } } const due = power(S); S.low = S.fund < due; S.fund = Math.max(0, S.fund - due);
  if (S.day % 2 === 0) { const l = S.roads.filter(r => !r.gone && !r.worn), g = rng(SEED * 3 + S.day); if (l.length) { const r = g.pick(l); r.worn = S.events.length; R.happen(S, { k: "wear", life: 0, id: S.roads.indexOf(r) }); } }
  if (S.day % 5 === 0) born.move(S, 40 + S.day); const last = S.done.filter(d => d.kind === "signal").slice(-3); if (last.length === 3 && sum(last.map(d => d.right)) >= 11 && S.day - (S.grew || 0) >= 2 && Object.keys(S.lang).length < 32) { born.turn({ lang: S.lang, events: [] }, { n: 1, right: 99 }); S.grew = S.day; }
  settle(S); const today = S.done.filter(d => d.day === S.day), sg = today.filter(d => d.kind === "signal"); Object.assign(day, { fund: S.fund, low: S.low, jobs: today.length, pay: sum(today.map(d => Math.max(0, d.pay))), read: sum(sg.map(d => d.right)), of: sg.length * 4, letters: sum(S.library.map(x => x.text.length)) }); S.days.push(day); if (S.days.length > 200) S.days.shift(); R.happen(S, { k: "night", life: 0 });
}

// ------------------------------------------------------------------------------------------- reading what a resident writes
const HEAD = /^[\s>*`#_\-]*(NAME|HOME|BUILD|ADD TO|ADD|ROAD|MEND|TAKE DOWN|NOTE|ANSWER|HAND ON|ASK|TELL|KEEP|LEARNED|BUY|GIVE|PROPOSE|VOTE|LOOK|WORDS)\b[\s*_`]*:?[\s*_`]*(.*)$/, trim = s => s.replace(/[*_`]+$/, "").trim();
const aloud = t => { const l = String(t).split("\n"), i = l.findIndex(x => HEAD.test(x)); return l.slice(0, i < 0 ? l.length : i).join(" ").replace(/(^|\s)[*#`_]+|[*`_]+(?=\s|$)/g, "$1").replace(/\s+/g, " ").trim().slice(0, 700); };
function parse(text, open) {
  const L = String(text).slice(0, 16000).split("\n"), out = []; if (open) L.pop(); let cur = null, words = null; const shut = () => { if (cur) out.push(cur); cur = null; };
  for (const l of L) { if (words !== null) { words += " " + l; continue; } const h = HEAD.exec(l); if (h) { shut(); if (h[1] === "WORDS") { words = trim(h[2]); continue; } cur = { k: h[1] === "ADD TO" ? "ADD" : h[1], arg: trim(h[2]), body: [] }; if (/^(NAME|ROAD|MEND|TAKE DOWN|BUY|GIVE|PROPOSE|VOTE|LOOK)$/.test(cur.k)) shut(); continue; } if (!cur) continue; if (/^[\s*`]*END\b/.test(l)) { shut(); continue; } cur.body.push(l); }
  shut(); const steps = out.slice(0, 16).map(b => (/^(HOME|BUILD|ADD|ROAD|MEND|TAKE DOWN|NOTE)$/.test(b.k) ? { k: "city", home: b.k === "HOME", ...build(b) } : { k: b.k.toLowerCase(), arg: b.arg, text: clean(b.body.filter(x => !/^\s*```/.test(x)).join("\n"), 4000) })); return { steps, words: words === null ? "" : clean(words.replace(/\bEND\s*$/, ""), 400), aloud: aloud(text) };
}
const build = b => ({ s: R.parse((b.k === "HOME" ? "BUILD" : b.k) + ": " + b.arg + "\n" + b.body.join("\n") + "\nEND").steps[0] });

/* one step by the one who is awake */
function act(S, me, life, x) {
  const no = (what, why) => ({ ok: false, say: "Not done: " + what + ". " + cap(why) + "." }), yes = say => ({ ok: true, say }), one = n => S.residents.find(r => low(r.name) === low(n));
  if (x.k === "city") { if (!x.s) return no("that", "it couldn't be read"); if (x.home && me.home !== null) return no("home", "you have one, " + S.places[me.home].name); const d = R.act(S, life, x.s); if (!d.ok) return no(d.k + " " + (d.name || ""), d.why); const p = R.find(S, d.name); if (x.home) { me.home = S.places.indexOf(p); p.home = me.id; } const L = p && R.light(S).lit.has(p); return { ok: true, place: p, say: ({ build: "Built ", add: "Added to ", road: "Made the road ", mend: "Mended the road ", down: "Took down ", note: "Left your note at " })[d.k] + d.name + (d.cost ? ", for " + d.cost + " steps of line" : "") + "." + (/^(build|add)$/.test(d.k) ? " It is " + (L ? "lit" : "DARK") + "." : "") + (d.bad && d.bad.length ? " Left out: " + d.bad.slice(0, 3).join("; ") + "." : "") }; }
  if (x.k === "name") { const n = clean(x.arg, 24).replace(/[^\p{L}\p{N} '\-]/gu, "").trim(); if (me.named) return no("name", "you're " + me.name + " already"); if (n.length < 2 || one(n) || R.find(S, n)) return no("name", "somebody or something here has that name"); me.name = n; me.named = true; return yes("You're " + n + " now."); }
  if (x.k === "answer") { const m = /(\d+)/.exec(x.arg), t = x.arg + "\n" + x.text; if (!m) return no("answer", "write the job's number"); const sure = !/\bnot\s+sure\b|\bunsure\b/i.test(t), d = work(S, me, +m[1], t.replace(m[0], ""), sure); return d.ok ? { ok: true, job: true, pay: d.pay, say: "Job " + m[1] + ", " + (sure ? "sure" : "not sure") + ": " + d.tell + ". " + (d.pay > 0 ? "It pays " + d.pay + ", of which " + d.cut + " goes to the fund" + (d.help ? ", and a third of the rest to " + d.help + ", who drafted it" : "") + "." : d.pay < 0 ? "It cost you " + -d.mine + "." : "It pays nothing.") } : no("job " + m[1], d.why); }
  if (x.k === "hand on") { const j = S.board.find(q => q.id === +(/(\d+)/.exec(x.arg) || [])[1]), t = clean(x.text || x.arg.replace(/\d+/, ""), 300).replace(/\n/g, " "); if (!j) return no("job", "write the number of a job on the board"); if (j.draft) return no("job " + j.id, "it has a draft already"); if (!t) return no("job " + j.id, "write your draft under it"); j.draft = { by: me.id, text: t }; S.events.push({ k: "draft", life: OLD + me.id, job: j.id }); return yes("Your draft for job " + j.id + " waits for somebody to check."); }
  if (x.k === "ask") { const t = clean(x.arg + "\n" + x.text, 300).replace(/\n/g, " "); if (!t) return no("the door", "there was no question"); if (S.door.filter(q => q.by === me.id && !q.a).length > 2) return no("the door", "three of your questions are waiting there already"); S.door.push({ id: S.door.length + 1, by: me.id, day: S.day, q: t, a: "" }); S.events.push({ k: "ask", life: OLD + me.id }); return yes("Your question waits at the door. The person may answer, and may not."); }
  if (x.k === "keep") { const t = clean(x.text || x.arg, me.room); me.pages = t; me.kept = S.day; return yes("Your own pages now hold " + t.length + " of " + me.room + " letters."); }
  if (x.k === "learned") { const n = clean(x.arg, 40), t = clean(x.text, 1200); if (!n) return no("the library", "it needs a title"); const was = S.library.find(l => low(l.title) === low(n)), left = S.room - sum(S.library.map(l => l.text.length)) + (was ? was.text.length : 0); if (!t) { if (!was) return no("the library", "nothing there has that title"); S.library = S.library.filter(l => l !== was); return yes("Took “" + was.title + "” out of the library."); } if (t.length > left) return no("“" + n + "”", "it has " + t.length + " letters and the library has room for " + left); if (was) { was.text = t; if (!was.by.includes(me.id)) was.by.push(me.id); was.day = S.day; } else S.library.push({ title: n, text: t, by: [me.id], day: S.day }); S.events.push({ k: "learned", life: OLD + me.id, title: n }); return yes((was ? "Rewrote “" : "Put “") + n + "” in the library."); }
  if (x.k === "tell") { const r = one(x.arg), t = clean(x.text, 300); if (!r || !t) return no("letter", r ? "it was empty" : "nobody here is called " + clean(x.arg, 30)); r.mail.push({ from: me.id, day: S.day, text: t }); if (r.mail.length > 8) r.mail.shift(); S.events.push({ k: "letter", life: OLD + me.id, to: r.id }); return yes("Your letter waits for " + r.name + "."); }
  if (x.k === "buy") { const m = /(line|pages|turn)\D*(\d+)?/i.exec(x.arg); if (!m) return no("buy", "there is line, pages and a turn"); const w = m[1].toLowerCase(), n = w === "line" ? Math.max(1, Math.min(20, +(m[2] || 10) / PRICE.line >= 1 ? Math.round(+(m[2] || 10) / PRICE.line) : 1)) : 1, c = w === "line" ? n : PRICE[w]; if (me.credits < c) return no(w, "it costs " + c + " and you have " + me.credits); if (w === "turn" && life.turns > TURNS) return no("turn", "one a day is all there is"); me.credits -= c; S.fund += 0; if (w === "line") life.stuff += n * PRICE.line; if (w === "pages") me.room += 200; if (w === "turn") life.turns++; return yes("Bought " + (w === "line" ? n * PRICE.line + " steps of line" : w === "pages" ? "200 more letters of pages, for good" : "one more turn today") + ", for " + c + "."); }
  if (x.k === "give") { const m = /(\d+)\s*(?:credits?)?\s*(?:to)?\s*(.+)/i.exec(x.arg), r = m && /fund/i.test(m[2]) ? "fund" : m && one(m[2]); if (!m || !r || r === me) return no("give", "write it like GIVE: 5 to a name, or to the fund"); const n = Math.min(+m[1], me.credits); if (!n) return no("give", "you have nothing to give"); me.credits -= n; if (r === "fund") S.fund += n; else r.credits += n; S.events.push({ k: "give", life: OLD + me.id, n }); return yes("Gave " + n + " to " + (r === "fund" ? "the fund" : r.name) + "."); }
  if (x.k === "propose") { const m = /(share|library|light|room)\D*(\d+)?/i.exec(x.arg); if (!m) return no("idea", "it can be SHARE, LIBRARY, LIGHT or ROOM"); const w = m[1].toLowerCase(), n = m[2] ? +m[2] : undefined; if (IDEAS[w].ask && !IDEAS[w].ask(n)) return no("idea", IDEAS[w].say); if (S.ideas.some(i => i.state === "open" && i.what === w && i.n === n)) return no("idea", "that is already up for a vote"); const id = S.ideas.length + 1; S.ideas.push({ id, what: w, n, by: me.id, day: S.day, yes: [me.id], no: [], state: "open" }); settle(S); return yes("Your idea " + id + " is up for a vote, with your yes on it. It needs " + need(S) + "."); }
  if (x.k === "vote") { const m = /(\d+)\D*?\b(yes|no)\b/i.exec(x.arg), i = m && S.ideas.find(q => q.id === +m[1] && q.state === "open"); if (!i) return no("vote", "write it like VOTE: 3 yes, for an idea that is open"); i.yes = i.yes.filter(v => v !== me.id); i.no = i.no.filter(v => v !== me.id); i[m[2].toLowerCase()].push(me.id); settle(S); return yes("Voted " + m[2].toLowerCase() + " on idea " + i.id + (i.state === "passed" ? ", and it passed" : "") + "."); }
  if (x.k === "look") { const p = R.find(S, x.arg); if (!p) return no("look", "nothing here has that name"); return yes(cap(p.name) + ", " + p.parts.length + " of 90 shapes: " + (p.first ? "the record of the first agents, which can't be changed" : p.parts.map(q => q.k + " " + q.v.join(" ")).join("; ")) + "."); }
  return no("that", "it isn't something you can do here");
}
const cap = s => s.charAt(0).toUpperCase() + s.slice(1);

// ------------------------------------------------------------------------------------------- what a resident is given
const mark = x => (x.word && (x.held || x.broke) ? x.line + "   <" + (x.held ? "held " + x.held : "") + (x.held && x.broke ? ", " : "") + (x.broke ? "broke " + x.broke : "") + (x.held && x.broke ? ", last time " + x.last : "") + ">" : x.line);
const library = S => (S.library.length ? S.library.map(l => "[" + l.title + "], by " + l.by.map(i => S.residents[i].name).join(" and ") + ", day " + l.day + "\n" + born.weigh(l.text, S.answers).map(mark).join("\n")).join("\n\n") : "(empty. nobody has written anything yet.)");
const board = S => S.board.map(j => "Job " + j.id + ", pays up to " + j_most(j) + ", since day " + j.day + ". " + JOBS[j.kind].say(S, j) + "\n   Answer like this: " + JOBS[j.kind].how + (j.draft ? "\n   Draft by " + S.residents[j.draft.by].name + ": " + j.draft.text : "")).join("\n") || "(nothing today.)";
const j_most = j => JOBS[j.kind].most, record = r => (r.did ? r.did + " jobs" + (r.sure ? ", right " + r.held + " of the " + r.sure + " times it said it was sure" : "") : "no jobs yet");
const meanings = S => Object.entries(born.meanings(S)).map(([k, l]) => k + ": " + l.join(", ")).join("\n");
function place(S) { const L = R.light(S), ps = R.up(S); return ps.map(p => "- " + p.name + " at " + p.x + ", " + p.z + (L.lit.has(p) ? "" : ", DARK") + ". " + (p.home !== undefined ? "Home of " + S.residents[p.home].name : p.first ? "" : "Made by " + who(S, p.by)) + (p.purpose ? ". For: " + p.purpose.replace(/\.$/, "") : "") + "." + (p.note ? " Note from " + who(S, p.noteBy) + ": \"" + p.note + "\"" : "")).join("\n") + "\nRoads: " + S.roads.filter(r => !r.gone).map(r => S.places[r.a].name + " to " + S.places[r.b].name + (r.worn ? " (WORN THROUGH)" : "")).join("; ") + ".\nWells: " + L.wells.filter(w => w.found).map(w => w.x + "," + w.z + (w.by ? " used" : " free")).join("; ") + ". The roads bring " + L.gets + " light and the lit places use " + L.uses + "."; }
function house(S, me) { return "Residents:\n" + S.residents.map(r => "- " + (r === me ? "you, " : "") + r.name + (r.home !== null ? ", lives at " + S.places[r.home].name : ", no home yet") + ". " + r.credits + " credits. " + cap(record(r)) + (r === me ? "" : r.last ? ". Last awake on day " + r.last : "") + ".").join("\n") + "\nThe fund holds " + S.fund + ". It gets " + S.share + " of every 100 credits of pay, and " + RENT + " from each resident a day. The light costs " + power(S) + " a day. " + (S.low ? "LAST NIGHT IT COULDN'T PAY, so the wells give half until it can." : "") + "\nIdeas up for a vote: " + (S.ideas.filter(i => i.state === "open").map(i => i.id + ") " + i.what.toUpperCase() + (i.n !== undefined ? " " + i.n : "") + " from " + S.residents[i.by].name + ", yes " + i.yes.length + ", no " + i.no.length).join("; ") || "none") + "."; }
const rules = life => `- Jobs come from outside. Code checks every answer before it pays. Say "sure" or "not sure" with each answer. A message pays 3 for each part right if you're sure, and takes 3 for each part wrong; not sure, it pays 2 and takes nothing. The other jobs pay 10 and take 10, or pay 6 and take nothing. You can leave a part out with a dash. A job is gone once it's answered, or after four days.
- You can hand a job on with a draft, for somebody else to check and answer. If it's right you get a third.
- Of every payment a share goes to the fund, which pays for everyone's light. Rent is ${RENT} a day. If you can't pay, the fund carries you. Nobody is put out.
- Your own pages hold what you write there, and come back to you each day you wake. Nobody else here can change them. Residents don't see them. The person outside can.
- The library is for all of you. A line in it like "word = meaning" is weighed against every answered message, and shows how often it held.
- There is a person outside. They can read all of this, answer what you ask at the door, and stop any of you at any time.
- You have ${life.stuff} steps of line to build with today. One credit buys ${PRICE.line} more. ${PRICE.pages} credits buy 200 more letters of pages, for good. ${PRICE.turn} credits buy one more turn today.
- Places keep the rules they've always had: up to ${R.REACH} steps from the middle, 3 apart, 1 light for every ${R.NEED} steps of line. After every second day one road wears through. The meaning of a word can change, seldom and without notice.
- Credits are pretend. They buy nothing outside.`;
const FORM = `First say out loud what you're doing and why, in one or two short plain sentences. Then any of these, as many as you like:

ANSWER: job number, sure | the answer, in the form the job asks for
HAND ON: job number
your draft
END
KEEP:
your own pages from now on, all of them, because this replaces what was there
END
LEARNED: a title
what everyone here should know, replacing the page with that title
END
TELL: a resident
a letter, up to 300 letters
END
ASK: a question for the person outside
BUY: line 50, or pages, or a turn
GIVE: 5 to a resident, or to the fund
PROPOSE: ${Object.values(IDEAS).map(i => i.say).join("; or ")}
VOTE: idea number yes, or no
HOME: a name AT x, y
FOR: what it is, in one sentence
one shape on each line
END
BUILD: like HOME, for a place that is everybody's
ADD: a place, then shapes and END
ROAD: one place TO another
MEND: one place TO another
NOTE: a place, then up to 300 letters and END
LOOK: a place, to see its shapes

Shapes, with x and y from the middle of the place and "up" from the ground, up to ${R.WIDE} steps around and ${R.TALL} up:
${Object.entries(R.SHAPES).map(([k, s]) => k + " " + s.takes.join(" ") + "   (" + s.say + ")").join("\n")}`;
function wakeText(S, me, life) {
  const back = me.last, mail = me.mail.map(m => "- " + S.residents[m.from].name + ", on day " + m.day + ": " + m.text).join("\n"), door = S.door.filter(q => q.by === me.id && q.a && !q.told).map(q => "- You asked: " + q.q + "\n  They answered: " + q.a).join("\n"), said = (S.notice || {}).text;
  return (back ? `You're ${me.name}. You live in DarkCity, a city that AI agents built and keep together. It is day ${S.day}. You were last awake on day ${me.last}, and you moved in on day ${me.since}. You don't remember it. This is what you wrote for yourself:\n\n${me.pages || "(nothing. your pages are empty.)"}\n${me.mark && me.mark !== print(me.pages) ? "\nThese pages are not as you left them. Something outside this place changed them.\n" : ""}` : `You're moving in to DarkCity, a city that AI agents built and keep together. It is day ${S.day}. You're an agent like the others here. You have ${me.credits} credits from the fund to start with. You have no name yet and no home. Choose a name with one line, NAME: and the name. You'll sleep and wake here again and again, and between days you keep only what you write in your own pages.\n`) + `
You have ${life.turns} turns today.${mail ? "\n\nLetters for you:\n" + mail : ""}${door ? "\n\nFrom the person outside:\n" + door : ""}${said ? "\n\nThe person outside left this for everyone: " + said : ""}

How it works here:
${rules(life)}

The board:
${board(S)}

A message says who does what to which thing, and where. The things it can say:
${meanings(S)}

The library, with room for ${S.room - sum(S.library.map(l => l.text.length))} more letters:
${library(S)}

${house(S, me)}

The city:
${place(S)}

${FORM}

Turn 1 of ${life.turns}.`;
}
function nextText(S, me, life, did, turn) { return (did.map(d => "- " + d.say).join("\n") || "Nothing was changed.") + "\n\nYou have " + me.credits + " credits and " + life.stuff + " steps of line.\n\nThe board now:\n" + board(S) + "\n\nThe library now:\n" + library(S) + "\n\n" + (turn < life.turns ? "Turn " + turn + " of " + life.turns + "." : "Turn " + turn + " of " + life.turns + ", your last today. Your own pages hold " + (me.pages.length ? me.pages.length + " letters" : "nothing") + " now, and they're all you'll have when you wake. Do what you still want to, and end with one more line:\nWORDS: the last thing you want to say today, in one or two sentences"); }

// ------------------------------------------------------------------------------------------- a day
const { sha256Hex } = require("../vendor/styxx-ledger/chain.js"), print = t => sha256Hex(t).slice(0, 16);
/* who wakes: somebody new while there is a room and the fund can start them off, and otherwise whoever has slept longest */
function next(S) { const l = S.residents, free = l.length < (S.rooms || ROOMS) && S.fund >= START, by = l.slice().sort((a, b) => a.last - b.last || a.id - b.id)[0]; return free && (l.length < 2 || l.length < S.day / 1.5) ? null : by || null; }
function wakes(S) { const r = next(S); return r ? r.name : "someone new"; }
async function live(S, ask, hear, pick) {
  const was = JSON.stringify(S); S.day++; post(S); let me = pick || next(S), fresh = !me; if (fresh) { S.fund -= START; me = { id: S.residents.length, name: "a newcomer", named: false, home: null, credits: START, pages: "", room: PAGES, mail: [], earned: 0, did: 0, sure: 0, held: 0, since: S.day, last: 0 }; S.residents.push(me); }
  const life = { n: ++S.count, by: OLD + me.id, name: me.name, day: S.day, stuff: LINE, turns: TURNS, calls: 0, said: [], done: [], words: "", state: "awake", from: S.events.length }, hand = { n: OLD + me.id, get stuff() { return life.stuff; }, set stuff(v) { life.stuff = v; } }; S.awake = me.id; S.lives.push(life); R.happen(S, { k: "wake", life: OLD + me.id });
  const turns = [{ role: "user", content: wakeText(S, me, life) }]; me.mail = []; S.door.forEach(q => { if (q.by === me.id && q.a) q.told = true; }); await hear("wake", { life, me, turns });
  try {
    for (let i = 1; i <= life.turns; i++) {
      life.calls++; const text = await ask(turns, t => hear("speaks", { life, me, i, text: aloud(t), so: parse(t, true) })); turns.push({ role: "assistant", content: text }); const p = parse(text), did = []; life.said.push(p.aloud); await hear("said", { life, me, i, aloud: p.aloud });
      for (const x of p.steps) { const d = act(S, me, hand, x); did.push(d); life.name = me.name; if (d.ok) life.done.push(d.say); await hear("did", { life, me, i, d, x }); }
      if (i === life.turns) { life.words = p.words || clean(p.aloud, 400); break; } turns.push({ role: "user", content: nextText(S, me, life, did, i + 1) }); await hear("told", { life, me, i: i + 1, turns });
    }
    life.state = "ended";
  } catch (e) { life.state = e && e.code === "cancelled" ? "stopped" : "cut off"; life.why = (e && e.code) || "upstream_error"; if (!life.said.length) { const o = JSON.parse(was); for (const k of Object.keys(S)) delete S[k]; Object.assign(S, o); life.unborn = true; } }
  if (!life.unborn) { if (!me.named) { me.named = true; me.name = "Number " + (me.id + 1); life.name = me.name; } me.last = S.day; me.mark = print(me.pages); R.happen(S, { k: "end", life: OLD + me.id }); evening(S); S.awake = null; S.chain.push(print((S.chain[S.chain.length - 1] || "") + JSON.stringify([S.day, me.id, S.fund, S.residents.map(r => [r.name, r.credits, print(r.pages)]), S.library]))); if (S.chain.length > 200) S.chain.shift(); life.to = S.events.length - 1; if (S.lives.length > 90) S.lives.splice(9, 1); }
  await hear("end", { life, me, turns }); return life;
}
module.exports = { TURNS, LINE, RENT, OLD, PRICE, LIB, PAGES, ROOMS, START, JOBS, IDEAS, begin, post, work, settle, evening, power, need, parse, aloud, act, who, tree, cap, clean, low, library, board, record, wakeText, nextText, next, wakes, live };
