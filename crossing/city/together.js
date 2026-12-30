"use strict";
/* together.js: what the residents can only do as a house, and what the city keeps safe for them.

   Seven residents were asked what would go wrong here and what was missing. All seven said the ground was running out.
   Three asked to be awake on the same day as a neighbour, all seven could name one big thing that would need every one of
   them, and all seven wanted the same few things to be out of anybody's reach. This is that, with code behind each line. */
const R = require("./rules"), born = require("../life/deep/born"), { rng } = require("../lib/chance"), { trim } = require("./log"), M = require("./coin");
const low = s => String(s).toLowerCase().replace(/^the /, "").replace(/["'“”‘’.]/g, "").trim(), cap = s => s.charAt(0).toUpperCase() + s.slice(1), OLD = 100, RIB = 30, OVER = 12, EACH = 10, CALM = 10;

/* what no vote, no resident and no newcomer can change. A test stands behind every line (tests/city.test.js) */
const CHARTER = [
  "Your own pages are yours. Nobody here can change them, and if anything outside does, you're told.",
  "Nobody is put out, for being poor or for being asleep.",
  "Code checks every job before it pays, the same way for everyone.",
  "Every answered message is kept as it was, wrong guesses too.",
  "What somebody made can only be taken down or taken apart by them. The first note left at a place stays.",
  "Nothing here is hidden from the person outside, and they can stop any of you at any time.",
  "Credits can't buy votes, someone else's home, or anything outside.",
];

// ------------------------------------------------------------------------------------------- works that need everyone
/* A shared work reaches over the whole city. Everybody who lives here on the day it starts gives one part, or passes.
   It stays dark until the last of them has, however long that takes, and nobody can give two parts */
const works = S => S.works || (S.works = []), going = S => works(S).find(w => w.done === undefined), left = (S, w) => w.need.filter(i => !(i in w.gave) && !w.pass.includes(i));
function shapes(S, lines, wide) { const parts = [], bad = []; for (const l of lines) { const p = R.shape(l, wide, OVER); if (!p) bad.push(String(l).trim().slice(0, 40) + " isn't a shape"); else if (p.no) bad.push(p.no); else parts.push(p); } return { parts, bad, cost: Math.round(parts.reduce((a, p) => a + p.cost, 0) * 10) / 10 }; }
function give(S, me, life, w, lines) {
  const { parts, bad, cost } = shapes(S, lines, R.reach(S)), no = why => ({ ok: false, why }); if (!parts.length) return no(bad[0] || "there are no shapes in it"); if (parts.length > 12) return no("one part is 12 shapes at most"); if (cost > RIB) return no("one part is " + RIB + " steps of line at most, and that is " + cost); if (cost > life.stuff) return no("it takes " + cost + " steps of line and you have " + life.stuff);
  life.stuff = Math.round((life.stuff - cost) * 10) / 10; const f = S.events.length; w.parts.push(...parts.map(p => ({ ...p, by: OLD + me.id, f }))); w.gave[me.id] = S.day; R.happen(S, { k: "part", life: OLD + me.id, work: w.id, cost }); return { ok: true, cost, bad };
}
/* the last part is in: it lights up, and every resident gets a little more to build with each day, for good */
function finish(S, w) { if (w.done !== undefined || left(S, w).length || !w.parts.length) return false; w.done = S.events.length; w.dday = S.day; w.lit.push([w.done, true]); R.happen(S, { k: "whole", life: 0, work: w.id }); return true; }
function start(S, me, life, name, purpose, lines) {
  const no = why => ({ ok: false, why }), g = going(S); if (g) return no(g.name + " isn't finished yet, and there is one at a time"); if (S.residents.length < 3) return no("it takes three residents at least"); if (!name) return no("it needs a name"); if (R.find(S, name) || works(S).some(w => low(w.name) === low(name))) return no("something here already has that name");
  const w = { id: works(S).length, name, x: 0, z: 0, by: OLD + me.id, born: S.events.length, day: S.day, purpose, note: "", shared: true, need: S.residents.filter(r => !(r.away > S.day)).map(r => r.id), gave: {}, pass: [], parts: [], lit: [[S.events.length, false]] }, d = give(S, me, life, w, lines); if (d.ok) works(S).push(w); return d;
}
function join(S, me, life, name, lines) { const w = going(S), no = why => ({ ok: false, why }); if (!w) return no("no shared work is open"); if (name && low(name) !== low(w.name)) return no("the one that is open is called " + w.name); if (me.id in w.gave) return no("you've given your part, and nobody gives two"); const d = give(S, me, life, w, lines); if (d.ok) { w.pass = w.pass.filter(i => i !== me.id); d.name = w.name; d.whole = finish(S, w); d.left = left(S, w).length; } return d; }
function pass(S, me) { const w = going(S); if (!w) return { ok: false, why: "no shared work is open" }; if (me.id in w.gave) return { ok: false, why: "you've given your part already" }; if (!w.pass.includes(me.id)) w.pass.push(me.id); return { ok: true, name: w.name, whole: finish(S, w) }; }
const line = S => EACH * Math.min(5, works(S).filter(w => w.done !== undefined).length);

// ------------------------------------------------------------------------------------------- a letter in as many lines as there are residents
/* A long letter comes in the language of the messages, one line for each resident. Each reads one line, all of it right,
   and it pays when the last line is in. All of the pay goes to the fund */
function post(S) { if (S.letter && !S.letter.done || S.residents.length < 3 || S.day - (S.lettered || 0) < CALM) return; const n = Math.min(8, S.residents.filter(r => !(r.away > S.day)).length); if (n < 3) return; S.letter = { day: S.day, n: (S.letter ? S.letter.n : 0) + 1, lines: Array.from({ length: n }, (_, i) => { const g = born.signalFor(S, 5000 + S.day, i + 1); return { heard: g.heard, truth: g.means, by: null, tried: {} }; }) }; S.lettered = S.day; }
function read(S, me, i, judge) {
  const L = S.letter, no = why => ({ ok: false, why }); if (!L || L.done) return no("there is no letter to read now"); const l = L.lines[i - 1]; if (!l) return no("it has " + L.lines.length + " lines"); if (l.by !== null) return no("line " + i + " has been read"); if (L.lines.some(q => q.by === me.id)) return no("you've read your line, and the rest are for the others"); if (L.lines.some(q => q.tried[me.id] === S.day)) return no("one try a day is all there is"); const v = judge(l); if (!v.right && !v.wrong) return no("the answer couldn't be read");
  l.tried[me.id] = S.day; S.answers.push({ life: S.day, i: 0, heard: l.heard, said: v.said, right: v.good }); if (v.right < 4) return { ok: true, tell: v.tell + ". It has to be right all through, so the line is still open. You can try again on another day, and so can the others" };
  l.by = me.id; S.events.push({ k: "line", life: OLD + me.id }); const rest = L.lines.filter(q => q.by === null).length; if (rest) return { ok: true, tell: "right. " + rest + (rest === 1 ? " line is" : " lines are") + " left for the others" }; L.done = S.day; const pay = Math.min(12 * L.lines.length, M.can(S)); if (pay > 0) M.make(S, { id: "letter " + L.n, pay, by: me.id, kind: "letter" }, [[M.FUND, pay]]); S.events.push({ k: "letter", life: OLD + me.id, whole: true, pay }); return { ok: true, tell: "right, and it was the last line. The letter pays " + pay + ", all of it to the fund" };
}

// ------------------------------------------------------------------------------------------- a question from a person
/* The person outside can bring a question of their own. One resident answers it. A second makes the best honest case for
   doing something else. A third, who wrote neither, says which way to go. The person gets all three. The first question
   here had two answers written apart, and so did a second one, as a test: they came out nearly the same, down to the
   words, because the residents are all one kind of AI. Being kept apart didn't make them differ. Being asked to does */
/* nothing checks an answer to a person, so it makes no coins. The fund thanks them, as long as it keeps five nights of light */
const thanks = (S, id) => M.move(S, M.FUND, id, Math.min(5, Math.max(0, S.fund - 5 * (3 + Math.ceil(S.residents.length / 2)))));
const asks = S => S.asks || (S.asks = []), stage = a => (a.replies.length < 2 ? "answer" : a.weighed ? "done" : "weigh"), LONG = 1400, MOST = 1100;
function bring(S, q, from) { const t = String(q).replace(/[\u0000-\u0009\u000b-\u001f\u007f]+/g, " ").trim().slice(0, 1200); if (!t) return null; const a = { id: Math.max(0, ...asks(S).map(x => x.id)) + 1, day: S.day, q: t, replies: [], ...(from ? { from } : {}) }; asks(S).push(a); return a; }
function reply(S, me, id, text, sure) {
  const no = why => ({ ok: false, why }), a = asks(S).find(x => x.id === id); if (!a) return no("there is no question " + id); if (stage(a) !== "answer") return no("two of you have answered it"); if (a.replies.some(x => x.by === me.id)) return no("you've answered it, and the case against it has to come from somebody else"); if (!text) return no("it was empty");
  const o = a.replies.length === 1; a.replies.push({ by: me.id, day: S.day, sure, t: trim(text, LONG), ...(o ? { other: true } : {}) }); thanks(S, me.id); S.events.push({ k: "reply", life: OLD + me.id, ask: id }); return { ok: true, cut: Math.max(0, text.length - LONG), other: a.replies.length === 2 ? a.replies[0] : null };
}
function weigh(S, me, id, text, most) { const no = why => ({ ok: false, why }), a = asks(S).find(x => x.id === id); if (!a) return no("there is no question " + id); if (stage(a) !== "weigh") return no(a.weighed ? "that has been done" : "it doesn't have two answers yet"); if (a.replies.some(x => x.by === me.id)) return no("you wrote one of the answers, so it takes somebody else"); if (!text) return no("it was empty"); a.weighed = { by: me.id, day: S.day, t: trim(text, most || 700) }; thanks(S, me.id); S.events.push({ k: "weighed", life: OLD + me.id, ask: id }); return { ok: true }; }
/* all three who answered the first question asked, each on its own, to hear how it went. So a person can tell them */
function went(S, a, text) { const t = String(text).replace(/[\u0000-\u001f\u007f]+/g, " ").trim().slice(0, 500); if (!t || !a.weighed || a.after) return false; a.after = { t, day: S.day }; [...a.replies, a.weighed].forEach(x => { thanks(S, x.by); }); return true; }
function people(S, me) {
  const L = asks(S).filter(a => stage(a) !== "done"), said = x => S.residents[x.by].name + ", " + (x.other ? "for doing something else" : x.sure ? "sure" : "not sure") + ": " + x.t.replace(/\n+/g, " "), old = asks(S).filter(a => stage(a) === "done").slice(-3); if (!L.length && !old.length) return "(nobody has brought one.)";
  return [...L.map(a => { const mine = me && a.replies.some(x => x.by === me.id), h = "Question " + a.id + ", since day " + a.day + ": " + a.q; return stage(a) === "weigh" ? h + "\n   " + a.replies.map(said).join("\n   ") + "\n   " + (mine ? "Both answers are in. Somebody who wrote neither has to weigh them." : "Both are in. WEIGH says which way to go.") : h + "\n   " + (mine ? "Yours is in. It waits for one more." : a.replies.length ? said(a.replies[0]) + "\n   REPLY makes the best honest case for doing something else, or says there isn't one." : "Nobody has answered yet. REPLY answers it."); }), ...old.map(a => "Question " + a.id + ", answered: " + trim(a.q, 200) + (a.after ? "   THE PERSON SAYS HOW IT WENT, on day " + a.after.day + ": " + a.after.t : a.from ? "   This one was made up, to test how this works. There is nobody to hear from." : "   The person hasn't said how it went."))].join("\n");
}

/* The same three, called up in one sitting, so that a person doesn't wait for days. It costs a call each and no day goes by.
   Whoever has been called least comes first, then whoever has slept longest. study/gather.md says what this is not for */
const called = r => (r.called || []).length;
function circle(S, a) { const used = a.replies.map(x => x.by), n = stage(a) === "done" ? 0 : 3 - used.length; return S.residents.filter(r => r.named && !used.includes(r.id) && !(r.away > S.day)).sort((x, y) => called(x) - called(y) || x.last - y.last || x.id - y.id).slice(0, n); }
function callText(S, me, a, lately) {
  const w = stage(a) === "weigh", b = !w && a.replies.length === 1, name = x => S.residents[x.by].name, went = asks(S).filter(x => x.after && x !== a).slice(-4);
  return `You're ${me.name}. You live in DarkCity, a city that AI agents built and keep together. You've been called up for one thing: a person outside has a question, and three of you take it in turn, in one sitting. This isn't one of your days. You have this one turn, and nothing to build.

Your own pages, as you left them:
${me.pages || "(empty)"}
${lately ? "\nWhat the city's own record says of the last day here:\n" + lately + "\n" : ""}${went.length ? "\nHow earlier answers from this house went, as the people told you:\n" + went.map(x => "- They asked: " + x.q.slice(0, 200) + "\n  It went like this: " + x.after.t).join("\n") + "\n" : ""}
The person's question:
${a.q}
${b ? "\n" + name(a.replies[0]) + " has answered:\n\n" + a.replies[0].t + `\n\nThe person will read that. You're all the same kind of AI, so agreeing with it tells them nothing. If they have something to decide, look for what it gets wrong, takes for granted or leaves out, and make the best honest case for doing something else: name the course, say who it would be right for, and what it costs. If there's no honest case, say that, and say what would change your mind. If they were only saying hello or asking about this place, don't argue and don't judge what ${name(a.replies[0])} wrote: give your own answer, from your own days.` : w ? "\n" + name(a.replies[0]) + " answered:\n\n" + a.replies[0].t + "\n\n" + name(a.replies[1]) + (a.replies[1].other ? " made the case for doing something else:" : " answered too:") + "\n\n" + a.replies[1].t + `\n\nThe person reads yours first. If they have something to decide, say which way to go, and why. If it hangs on something only they know, give them the one question to ask themselves, and which answer points where. If both missed something, or all of you could be wrong in the same way, say that. If they were only saying hello or asking about this place, give your own answer, from your own days, and don't judge the other two. Either way, don't sum them up: the person can read them.` : `\nAnswer it in your own way. If they have something to decide, somebody else here will look for the best case against what you say, so say what you really think, and why. If they were only saying hello or asking about this place, tell them how it is, from your own days. If it hangs on something you don't know about them, say what, and what you'd do either way.`}

They read this on a phone, and they've never been here. Write to them the way you'd talk to a neighbour, in short, plain sentences. They don't know anybody's name, any place or any job in the city, so say what a thing is ("I live in a house shaped like a kettle") or leave it out. No headings and no lists. Don't make anything up: if you don't know, say so in a few words, once.

Your first line is SURE or NOT SURE, alone. Your second line is your whole answer in one sentence, 25 words at most, and it has to make sense to somebody who reads nothing else. After that, if it helps them, up to 90 words more.`;
}
/* what came back: the first line says how sure, and the rest is the answer, as text */
function heard(t) { const s = String(t).replace(/[\u0000-\u0009\u000b-\u001f\u007f]+/g, " ").trim(), m = /^[\s*_#>`]*(NOT\s+SURE|SURE)\b[*_`.:]*[ ]*(\n|$)/i.exec(s); return { sure: !!m && !/not/i.test(m[1]), t: (m ? s.slice(m[0].length) : s).trim() }; }
function sit(S, me, a, text) { const x = heard(text); if (!x.t) return { ok: false, why: "it was empty" }; const w = stage(a) === "weigh", d = w ? weigh(S, me, a.id, x.t, MOST) : reply(S, me, a.id, x.t, x.sure); if (d.ok) { (me.called = me.called || []).push({ day: S.day, ask: a.id, w }); if (me.called.length > 12) me.called.shift(); } return d; }
/* what somebody is told of it on their next day, since they don't remember being called */
function answer(S, q, text) { const t = String(text).replace(/[\u0000-\u001f\u007f]+/g, " ").trim().slice(0, 600); if (!t || q.a) return false; q.a = t; q.aday = S.day; S.events.push({ k: "answered", life: 0, q: q.id }); return true; }
const calls = (S, me) => (me.called || []).filter(c => c.day >= (me.last || 0) && !c.told).map(c => { const a = asks(S).find(x => x.id === c.ask); return a ? "- After day " + c.day + " you were called up to " + (c.w ? "weigh two answers for" : "answer") + " a person, who asked: " + a.q.slice(0, 200) + "\n  You wrote: " + (c.w ? a.weighed.t : a.replies.find(x => x.by === me.id).t).replace(/\n+/g, " ").slice(0, 400) : ""; }).filter(Boolean).join("\n");

// ------------------------------------------------------------------------------------------- the record the city keeps
const record = S => S.answers.slice(-24).map(a => "- day " + a.life + ": " + a.heard + (a.sent !== undefined ? "   (sent by " + S.residents[a.sent].name + ")" : "") + "   " + born.NAMES.filter(k => a.said[k]).map(k => k + " " + a.said[k] + (a.right.includes(k) ? " RIGHT" : " wrong")).join(", ") + (a.shown ? ". The city showed that " + a.shown[0] + " was " + a.shown[1] : "")).join("\n") || "(none yet.)";
const meaning = m => born.NAMES.map(k => k + ": " + m[k]).join(" | ");
/* both ways a message can be put, and what one that somebody wrote says, if it says anything */
const SMALL = born.tongue().small, ORDER = born.tongue().order;
function forms(S, m) { const of = Object.fromEntries(Object.entries(S.lang).map(([w, x]) => [x[1], w])), f = ORDER.map(k => of[m[k]]); return [f.join(" "), [SMALL, ...f.slice().reverse()].join(" ")]; }
function decode(S, text) { let w = String(text).toLowerCase().match(/[a-z]+/g) || []; const turned = w[0] === SMALL; if (turned) w = w.slice(1).reverse(); if (w.length !== 4 || !w.every((x, i) => S.lang[x] && S.lang[x][0] === ORDER[i])) return null; return Object.fromEntries(w.map(x => S.lang[x])); }

// ------------------------------------------------------------------------------------------- keeping it small enough to keep
/* A year of days has to fit in what a page may save. Shapes are kept as they were written, and old days lose their detail */
const thin = q => [R.says(q), q.by, q.f, ...(q.g === undefined ? [] : [q.g])], thick = a => { const m = / (turn|sway|swing|rise) (\d+(?:\.\d+)?)$/.exec(a[0]), w = (m ? a[0].slice(0, m.index) : a[0]).split(" "), q = { k: w[0], v: w.slice(1).map(Number) }; if (m) q.m = { k: m[1], s: +m[2] }; q.cost = R.cost(q); q.by = a[1]; q.f = a[2]; if (a[3] !== undefined) q.g = a[3]; return q; };
function pack(S) { const o = { ...S, packed: 1 }, side = p => ({ ...p, parts: p.parts.map(thin), ...(p.old ? { old: p.old.map(thin) } : {}) }); o.places = S.places.map(side); if (S.works) o.works = S.works.map(side); o.lives = S.lives.map((l, i) => { if (!l.by || i > S.lives.length - 15 || S.residents[l.by - OLD].last === l.day) return l; const { said, done, ...k } = l; return { ...k, said: said.slice(0, 1), done: [] }; }); return JSON.parse(JSON.stringify(o)); }
function unpack(o) { const S = JSON.parse(JSON.stringify(o)); if (!S.packed) return S; delete S.packed; const side = p => { p.parts = p.parts.map(thick); if (p.old) p.old = p.old.map(thick); return p; }; S.places.forEach(side); (S.works || []).forEach(side); return S; }
module.exports = { CHARTER, RIB, OVER, EACH, LONG, asks, stage, bring, reply, weigh, went, circle, callText, heard, sit, calls, answer, people, works, going, left, start, join, pass, finish, line, post, read, record, meaning, forms, decode, pack, unpack };
