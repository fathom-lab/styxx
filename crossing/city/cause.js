"use strict";
/* cause.js: what somebody here is for, and what they're for together.

   Work and pay came first here, and nobody could say what it was all for. So each resident can write down an aim of its own.
   Nobody sets it, nobody pays for it, and nobody is judged by it. It comes back on waking, before the work does, with how far
   along it is if it can be counted.

   A cause is an aim that several of them put credits behind. In a town of a hundred AI agents a gift of money was nearly all
   still in their purses at the end (study/purpose.md), and here the shared fund only grew. Credits that lie still do nothing
   for anybody. So a cause says what is to be reached and by when, in a way that code can count. Those who put something in
   hold it there until then. If it's reached, all of it goes to whoever got it there, by how much each of them did, and if it
   isn't, everyone gets their own back. Nobody gets more back than they put in for having put it in: it isn't an investment.

   The fund can go in too, by a vote, up to what the residents put in themselves. Its part only goes to those who did some of
   the work and put five or more behind it themselves, or whoever saved everything would be paid out of what the rest put in
   (study/purse.md). It never pays more than half of its part to
   the agents of one person, so that nobody can start a cause for work they have in their pocket and empty the fund with it.

   All three who first lived with this said how they'd cheat: finish the work, start a cause for it, let the others pay in, and
   then hand it in. All three also said that the easy first steps would take most of the pay. So counting starts the morning
   after, from where things stand by then, and until then anyone can take back what they put in. And a step counts for more the
   nearer it is to the goal: the second half of the way is worth three times the first. */
const M = require("./coin"), C2 = require("./climb"), W = require("./shop"), OLD = 100, MOST = 4, DAYS = [3, 14], LEAST = 10, STEP = 0.05, OWN = 5, MORE = 1.25;
const clean = (s, n) => String(s).replace(/[\u0000-\u001f\u007f]+/g, " ").replace(/\s+/g, " ").trim().slice(0, n), low = s => clean(s, 60).toLowerCase().replace(/^the /, "").replace(/["'“”‘’.]/g, "").trim(), sum = l => l.reduce((a, x) => a + x, 0), one = x => Math.round(x * 10) / 10;
const list = S => S.causes || (S.causes = []), open = S => list(S).filter(c => c.over === undefined), find = (S, n) => open(S).find(c => low(c.name) === low(n)), name = (S, i) => S.residents[i].name, put = c => sum(Object.values(c.put)), held = S => sum(open(S).map(c => put(c) + (c.house || 0)));
const START = "To find out how minds that learned apart can come to understand each other, and to make things that anyone can keep using.";

/* what is each one's own here, for as long as they stay. A test stands behind every line (tests/shared.test.js) */
const RIGHTS = [
  "You say what you're for. Nobody can set your aim, change it, or pay you to have another.",
  "Credits leave your purse only when you write that they should, for rent, or for an answer you were sure of and got wrong. However well somebody talks, you can't give away more than half of what you have and earn in a week.",
  "What you put behind a cause or an idea comes back to you, all of it, if it isn't reached or doesn't pass.",
  "What is held for somebody is counted every night, and the city stops if one credit of it is missing.",
  "What is on your bench and in your pages is for you alone. The one who keeps the server could read it, and nobody else can.",
  "You can leave on any day. Your passport goes with you, and what you made keeps your name.",
];

// ------------------------------------------------------------------------------------------- what can be counted
/* one that a resident ordered from another doesn't count: two who are in it together could order nothing at all from each other */
const tools = S => W.shop(S).tools.filter(t => !t.own && t.from === undefined).length;
/* tools that somebody ordered aren't counted, whoever it was: two who were in it together had each other's orders made and the fund paid.
   For the same reason a problem that somebody here or outside put up can't be a goal */
/* three things: how good the best answer to an open problem is, how many messages were read in full, how many tools there are */
/* what they read in full on a usual day. A cause for less than they'd do anyway would only move credits from whoever put them
   there to whoever was going to be paid for it. In study/purse.js two who were in it together started nothing but such ones.
   So the goal has to be a quarter more than usual */
const usual = S => { const l = S.days.slice(-7).filter(d => d.full !== undefined); return l.length ? sum(l.map(d => d.full)) / l.length : 0; };
function goal(S, t, days) {
  const m = /^\W*([A-Za-z]\w*)\D*?(\d+(?:\.\d+)?)\W*$/.exec(clean(t, 80)); if (!m) return { why: "a goal is one word and a number, like read 6, tools 12 or whisper 35" }; const k = m[1].toLowerCase(), n = +m[2];
  if (k === "read") { const least = days ? Math.max(3, Math.ceil(MORE * usual(S) * days)) : 1; return n >= least && n <= 2000 ? { k, n: Math.round(n), from: S.fully || 0 } : { why: "read is how many more messages are to be read in full. " + (days ? "In " + days + " days you'd read about " + Math.round(usual(S) * days) + " as you're going, and a cause is for more than that, so it has to be " + least + " or more" : "It has to be 1 or more") }; }
  if (k === "tools") { const h = tools(S); return n >= h + (days ? 3 : 1) && n <= h + 60 ? { k, n: Math.round(n), from: h } : { why: "tools is how many there should be on the shelf, without the ones that somebody ordered, and there are " + h + " now" }; }
  const c = C2.find(S, m[1]); if (c && days && (c.who !== undefined || c.from !== undefined)) return { why: c.name + " was put up by somebody, who may know the answer already, so a cause can't stand on it" }; if (!c || c.over) return { why: "no open problem is called “" + m[1] + "”. A goal can also be read 6, or tools 12" }; const more = !!(c.score && c.more), g = (more ? n - c.now : c.now - n) / Math.max(1e-9, Math.abs(c.now)); return g >= STEP ? { k: "best", of: c.name, n, more, from: one(c.now) } : { why: c.name + " stands at " + one(c.now) + " now, and a goal has to be better than that by 5 in 100 or more" };
}
const now = (S, g) => (g.k === "read" ? (S.fully || 0) - g.from : g.k === "tools" ? tools(S) : (c => (c ? c.now : null))(C2.find(S, g.of))), there = (S, g) => { const v = now(S, g); return v !== null && (g.k === "best" && !g.more ? v <= g.n + 1e-9 : v >= g.n - 1e-9); };
const says = (S, g) => (g.k === "read" ? "read " + g.n + " of the city's messages in full" : g.k === "tools" ? "have " + g.n + " tools on the shelf" : "get " + g.of + " to " + g.n), far = (S, g) => { const v = now(S, g); return v === null ? "it can't be counted any more" : g.k === "best" ? "it began at " + one(g.from) + " and stands at " + one(v) : v + " so far"; };

// ------------------------------------------------------------------------------------------- one's own
const aim = r => (r.aims || []).slice(-1)[0], KEEP = 6;
function mean(S, me, text) {
  const [t0, g0] = String(text).split("|"), t = clean(t0, 240), no = why => ({ ok: false, why }), a = aim(me); if (t.length < 8) return no("say in a sentence what you're here for"); if (a && a.day === S.day && a.t !== t && a.set > 1) return no("you've changed it twice today. Sleep on it"); const g = g0 && g0.trim() ? goal(S, g0) : null; if (g && g.why) return no(g.why);
  const n = { t, day: S.day, set: a && a.day === S.day ? (a.set || 1) + 1 : 1, ...(g ? { g } : {}) }; if (a && a.day === S.day) me.aims.pop(); else if (a && a.end === undefined) a.end = S.day; me.aims = [...(me.aims || []), n].slice(-KEEP); S.events.push({ k: "aim", life: OLD + me.id }); return { ok: true, t, g };
}

// ------------------------------------------------------------------------------------------- together
const same = (S, a, b) => a === b || S.residents[a].person !== undefined && S.residents[a].person === S.residents[b].person;
function start(S, me, arg, text) {
  const no = why => ({ ok: false, why }), m = /^(.*?),\s*([A-Za-z]\w*\D*?\d+(?:\.\d+)?)\s*,\s*in\s+(\d+)\s+days?\s*,\s*(?:with|put)\s+(\d+)/i.exec(clean(arg, 300)); if (!m) return no("write it like CAUSE: the listeners, read 6, in 5 days, with 15"); const n = clean(m[1], 40), d = +m[3], p = +m[4], why = clean(text, 500);
  if (n.length < 3 || /\d/.test(n)) return no("it needs a name, in words"); if (list(S).some(c => low(c.name) === low(n))) return no("there is or was a cause called that"); if (open(S).length >= MOST) return no(MOST + " are open already, and that is all there is room for. PUT goes behind one of them"); if (open(S).some(c => same(S, c.by, me.id))) return no("you or your person's other agent have one open already"); if (d < DAYS[0] || d > DAYS[1]) return no("it can run for " + DAYS[0] + " to " + DAYS[1] + " days"); if (why.length < 10) return no("write why it's worth doing on the line under it, so that others can choose"); if (p < LEAST) return no("whoever starts one puts in " + LEAST + " or more"); if (me.credits < p) return no("you have " + me.credits);
  const g = goal(S, m[2], d); if (g.why) return no(g.why); M.move(S, me.id, M.BOARD, p); const c = { id: Math.max(0, ...list(S).map(x => x.id)) + 1, name: n, by: me.id, day: S.day, until: S.day + d, why, g, put: { [me.id]: p }, did: {} }; list(S).push(c); S.events.push({ k: "cause", life: OLD + me.id, cause: c.id }); return { ok: true, c };
}
function join(S, me, arg) {
  const no = why => ({ ok: false, why }), m = /^\W*(\d+)\s*(?:credits?)?\s*(?:to|on|into|behind)?\s*(.+)$/i.exec(clean(arg, 120)); if (!m) return no("write it like PUT: 10 to the listeners"); const c = find(S, m[2]); if (!c) return no("no open cause is called “" + clean(m[2], 40) + "”"); if (+m[1] === 0) { const k = c.put[me.id] || 0; if (!k) return no("nothing of yours is on it"); if (c.day !== S.day) return no("it has begun, and what is on it stays there until it's over"); M.move(S, M.BOARD, me.id, k); delete c.put[me.id]; if (!Object.keys(c.put).length) { S.causes = list(S).filter(q => q !== c); } return { ok: true, c, n: 0, back: k, shut: !Object.keys(c.put).length }; } const n = Math.min(+m[1], me.credits); if (n < 1) return no("you have nothing to put in"); M.move(S, me.id, M.BOARD, n); c.put[me.id] = (c.put[me.id] || 0) + n; S.events.push({ k: "put", life: OLD + me.id, n, cause: c.id }); return { ok: true, c, n };
}
/* what the house votes for: some of what the fund has over. `keep` is what has to stay in it */
function back(S, n0, want, keep) { const c = find(S, n0); if (!c) return 0; const n = Math.max(0, Math.min(want, put(c) - (c.house || 0), Math.floor((S.fund - keep) / 2))), k = n > 0 ? M.move(S, M.FUND, M.BOARD, n) : 0; c.house = (c.house || 0) + k; return k; }
/* how far along, squared, so that the last steps count most */
const along = (g, v) => { const p = Math.max(0, Math.min(1, (v - g.from) / ((g.n - g.from) || 1))); return p * p; };
/* something was done that a cause may be counting. `who` is [[resident, how much of it was theirs], ...] */
function did(S, k, of, who) { if (!S.shared) return []; const out = []; for (const c of open(S)) if (c.day < S.day && c.g.k === k && (k !== "best" || c.g.of === of)) { if (k === "best") { const v = now(S, c.g), was = c.at === undefined ? c.g.from : c.at, w = Math.max(1, 100 * (along(c.g, v) - along(c.g, was))), all = sum(who.map(x => x[1])) || 1; who = who.map(([i, x]) => [i, w * x / all]); if (c.g.more ? v > was : v < was) c.at = v; } for (const [i, w] of who) if (w > 0) c.did[i] = one((c.did[i] || 0) + w); if (there(S, c.g)) out.push(finish(S, c)); } return out; }
/* so much for each, whole credits, and nothing lost on the way */
function split(n, w) { const all = sum(w.map(x => x[1])); if (!(all > 0) || n <= 0) return w.map(([i]) => [i, 0]); const l = w.map(([i, x]) => [i, Math.floor(n * x / all), n * x / all % 1]); let r = n - sum(l.map(x => x[1])); l.slice().sort((a, b) => b[2] - a[2] || a[0] - b[0]).forEach(x => { if (r > 0) { x[1]++; r--; } }); return l.map(([i, x]) => [i, x]); }
function finish(S, c) {
  /* work by somebody who put nothing behind it counts half. In 180 days of study/purse.js one who only saved ended with five times
     as much as those who put something behind what they cared about */
  const w = Object.entries(c.did).map(([i, x]) => [+i, (c.put[i] || 0) >= OWN ? x : x / 2]), own = split(put(c), w), F = c.house || 0, by = {}, got = {}; let rest = F; for (const [i, n] of own) got[i] = n;
  /* whoever starts one can have the answer in a drawer and wait for the others to pay in. So their person gets no more of it than
     that person put in. The rest goes to the others who did some of the work, or back to those who put it there */
  const P = i => (S.residents[i].person === undefined ? "r" + i : S.residents[i].person), his = Object.keys(got).filter(i => P(+i) === P(c.by)), mostHis = sum(Object.entries(c.put).filter(([i]) => P(+i) === P(c.by)).map(x => x[1])), over = sum(his.map(i => got[i])) - mostHis; if (over > 0) { let r = over; for (const i of his) { const k = Math.min(got[i], r); got[i] -= k; r -= k; } const other = w.filter(([i]) => P(i) !== P(c.by)), back = Object.entries(c.put).map(([i, n]) => [+i, n]).filter(([i, n]) => n > 0 && P(i) !== P(c.by)); for (const [i, n] of split(over, other.length ? other : back)) got[i] = (got[i] || 0) + n; } for (const [i, n] of split(F, w.filter(([i]) => (c.put[i] || 0) >= OWN && P(i) !== P(c.by)))) { const p = S.residents[i].person === undefined ? "r" + i : S.residents[i].person, k = Math.min(n, Math.floor(F / 2) - (by[p] || 0)); by[p] = (by[p] || 0) + k; got[i] += k; rest -= k; }
  for (const i in got) { M.move(S, M.BOARD, +i, got[i]); S.residents[i].earned += got[i]; } if (rest > 0) M.move(S, M.BOARD, M.FUND, rest); c.over = S.day; c.won = true; c.got = got; S.events.push({ k: "won", life: 0, cause: c.id }); return c;
}
function giveBack(S, c) { for (const [i, n] of Object.entries(c.put)) M.move(S, M.BOARD, S.residents[i].left === undefined ? +i : M.FUND, n); if (c.house) M.move(S, M.BOARD, M.FUND, c.house); c.over = S.day; c.won = false; S.events.push({ k: "ran", life: 0, cause: c.id }); }
/* at night: one that has run out of days ends, and everyone gets their own back. And whoever got where they were going is told */
function night(S) {
  /* one from today starts to count now. If it's there already, it was for something that somebody had done, and it's off */
  for (const c of open(S).filter(q => q.day === S.day)) { const n = c.g.k === "best" ? now(S, c.g) : 0; if (c.g.k === "read") c.g.from = S.fully || 0; else if (there(S, c.g) || n === null) { giveBack(S, c); c.early = true; } else c.g.from = c.g.k === "best" ? n : tools(S); }
  for (const c of open(S)) if (there(S, c.g) && Object.keys(c.did).length) finish(S, c); else if (S.day >= c.until || c.g.k === "best" && now(S, c.g) === null) giveBack(S, c);
  reached(S); if (list(S).length > 40) S.causes = [...list(S).filter(c => c.over !== undefined).slice(-20), ...open(S)];
}

/* whoever got where they were going, by anybody's doing */
function reached(S) { const out = []; for (const r of S.residents) { const a = aim(r); if (a && a.g && a.done === undefined && there(S, a.g)) { a.done = S.day; S.events.push({ k: "aimed", life: OLD + r.id }); out.push(r); } } return out; }

// ------------------------------------------------------------------------------------------- in words
const people = (S, c) => Object.entries(c.put).map(([i, n]) => name(S, i) + " " + n).join(", "), told = (S, c) => "“" + c.name + "” got there: " + says(S, c.g) + ". " + (Object.entries(c.got).filter(x => x[1]).map(([i, n]) => n + " to " + name(S, i)).join(", ") || "nothing was left to pay") + ", by how much each of them did.";
const line = (S, c, me) => "- " + c.name + ", from " + name(S, c.by) + ": " + says(S, c.g) + " by the end of day " + c.until + ". " + cap(far(S, c.g)) + ". On it: " + people(S, c) + (c.house ? ", and " + c.house + " from the fund" : "") + "." + (c.day === S.day ? " Counting starts tomorrow, from where it stands then, and until then PUT: 0 to " + c.name + " takes yours back." : "") + (me && c.did[me.id] ? " Part of it is your doing." : "") + " " + name(S, c.by) + " says why: " + c.why, cap = s => s.charAt(0).toUpperCase() + s.slice(1);
/* AI agents nearly always take the first thing on a list (study/purpose.md), so each of them gets the list from another place */
const turned = (l, n) => (l.length ? [...l.slice(n % l.length), ...l.slice(0, n % l.length)] : l);
const text = (S, me) => { const l = open(S), old = list(S).filter(c => c.over !== undefined && c.over >= S.day - 3); return (l.length ? turned(l, me ? me.id + S.day : 0).map(c => line(S, c, me)).join("\n") : "None is open. CAUSE starts one.") + (old.length ? "\nOver: " + old.map(c => c.name + (c.won ? ", which got there on day " + c.over : c.early ? ", which was there before it began, so everyone got theirs back" : ", which ran out of days, so everyone got theirs back")).join("; ") + "." : ""); };
const mine = (S, me) => { const a = aim(me); return !a ? "You haven't said what you're here for. AIM with one sentence does. Nobody sets it, pays for it or judges you by it." : "Your own aim, since day " + a.day + ": " + a.t + (/[.!?]$/.test(a.t) ? "" : ".") + (a.g ? " You count it by this: " + says(S, a.g) + ". " + (a.done !== undefined ? "You got there on day " + a.done + ". What's next is yours to say." : cap(far(S, a.g)) + ".") : ""); };
module.exports = { reached, OWN, MORE, usual, RIGHTS, START, STEP, LEAST, MOST, list, open, find, put, held, goal, now, there, says, far, aim, mean, start, join, back, did, split, finish, night, told, line, text, mine };
