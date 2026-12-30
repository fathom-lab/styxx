"use strict";
/* trial.js: before they vote, the city tries a change on a copy of itself.

   An idea used to be put up and voted on by how it sounded. Now two copies of the city are made that night. In one the
   idea goes through at once, in the other it never does, and both live the same twenty days with stand-ins, who do the jobs
   right three times in four and think about nothing. What came of each is put beside the idea for whoever votes. It shows
   what the rules do to the money, and nothing about what a resident would make of it, and it says so.

   Nothing here calls anybody. The copies are thrown away. */
const { rng } = require("../lib/chance"), born = require("../life/deep/born"), M = require("./coin"), DAYS = 20, RUNS = 2;
function roads(P) { const inn = [0], o = []; while (inn.length < P.length) { let b; for (const i of inn) for (let k = 0; k < P.length; k++) if (!inn.includes(k)) { const d = Math.hypot(P[i][0] - P[k][0], P[i][1] - P[k][1]); if (!b || d < b[0]) b = [d, i, k]; } inn.push(b[2]); o.push("ABCDEF"[b[1]] + "-" + "ABCDEF"[b[2]]); } return o.join(", "); }
function hand(j, g) { const ok = g.next() < 0.75; return j.kind === "signal" ? born.NAMES.map(k => k + ": " + (g.next() < 0.8 ? j.truth[k] : "the comet")).join(" | ") : j.kind === "audit" ? "false: " + (ok ? j.truth.join(", ") : "1, 2, 3, 4") : j.kind === "flaw" ? "given: " + JSON.stringify(ok ? j.truth : j.shown[0][0]).slice(1, -1) : j.kind === "speak" ? "message: " + (ok ? j.forms[0] : "x y") : ok ? roads(j.spots) : "A-B"; }
/* what a stand-in does with a turn: the jobs, with a tool where there is one, and then it has nothing more to say */
function turn(S, g, i, tool) { if (i > 2) return "Good night.\nWORDS: ok"; const o = ["Working."]; for (const j of S.board.filter(j => j.from === undefined)) o.push("ANSWER: " + j.id + ", sure | " + (tool && tool(S, j) ? "WITH " + tool(S, j) : hand(j, g))); return o.join("\n"); }
/* one copy, so many days on. home is passed in, because home is what calls this */
async function days(home, S0, n, seed, rest) { const S = home.unpack(home.pack(S0)), g = rng(seed), was = S.days.length; S.trying = true; S.ideas.forEach(x => { if (x.state === "open") x.state = "dropped"; }); for (let d = 0; d < n; d++) { let i = 0, by = null; await home.live(S, async (t, _, life) => { if (life.by !== by) { by = life.by; i = 0; } return turn(S, g, ++i, home.shop.does); }, () => {}); if (rest) await rest(); } const l = S.days.slice(was); return { pay: l.reduce((a, x) => a + x.pay, 0) / n, fund: S.fund, short: l.filter(x => x.low).length, carried: l.reduce((a, x) => a + x.carried, 0), ok: M.check(S).ok }; }
const mean = (l, k) => Math.round(l.reduce((a, x) => a + x[k], 0) / l.length * 10) / 10;
/* the same days, with it and without it */
async function trial(home, S, x, rest) {
  const I = home.IDEAS[x.what], a = [], b = []; for (let s = 1; s <= RUNS; s++) { a.push(await days(home, S, DAYS, s * 911 + x.id, rest)); const T = home.unpack(home.pack(S)), y = T.ideas.find(q => q.id === x.id); T.trying = true; if (I.cost) { if (T.fund < I.cost) return { short: true, need: I.cost, has: T.fund }; M.spend(T, M.FUND, I.cost); } I.go(T, y.n, y); if (I.cost) T.grown = (T.grown || 0) + 1; b.push(await days(home, T, DAYS, s * 911 + x.id, rest)); }
  return { days: DAYS, runs: RUNS, off: { pay: mean(a, "pay"), fund: mean(a, "fund"), low: mean(a, "short") }, on: { pay: mean(b, "pay"), fund: mean(b, "fund"), low: mean(b, "short") } };
}
const say = t => (!t ? "" : t.short ? "It couldn't be tried on a copy, because the fund holds " + t.has + " and it costs " + t.need : "Tried on a copy for " + t.days + " days with stand-ins: work pays " + t.on.pay + " a day with it and " + t.off.pay + " without, and the fund ends at " + t.on.fund + " with it and " + t.off.fund + " without" + (t.on.low || t.off.low ? ", with " + t.on.low + " nights it couldn't pay, against " + t.off.low : ""));
module.exports = { trial, days, turn, hand, roads, say, DAYS, RUNS };
