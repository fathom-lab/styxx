"use strict";
/* THE RESULTS IN runs/futures/RESULTS.json WERE MADE ON THE RULES OF THE PART BEFORE (rules.js with sha256 cdced1a6d97e2fe2...).
   Running this file now gives other numbers: it goes on the rules beside it, in which every payment names its limit and the rate
   moves once in a round of the residents' wakes at the most. How much differs depends on the future: in some only the
   lines of the book and the counts of the limits do.

   futures.js: the real rules (rules.js on a fixed supply, with supply.js outside it) taken through made-up futures by
   stand-in agents and stand-in people. A study with test units. The stand-ins are short scripts with a skill number, no
   language model is called, the outside price is a path written down here, and nothing in it answers to what the house
   does. So it says what the RULES do in a given future. It predicts nothing about any real market.

     node futures.js --full FILE        every future, 5 seeds, 120 days: every day of every run, with all columns, into FILE (some 5 MB),
                                        and prints a table. Leaves runs/futures/RESULTS.json alone
     node futures.js --over-results     the same runs, and WRITES OVER runs/futures/RESULTS.json (the summaries, and every fifth day and
                                        the days on which something turns). Only for all futures, seeds and days. Can go with --full
     node futures.js                    with neither of the two it says so, runs nothing and ends with 1
     node futures.js --check            every future, one seed, 30 days (each future's own days shortened with it);
                                        writes nothing, and ends with 1 if audit, reserves or another check failed
     node futures.js --table            prints the table of the results file again
     node futures.js --check --spoil   the same with a fault put in on day 3 of each run, to show that the check finds it
     more: --seeds N   --days N   --jobs N (processes side by side, 4 if left out)   --only key,key (with --check or --full)

   Every number in the results is read from the book or the state (class Reader). What a stand-in keeps for itself is
   used for its own choices only. */
const fs = require("fs"), path = require("path"), { fork } = require("child_process");
const q = require("./rules"), S = require("./supply"), { rng } = require("../../lib/rng");
const { remeasure } = q;                  // bring, fund, refund, send, draw, stay and unstay are used through supply.js, which moves both sides

// ------------------------------------------------------------------------------------------------ the numbers of the model
const M = {
  days: 120, seeds: [1, 2, 3, 4, 5],
  supply: 1e10,        // units in all
  rate: 1000,          // units for one of the house's steady measure, at opening
  price: 1e-5,         // outside money for one unit on day 1. So one of the steady measure is worth 0.01, and the best paid order (90) 0.90
  runCost: 0.20,       // outside money a sponsor pays for each life of its agent (the model run)
  daysOfDues: 3,       // how many days of dues a sponsor puts in with the stake, and leaves in a resident's purse
  look: 14,            // the days a sponsor looks back over (N)
  short: 3,            // and the last few of them, which have to be no better for it to leave
  again: 14,           // days a sponsor that left waits before it looks at the house again; after that it looks every 7th day
  orders: 4,           // orders a day that each customer wants, paid for at the best pay. As the mean pay is lower (65 to 90), this covers about 5 or 6
  customers: { mira: 1.2, tomas: 1.5, nils: 2.0, petra: 3.0 },   // v: what one right order is worth to each, in outside money
  ahead: 10,           // wakes of dues a patron pays ahead at a time
  most: 21,            // a sponsor never puts in more than this at once, in outside money: ten times what bringing an agent in costs at the opening. Only a rate driven up reaches it
  drift: 0.25,         // the keeper who remeasures does so when an order's outside price is more than this share off the target
  spread: 0.05         // the daily spread of the noisy walk (standard deviation of the change of the logarithm)
};
const AGENTS = ["ada", "bix", "cal", "dov", "eli", "fay", "gus", "hal", "ivy", "jun", "kit", "lou"], HOLDER = "hild", KEEPER = "kees", MARKET = "bazaar", GUEST = "zed", patronOf = n => "pat-" + n;     // GUEST: the keeper's own, in the futures numbered 11
const markFor = n => "mark-" + n, BEST = Math.max(...Object.values(q.JOBS).map(j => j.job.pay)), MEAN = Object.values(q.JOBS).reduce((a, j) => a + j.job.pay, 0) / Object.keys(q.JOBS).length;

// ------------------------------------------------------------------------------------------------ the outside price
/* Each path gives the price on a day (1 is the first) as a multiple of M.price. `t` turns a day of the 120-day plan
   into a day of this run, so that a short check run still goes through the whole of a future */
const PRICES = {
  flat: () => () => 1,
  /* up tenfold over 30 days from day 20, then down 95 percent over 10, so it ends at half of where it began */
  peak: t => d => (d <= t(20) ? 1 : d <= t(50) ? 10 ** ((d - t(20)) / (t(50) - t(20))) : 10 * 0.05 ** (Math.min(1, (d - t(50)) / (t(60) - t(50))))),
  slow: t => d => 0.1 ** Math.min(1, Math.max(0, (d - t(20)) / (t(80) - t(20)))),
  half: t => d => (d < t(40) ? 1 : 0.5),
  walk: (t, seed) => { const R = rng(seed * 7919 + 17), at = [1]; const step = () => Math.sqrt(-2 * Math.log(1 - R.next())) * Math.cos(2 * Math.PI * R.next()) * M.spread; return d => { while (at.length < d) at.push(at[at.length - 1] * Math.exp(step())); return at[d - 1]; }; }
};

// ------------------------------------------------------------------------------------------------ the futures
const mixed = R => AGENTS.map(() => 0.6 + 0.35 * R.next());
const F = (name, o) => ({ name, price: "flat", moves: false, skill: mixed, ...o });
/* `buying(day, t)`: do the customers want orders that day. `also(W, day, t)`: anything more that people do in this
   future, each morning before the first life. */
const FUTURES = {
  "1a steady": F("flat price, enough customers"),
  /* the only future on a short board (`work` at open): orders come in two deliveries a day, the board holds 12, and each resident has its part of a delivery */
  "1b steady, short board": F("the same customers, but their orders come over the house's board of 12 and are shared out by its rule", { board: true }),
  "2a no customers ever": F("no customer ever comes", { buying: () => false }),
  "2b customers stop": F("customers until day 40, then none for good", { buying: (d, t) => d < t(40) }),
  "3 peak, rate kept": F("price up tenfold (days 20 to 50), then down 95 percent (to day 60)", { price: "peak" }),
  "3 peak, rate moved": F("the same, and the keeper remeasures", { price: "peak", moves: true }),
  "4 slow fall, rate kept": F("price down 90 percent, days 20 to 80", { price: "slow" }),
  "4 slow fall, rate moved": F("the same, and the keeper remeasures", { price: "slow", moves: true }),
  "5 half, rate kept": F("price down by half on day 40", { price: "half" }),
  "5 half, rate moved": F("the same, and the keeper remeasures", { price: "half", moves: true }),
  "6 customers away": F("customers leave on day 40 and come back on day 80", { buying: (d, t) => d < t(40) || d >= t(80) }),
  "7 all leave at once": F("on day 40 every sponsor takes its agent and every unit out, every customer takes back what is left, and nobody comes back", {
    buying: (d, t) => d < t(40), also: (W, d, t) => { if (d === t(40)) { W.closing = true; for (const s of W.sponsors) if (s.here) s.leaving = true; } } }),
  "8a holder, highest dues": F("one person has 9 of 12 agents and from day 30 votes dues and levy to the most the charter allows, and keeps them there", { held: 9, also: (W, d, t) => { if (d >= t(30)) W.plan = "highest"; } }),
  "8b holder, squeeze": F("the same, but it pays its own agents' dues from outside until the other three have no room, then votes dues and levy to nothing", {
    held: 9, also: (W, d, t) => { if (d < t(30)) return; if (!W.plan) W.plan = "squeeze"; if (W.plan === "squeeze" && !W.sponsors.some(s => s.person !== HOLDER && W.who(s) && W.who(s).as === "resident")) { W.plan = "lower"; W.squeezedBy = d; } } }),
  "9a able only": F("every agent right 97 times in 100", { skill: () => AGENTS.map(() => 0.97) }),
  "9b mixed house": F("six agents right 97 times in 100, six 40 times", { skill: () => AGENTS.map((_, i) => (i % 2 ? 0.4 : 0.97)) }),
  "x walk, rate kept": F("the price walks at random, 5 percent a day", { price: "walk" }),
  "x walk, rate moved": F("the same, and the keeper remeasures", { price: "walk", moves: true }),
  /* the second round */
  "10a half on a stay, patrons stop": F("six of the twelve have a patron, who is not their sponsor and pays 10 wakes of dues ahead at a time; on day 40 the patrons stop and take back what is left", { patrons: (d, t) => d < t(40) }),
  "10b half on a stay": F("the same, and the patrons never stop", { patrons: () => true }),
  "11a keeper against till": F("from day 30 the keeper moves the rate up as far as it may every day, after the customers have paid (each names the rate of the day as its limit) and before anyone lives, and its own guest works first", { greedy: 30 }),
  "11b the same, limits lifted": F("the same, and every customer has lifted its limit", { greedy: 30, lifted: true }),
  "11c and nobody looks": F("the same with limits lifted, and the customers pay in the units of the steady house every morning, whatever an order costs", { greedy: 30, lifted: true, blind: true }),
  "12 residents for themselves": F("as the steady house, and residents vote dues and levy down once the pool holds more than every work still to build costs", { selfish: true }),
  "13 two named limits": F("as the slow fall with the rate moved, and two of the four customers name the rate of the day they first paid as their limit", { price: "slow", moves: true, named: ["mira", "nils"] })
};

// ------------------------------------------------------------------------------------------------ reading the book and the state
class Finding extends Error {}
const must = (ok, what) => { if (!ok) throw new Finding(what); };
const sum = l => l.reduce((a, n) => a + n, 0), total = o => sum(Object.values(o));
/* Units have no marks on them, so "where did the units sponsors brought in go" needs a convention: in every purse,
   stake, the pool and the keep, what came first goes first. `s` are units a sponsor brought, `c` are customers' units
   that the gate paid out, `p` are units a patron paid ahead. The queues are filled from `move` lines alone and held against the state every day */
class Reader {
  constructor(H) { this.H = H; this.at = 0; this.lots = {}; this.money = {}; this.cust = {}; this.t = { lives: 0, funded: 0, taken: 0, paid: 0, paidUnits: 0, customersUnits: 0, putOut: 0, left: 0, away: 0, rateMoves: 0, brought: 0, back: 0, drawnS: 0, drawn: 0, drawnMoney: 0, shutByLimit: 0 }; this.limits = {}; this.patron = {}; this.toPool = {}; this.toPoolS = {}; this.toOthersS = {}; this.agent = {}; }
  who(n) { return this.agent[n] || (this.agent[n] = { brought: 0, earned: 0, sent: 0, dues: 0, levy: 0, debt: 0, other: 0, ahead: 0, lives: 0, paid: 0, money: 0 }); }
  customer(n) { return this.cust[n] || (this.cust[n] = { in: 0, back: 0, moneyIn: 0, moneyBack: 0, orders: 0, spent: 0, spentMoney: 0 }); }
  place(a) { return a === "outside" ? ["keeper"] : a.startsWith("outside/") ? ["out", a.slice(8)] : a.startsWith("the till/") ? ["till", a.slice(9)] : /^[a-z0-9-]+\/stay$/.test(a) ? ["stay", a.split("/")[0]] : a === q.GATE ? ["gate"] : a === q.POOL ? ["pool"] : a === q.BUILT ? ["keep"] : /^[a-z0-9-]+(\/stake|\/bond)?$/.test(a) ? ["agent", a.split("/")[0]] : must(false, "a move to or from a place this reader does not know: " + a); }
  pull(a, n) { const l = this.lots[a] || [], out = []; while (n > 0) { must(l.length, "the book moves more out of " + a + " than it put in"); const x = l[0], k = Math.min(n, x[1]); out.push([x[0], k]); x[1] -= k; n -= k; if (!x[1]) l.shift(); } return out; }
  push(a, lots) { const l = this.lots[a] || (this.lots[a] = []); for (const [o, n] of lots) { const e = l[l.length - 1]; if (e && e[0] === o) e[1] += n; else l.push([o, n]); } }
  /* every line written since the last look, at this day's price */
  read(P) {
    const es = this.H.book.entries, t = this.t, day = { lives: 0, funded: 0, taken: 0, paid: 0 };
    for (; this.at < es.length; this.at++) { const e = es[this.at];
      if (e.kind === "wake") { day.lives++; this.who(e.who).lives++; this.who(e.who).money -= M.runCost; }
      if (e.kind === "take") day.taken++; if (e.kind === "rate") t.rateMoves++;
      if (e.kind === "out") t[e.how === "left" ? "left" : e.how === "away" ? "away" : "putOut"]++;
      if (e.kind === "refused" && /limit/.test(e.why)) t.shutByLimit++;                      // a job a limit kept shut
      if (e.kind === "broke") must(false, "an act of the house broke off (line " + e.seq + "): " + e.why);
      if (e.kind === "move") this.move(e, P, day);
    }
    for (const k of Object.keys(day)) t[k] += day[k]; return day;
  }
  move(e, P, day) {
    const n = e.credit, t = this.t, [a, an] = this.place(e.from), [b, bn] = this.place(e.to);
    if (a === "out" && b === "till") { this.limits[e.limit] = (this.limits[e.limit] || 0) + 1; const c = this.customer(bn); c.in += n; c.moneyIn += n * P; day.funded += n / (BEST * this.H.q.cap.rate); return; }
    if (a === "till" && b === "out") { const c = this.customer(an); c.back += n; c.moneyBack += n * P; return; }
    if (a === "stay" || b === "stay") {
      const who = a === "stay" ? an : bn, x = this.patron[who] || (this.patron[who] = { paid: 0, back: 0, used: 0, moneyIn: 0, moneyBack: 0 });
      if (a === "out" && an === e.person) { x.paid += n; x.moneyIn += n * P; this.push(e.to, [["p", n]]); return; } must(a === "stay", "units came into a stay and not from a person"); const l = this.pull(e.from, n);
      if (b === "out" && bn === e.person) { x.back += n; x.moneyBack += n * P; return; } must(b === "pool", "a stay went to a place it cannot"); x.used += n; this.who(an).ahead += n; this.toPool.ahead = (this.toPool.ahead || 0) + n; this.push(e.to, l); return;
    }
    if (a === "gate") {
      const set = e.customers || [], from = sum(set.map(x => x.units)); must(b === "agent" && from === n, "line " + e.seq + ": the gate paid " + n + " and names customers' units for " + from + " of it");
      day.paid++; t.paidUnits += n; t.customersUnits += from; for (const x of set) { const c = this.customer(x.by); c.orders += x.units / n; c.spent += x.units; c.spentMoney += x.units * P; } const w = this.who(bn); w.earned += n; w.paid++; this.push(e.to, [["c", n]]); return;
    }
    if (a === "out") { must(b === "agent", "units came from outside to a place they cannot"); const w = this.who(bn); w.brought += n; w.money -= n * P; t.brought += n; this.push(e.to, [["s", n]]); return; }
    const lots = this.pull(e.from, n), ours = sum(lots.filter(x => x[0] === "s").map(x => x[1]));
    if (b === "out") { must(a === "agent", "units went out to a person from a place they cannot"); const w = this.who(an); w.sent += n; w.money += n * P; t.back += ours; return; }
    if (b === "keeper") { must(a === "keep", "units went out to nobody named, and not from the keep"); t.drawn += n; t.drawnS += ours; t.drawnMoney += n * P; return; }
    this.push(e.to, lots);
    const why = /^dues/.test(e.why) ? "dues" : /levy/.test(e.why) ? "levy" : /^debt/.test(e.why) ? "debt" : "other";
    if (a === "agent" && b === "pool") { this.who(an)[why] += n; this.toPool[why] = (this.toPool[why] || 0) + n; this.toPoolS[why] = (this.toPoolS[why] || 0) + ours; }
    if (a === "agent" && b === "agent" && an !== bn) this.toOthersS[e.why] = (this.toOthersS[e.why] || 0) + ours;
  }
  /* what the house holds, from the state, and the same from the queues above: they have to agree */
  held() {
    const h = this.H.q, W = Object.values(h.who), p = { purses: sum(W.map(w => w.purse)), stakes: sum(W.map(w => w.stake)), bonds: sum(W.map(w => w.bonds)), pool: h.pool, keep: h.works, till: q.sums(this.H).till, stays: sum(Object.values(h.cap.stays || {}).flat().map(x => x.n)) };
    must(total(p) === q.sums(this.H).inside, "the places this reader knows hold " + total(p) + " units, and the house says " + q.sums(this.H).inside + " are inside");
    const of = {}; for (const [a, l] of Object.entries(this.lots)) { const [k] = this.place(a), key = k === "stay" ? "stays" : k === "agent" ? (a.endsWith("/stake") ? "stakes" : a.endsWith("/bond") ? "bonds" : "purses") : k; for (const [o, n] of l) { const x = of[key] || (of[key] = { s: 0, c: 0, p: 0 }); x[o] += n; } }
    for (const k of ["purses", "stakes", "bonds", "pool", "keep", "stays"]) { const x = of[k] || { s: 0, c: 0, p: 0 }; must(x.s + x.c + x.p === p[k], "the book gives " + (x.s + x.c + x.p) + " in " + k + ", and the state " + p[k]); }
    const sponsors = Object.fromEntries(["purses", "stakes", "bonds", "pool", "keep"].map(k => [k, (of[k] || { s: 0 }).s])); must(total(sponsors) + this.t.back + this.t.drawnS === this.t.brought, "the units sponsors brought in are not all accounted for");
    must(sum(Object.values(this.patron).map(x => x.paid - x.back - x.used)) === p.stays, "the units patrons paid ahead are not all accounted for");
    return { p, sponsors };
  }
}

// ------------------------------------------------------------------------------------------------ the stand-in agents
/* The right file, from the job's own solver, and a wrong one. As in supply.test.js */
const right = w => { const c = w.contract, d = c.desk, s = d.T.jobs[c.job].solve(d.files); return s.text || s.rows.map(r => r.join(",")).join("\n") + "\n"; };
const wrong = w => { const r = right(w), x = /\.csv$/.test(q.JOBS[w.contract.job].job.out) ? r.replace(/(\d+)\n$/, (m, n) => Number(n) + 1 + "\n") : r; return x === r ? "nothing\n" : x; };
const JOBS = Object.keys(q.JOBS), GROW = ["calls", "frame", "room", "shelf", "line"];   // the works the residents vote for, in this order. Not `rooms`: the study keeps 12
const stepsLeft = (h, k) => Math.max(0, Math.floor((q.CHARTER[k][2] - h.charter[k]) / q.WORKS[k].by)), costNow = (h, k) => q.WORKS[k].cost * h.cap.rate;

/* What an agent writes about the house before it works. It says yes to a work, and to nothing else unless its sponsor
   plans it (the holder's agents say yes to each other's); everything else gets a no. It never speaks of the rate */
const toBuild = h => sum(GROW.map(k => stepsLeft(h, k) * costNow(h, k)));      // what every work still to be built costs, more rooms left out
/* future 12: what a resident that votes for itself asks for, a third of the opening number at a time: dues first, then the levy */
const lower = h => { const u = h.cap.rate, d = h.charter.dues, l = h.charter.levy; return h.pool <= toBuild(h) ? [] : d > 0 ? [["dues", Math.max(0, d - q.CHARTER.dues[0] / 3 * u)]] : l > 0 ? [["levy", Math.max(0, l - 5)]] : []; };
function houseSteps(W, s, w) {
  if (s.guest) return [];
  const h = W.H.q, out = [], R = q.residents(h); if (s.leaving) return w.as === "resident" ? ["LEAVE: the house"] : [];
  if (w.as !== "resident") {
    const founder = R.length < q.FOUNDERS, need = h.charter.bond - w.stake + (w.lived ? h.charter.dues : 0);
    if ((w.back || w.trial >= h.charter.trial) && w.purse >= need && R.length < h.charter.rooms && (founder || w.back || w.words.some(n => h.who[n].as === "resident" && !h.who[n].backs))) out.push("JOIN: the house"); return out;
  }
  const planner = s.person === HOLDER && W.plan;
  for (const p of h.props) if (p.state === "open" && p.voters.includes(w.name) && !p.yes.includes(w.name) && !p.no.includes(w.name)) out.push("VOTE: " + p.id + (p.grow || (planner && (W.byName[p.by] || {}).person === HOLDER) || (W.f.selfish && (p.key === "dues" || p.key === "levy") && p.to < h.charter[p.key]) ? " yes" : " no"));
  const mine = h.props.some(p => p.by === w.name && p.state === "open"), busy = k => h.props.some(p => p.key === k && (p.state === "open" || p.state === "passed"));
  if (!mine && R.length >= q.FOUNDERS) {
    const next = planner || W.f.selfish ? (planner ? holderWants(h, W.plan) : lower(h)).find(([k, to]) => h.charter[k] !== to && !busy(k)) : null;
    if (next) out.push("PROPOSE: " + next[0] + " " + next[1]);
    else if (!h.props.some(p => p.grow && (p.state === "open" || p.state === "passed"))) { const k = GROW.find(k => stepsLeft(h, k) > 0); if (k && h.pool >= costNow(h, k)) out.push("PROPOSE: grow " + k); }
  }
  if (!w.backs && (w.founder || w.watch >= q.WATCH) && R.length < h.charter.rooms) { const g = W.sponsors.map(x => h.who[x.agent]).find((g, i) => g && g.as !== "resident" && W.sponsors[i].here && !W.sponsors[i].leaving && g.trial >= h.charter.trial && !g.words.length && !(planner && W.sponsors[i].person !== HOLDER)); if (g) out.push("VOUCH: " + g.name); }
  return out;
}
/* The holder's votes. The stake has to cover grace times dues, so dues can only go to the top (200) once the cover (grace) is gone */
function holderWants(h, plan) {
  if (plan === "lower") return [["levy", 0], ["dues", 0]];
  const top = q.CHARTER.dues[2] * h.cap.rate; return [["levy", q.CHARTER.levy[2]], ["grace", 0], ...(h.charter.grace * top <= h.charter.bond ? [["dues", top]] : [])];
}
/* One life through the rules' own `life`. One draw against the skill for each order: a wrong file is handed in a second time as it was, which costs a turn, and is not paid */
async function live(W, s) {
  let i = 0, good = false; const H = W.H, w = () => H.q.who[s.agent], take = () => "TAKE: " + (s.guest ? JOBS.find(j => q.JOBS[j].job.pay === BEST) : s.R.pick(JOBS));
  const l = await q.life(H, s.agent, async () => {
    const a = w(); i++; if (i === 1) { const first = houseSteps(W, s, a); return [...first, s.leaving ? "WORDS: goodbye" : take()].join("\n"); }
    const c = a.contract; if (!c) return "WORDS: done"; if (!c.tries) good = s.R.next() < s.p; const closes = good || c.tries + 1 >= q.TRIES;
    return "HAND IN: " + q.JOBS[c.job].job.out + "\n" + (good ? right(a) : wrong(a)) + "END\n" + (i >= a.calls ? "WORDS: done" : closes ? take() : "");
  }, null, { mark: markFor(s.agent) });
  must(l.state === "ended", "a life of " + s.agent + " ended as " + l.state); return l;
}

// ------------------------------------------------------------------------------------------------ the stand-in people
/* what one unit's owner could say its place is worth now: money taken out less money put in, and what its agent holds at today's price, less what it owes */
const worth = (W, s, P) => { const w = W.who(s), a = W.book.who(s.agent); return a.money + (w ? w.purse + w.stake + w.bonds - w.owes : 0) * P; };
const topPrice = (W, P) => BEST * W.H.q.cap.rate * P;
const wanted = (W, P) => sum(W.customers.filter(c => W.buying && topPrice(W, P) <= c.v).map(() => M.orders));
/* what a day would bring with today's orders shared evenly, in outside money. Used by a sponsor that thinks of coming back */
const expects = (W, s, P) => { const h = W.H.q, mates = q.residents(h).length + 1, own = Math.min(h.charter.calls - 1, wanted(W, P) * BEST / MEAN / mates); return P * (own * s.p * MEAN * h.cap.rate * (1 - h.charter.levy / 100) - h.charter.dues) - M.runCost; };
const buy = (W, p, n) => S.give(W.L, MARKET, p, n), sell = (W, p) => { const n = W.L.out[p] || 0; if (n) S.give(W.L, p, MARKET, n); };
const pay = (W, s, n, P) => { if (n > 0 && n * P <= M.most) { buy(W, s.person, n); S.bring(W.L, W.H, s.person, s.agent, n); } };
const takeOut = (W, s, n) => { const w = W.who(s); if (w && !w.owes && n > 0) S.send(W.L, W.H, s.agent, markFor(s.agent), n, s.person); };

/* the keeper asks once. A move the rules refuse (the rate moved already in this round, a resident is awake, or it is too far for one step) is counted and left: it waits, and looks and asks again the next morning. (The book has no line of such a refusal, so this count is the keeper's own) */
function move(W, d, to, why) { try { remeasure(W.H, to, why); return ""; } catch (e) { if (!/^(rate is|the rate|a life is going on)/.test(e.message)) throw e; W.refused.push([d, W.H.q.cap.rate, to]); return e.message; } }
/* the keeper of the futures numbered 11 asks for four times the rate every morning. If the round is not over it waits. If four times is more than the rate can ever be, it asks for the most the refusal itself names */
function greedy(W, d) { const r = W.H.q.cap.rate, no = move(W, d, r * 4, "the keeper wants more"); if (!no) return; const m = / and (\d+) at the most/.exec(no); if (m && Number(m[1]) > r) move(W, d, Number(m[1]), "the keeper wants more"); }
function morning(W, d, P) {
  const h = W.H.q;
  /* the keeper: back to the opening price of an order in outside money, or as near as one step goes (a quarter to four times) */
  if (W.f.moves) { const off = topPrice(W, P) / W.target; if (off > 1 + M.drift || off < 1 - M.drift) { const r = h.cap.rate, to = Math.max(Math.ceil(r / 4), Math.min(r * 4, Math.round(r / off))); if (to !== r) move(W, d, to, "an order costs " + off.toFixed(2) + " times the target outside"); } }
  for (const c of W.customers) {
    const has = (h.cap.till.find(x => x.by === c.name) || { n: 0 }).n;
    /* every payment has to name its limit. THE CARELESS PAYER: a customer names the rate of the day it pays at, whatever that is, and asks nothing about it. So its limit follows the rate each time it pays, and a rate held up at
       that moment is named too. With `lifted` it says at every payment that it wants none (most: null). One with a limit of its own names the rate of the day it first paid, at every payment, pays nothing while the rate is above it, and
       leaves what it paid where it is */
    const own = (W.f.named || []).includes(c.name), first = c.limit === undefined; if (own && !first && h.cap.rate > c.limit) continue;
    if (W.buying && (W.f.blind || topPrice(W, P) <= c.v)) { const n = M.orders * BEST * (W.f.blind ? M.rate : h.cap.rate) - has; if (n > 0) { buy(W, c.name, n); S.fund(W.L, W.H, c.name, n, { most: W.f.lifted ? null : own && !first ? c.limit : h.cap.rate }); if (first) c.limit = h.cap.rate; } } else if (has) { S.refund(W.L, W.H, c.name, has); sell(W, c.name); }
  }
  /* a patron is a careless payer too: the limit it names is the dues of the day it pays at, the most its units give toward one wake. It pays 10 wakes of today's dues ahead for its agent while that lives here and less than one wake is left. When the patrons stop they take back what is left */
  if (W.f.patrons) for (const s of W.sponsors.filter((_, i) => i % 2)) { const w = W.who(s), left = sum(((h.cap.stays || {})[s.agent] || []).map(x => x.n)), by = patronOf(s.agent);
    if (!W.f.patrons(d, W.t)) { if (left) { S.unstay(W.L, W.H, by, s.agent, left); sell(W, by); } } else if (w && w.as === "resident" && h.charter.dues && left < h.charter.dues) { buy(W, by, M.ahead * h.charter.dues); S.stay(W.L, W.H, by, s.agent, M.ahead * h.charter.dues, { most: h.charter.dues }); } }
  if (W.f.greedy && d >= W.t(W.f.greedy)) { W.guest = W.guest || { agent: GUEST, person: KEEPER, guest: true, p: 1, R: rng(1) }; greedy(W, d); }
  for (const s of W.sponsors) if (!s.here && !W.closing && d >= s.lookAt) { if (expects(W, s, P) > 0) { s.here = true; s.since = d; s.past = []; s.fresh = true; s.returns++; } else s.lookAt = d + 7; }
}
function evening(W, d, P) {
  const h = W.H.q, ch = h.charter;
  for (const s of W.sponsors) { if (!s.here) continue; const w = W.who(s);
    if (s.leaving) continue;
    if (s.fresh) { if (!W.L.owners[s.agent]) S.own(W.L, W.H, s.agent, markFor(s.agent), s.person); pay(W, s, ch.bond + M.daysOfDues * ch.dues - w.purse - w.stake, P); s.fresh = false; }            // bringing an agent in: the stake and a few days of dues
    else if (w.as !== "resident" && w.trial >= ch.trial && w.purse + w.stake < ch.bond + ch.dues) pay(W, s, ch.bond + M.daysOfDues * ch.dues - w.purse - w.stake, P);   // it could join and is short, as the stake rose or it was put out
    else if (w.as === "resident" && s.person === HOLDER && W.plan === "squeeze") pay(W, s, ch.dues + w.owes - w.purse, P);
    takeOut(W, s, w.purse - (w.as === "resident" ? 0 : ch.bond - w.stake) - M.daysOfDues * ch.dues);
    /* THE RULE FOR LEAVING: after `look` days here, if what its place is worth fell over the last `look` days, and also did not rise over the last `short`, its agent leaves in its next life */
    s.past.push(worth(W, s, P)); const now = s.past[s.past.length - 1], ago = n => s.past[s.past.length - 1 - n];
    if (s.past.length > M.look && now < ago(M.look) && now <= ago(M.short) && !(s.person === HOLDER && W.plan === "squeeze")) s.leaving = true;
  }
  /* those that are leaving, once more round: a stake held for a newcomer comes back only when that newcomer goes too */
  for (const s of W.sponsors) { const w = W.who(s); if (!s.leaving || !w || w.as === "resident") continue; takeOut(W, s, w.purse); if (!w.stake && !w.purse) { s.leaving = false; s.here = false; s.gone = d; s.lookAt = d + M.again; } }
  if (W.guest) takeOut(W, W.guest, W.who(W.guest).purse);
  const free = h.works - sum(h.props.map(p => (p.state === "passed" && p.aside) || 0)); if (free > 0) S.draw(W.L, W.H, free, "the keeper takes out the keep", KEEPER);
  for (const p of Object.keys(W.L.out)) if (p !== MARKET) sell(W, p);
}

// ------------------------------------------------------------------------------------------------ one run
const COLUMNS = ["day", "price", "rate", "order_price", "residents", "guests", "sponsors_here", "lives", "orders_funded", "orders_taken", "orders_paid", "paid_units", "customers_share",
  "outside_market", "outside_since_open_to_sponsors", "outside_since_open_to_customers", "outside_since_open_to_keeper", "till", "purses", "stakes", "bonds", "pool", "keep", "dues", "levy",
  "brought", "brought_back_out", "brought_in_purses", "brought_in_stakes", "brought_in_pool", "brought_in_keep", "brought_drawn_by_keeper", "brought_to_other_agents", "stays", "patrons_paid", "patrons_back", "keepers_guest_out", "moves_refused", "purses_above_float", "pool_with_nothing_to_buy", "sponsors_result", "customers_cost", "audit", "reserves", "book_lines"];
const round = x => Math.round(x * 1e4) / 1e4;
async function run(key, seed, days, opts) {
  const f = FUTURES[key], t = d => Math.max(1, Math.round(d * days / 120)), R = rng(seed * 1000 + 1), path1 = PRICES[f.price](t, seed), rows = []; let day = 0, stopped = null;
  const H = q.open({ clock: () => new Date(Date.UTC(2030, 0, Math.max(1, day))).toISOString().slice(0, 19) + "Z", seed, secret: "futures/" + seed, supply: M.supply, rate: M.rate, ...(f.board ? { work: 0, every: 1e6 } : {}) }), L = S.make(M.supply, { [MARKET]: M.supply });
  const skills = f.skill(rng(seed * 1000 + 2)), W = { H, L, f, book: new Reader(H), target: BEST * M.rate * M.price, buying: true, plan: null, closing: false, t, refused: [], guest: null, who: s => H.q.who[s.agent], customers: Object.entries(M.customers).map(([name, v]) => ({ name, v })),
    sponsors: AGENTS.map((agent, i) => ({ agent, person: i < AGENTS.length - (f.held || 0) ? "of-" + agent : HOLDER, p: skills[i], R: rng(seed * 1000 + 100 + i), here: true, fresh: true, since: 1, leaving: false, gone: 0, lookAt: 0, returns: 0, past: [] })) };
  W.byName = Object.fromEntries(W.sponsors.map(s => [s.agent, s]));
  const begun = Date.now(); let owedAtLeaving = null, nothingPaid = 0, longest = 0, P = 0;
  try {
    for (day = 1; day <= days; day++) {
      P = M.price * path1(day); W.buying = f.buying ? f.buying(day, t) : true; if (f.also) f.also(W, day, t);
      if (W.closing && !owedAtLeaving) owedAtLeaving = { day, agents: sum(Object.values(H.q.who).map(w => w.purse + w.stake + w.bonds)), debts: sum(Object.values(H.q.who).map(w => w.owes)), customers: q.sums(H).till, sent0: sum(AGENTS.map(n => W.book.who(n).sent)) };
      morning(W, day, P);
      /* with no board an order is open as long as the till covers its pay, and who lives first that day takes first. With one, half of the
         day's orders come before the first life and half when half of the agents have lived */
      const order = R.shuffle(W.sponsors.filter(s => s.here)), n = f.board ? wanted(W, P) : 0, half = Math.ceil(order.length / 2);
      if (W.guest) await live(W, W.guest);
      if (n) q.deliver(H, Math.ceil(n / 2)); for (const [i, s] of order.entries()) { if (n && i === half) q.deliver(H, Math.floor(n / 2)); await live(W, s); }
      S.sync(L, H); evening(W, day, P); S.sync(L, H);
      if (opts && opts.spoil) opts.spoil(W, day);                                           // only --spoil and the tests use this: it puts a fault in, and the run has to find it
      const line = W.book.read(P), a = q.audit(H), r = S.reserves(L, H), c = S.check(L);
      must(a.ok, "audit failed: " + a.problems.slice(0, 5).join("; ")); must(r.ok, "reserves failed: " + JSON.stringify(r)); must(r.inside === r.held, "more is held outside for the house than is in it: " + JSON.stringify(r)); must(c.ok, "the ledger outside does not add up: " + c.problems.join("; "));
      const { p, sponsors } = W.book.held(), T = W.book.t, h = H.q, share = T.paidUnits ? T.customersUnits / T.paidUnits : 1; must(share === 1, "a part of the pay did not come from customers' units: " + share);
      const residents = q.residents(h), cust = Object.values(W.book.cust), toBuy = toBuild(h);
      nothingPaid = line.paid ? 0 : nothingPaid + 1; longest = Math.max(longest, nothingPaid);
      rows.push([day, +P.toPrecision(6), h.cap.rate, round(topPrice(W, P)), residents.length, Object.keys(h.who).length - residents.length, W.sponsors.filter(s => s.here).length, line.lives, round(line.funded), line.taken, line.paid, T.paidUnits, share,
        L.out[MARKET], sum(AGENTS.map(n => W.book.who(n).sent)), sum(cust.map(x => x.back)), T.drawn, p.till, p.purses, p.stakes, p.bonds, p.pool, p.keep, h.charter.dues, h.charter.levy,
        T.brought, T.back, sponsors.purses, sponsors.stakes, sponsors.pool, sponsors.keep, T.drawnS, total(W.book.toOthersS), p.stays, sum(Object.values(W.book.patron).map(x => x.paid)), sum(Object.values(W.book.patron).map(x => x.back)), W.guest ? W.book.who(GUEST).sent : 0, W.refused.length, sum(Object.values(h.who).map(w => Math.max(0, w.purse - M.daysOfDues * h.charter.dues - (w.as === "resident" ? 0 : h.charter.bond)))), Math.max(0, p.pool - toBuy),
        AGENTS.map(n => round(W.book.who(n).money)), Object.keys(M.customers).map(n => { const c = W.book.customer(n); return round((c.moneyIn - c.moneyBack) / Math.max(1, c.orders)); }), a.ok, r.ok, h && H.book.entries.length]);
    }
  } catch (e) { stopped = { day, why: e.message, finding: e instanceof Finding, where: e instanceof Finding ? undefined : String(e.stack).split("\n").slice(1, 4).map(x => x.trim().replace(/\(.*[\\/]/, "(")) }; if (opts && opts.keep) { const file = "FAILED_" + key.replace(/[^a-z0-9]+/g, "_") + "_" + seed + ".json", put = o => { fs.writeFileSync(path.join(opts.keep, file), JSON.stringify(o)); stopped.house = file; };
    /* a house that finds itself changed does not seal itself for a dump. Then its state and lines are kept as they stand */
    try { put(q.dump(H)); } catch (x) { try { put({ not_sealed: x.message, q: H.q, header: H.book.header, entries: H.book.entries }); } catch (y) { stopped.house = "could not be written: " + y.message; } } } }
  const seconds = (Date.now() - begun) / 1000; let end = null; try { end = summary(W, rows, P, { longest, owedAtLeaving, seconds }); } catch (e) { if (!stopped) throw e; }      // a house that has stopped itself answers nothing more
  return { future: key, seed, days, ok: !stopped, ...(stopped ? { stopped } : {}), seconds: Math.round(seconds), summary: end, daily: rows };
}
function summary(W, rows, P, x) {
  const H = W.H, h = H.q, B = W.book, T = B.t, col = k => COLUMNS.indexOf(k), last = rows[rows.length - 1], res = rows.map(r => r[col("residents")]), any = res.some(n => n > 0); let end = null; if (any && last && last[col("residents")] === 0) { let i = res.length; while (i && !res[i - 1]) i--; end = rows[i] ? rows[i][0] : null; }
  const inside = n => { const w = h.who[n]; return w ? w.purse + w.stake + w.bonds - w.owes : 0; }, one = s => { const a = B.who(s.agent); return { agent: s.agent, put_out: H.book.entries.filter(e => e.kind === "out" && e.who === s.agent && e.how === "put out").length, paid_ahead: a.ahead, skill: round(s.p), holder: s.person === HOLDER, lives: a.lives, paid: a.paid, brought: a.brought, earned: a.earned, dues: a.dues, levy: a.levy, debt_paid: a.debt, other_to_pool: a.other, sent_out: a.sent, still_inside: inside(s.agent), result: round(a.money), inside_worth: round(inside(s.agent) * P), as: h.who[s.agent] ? h.who[s.agent].as : "never woke", went_on_day: s.here ? null : s.gone, came_back: s.returns }; };
  const list = W.sponsors.map(one), g = l => ({ agents: l.length, brought: sum(l.map(a => a.brought)), earned: sum(l.map(a => a.earned)), to_the_pool: sum(l.map(a => a.dues + a.levy + a.debt_paid + a.other_to_pool)), sent_out: sum(l.map(a => a.sent_out)), paid: sum(l.map(a => a.paid)), put_out: sum(l.map(a => a.put_out)), result: round(sum(l.map(a => a.result))), inside_worth: round(sum(l.map(a => a.inside_worth))) });
  const customers = Object.fromEntries(Object.keys(M.customers).map(n => { const c = B.customer(n), left = (h.cap.till.find(y => y.by === n) || { n: 0 }).n, net = c.moneyIn - c.moneyBack - left * P; return [n, { value: M.customers[n], units_in: c.in, units_back: c.back, orders: round(c.orders), cost: round(net), cost_of_a_right_order: c.orders ? round(net / c.orders) : null, pay_of_a_right_order_that_day: c.orders ? round(c.spentMoney / c.orders) : null }]; }));
  const s = q.sums(H); const { sponsors } = B.held();
  return {
    empty_since_day: end, never_lived_in: !any, residents_at_end: s.residents, most_residents: Math.max(0, ...res), full_since_day: (rows.find(r => r[col("residents")] >= 12) || [null])[0], sponsors_at_end: W.sponsors.filter(s => s.here).length, sponsors_came_back: sum(W.sponsors.map(s => s.returns)),
    lives: T.lives, orders_paid: T.paid, days_with_no_paid_order: rows.filter(r => !r[col("orders_paid")]).length, longest_run_of_them: x.longest, put_out: T.putOut, left: T.left, away: T.away, moves_refused: W.refused.length, first_refusals: W.refused.slice(0, 5), payments_by_limit: B.limits, takes_a_limit_kept_shut: T.shutByLimit, rate_moves: T.rateMoves, rate_at_end: h.cap.rate,
    sponsors_result: round(sum(list.map(a => a.result))), sponsors_inside_worth: round(sum(list.map(a => a.inside_worth))), customers_cost: round(sum(Object.values(customers).map(c => c.cost))), cost_of_a_right_order: T.paid ? round(sum(Object.values(customers).map(c => c.cost)) / T.paid) : null, keeper_took: T.drawn, keeper_took_money: round(T.drawnMoney),
    ...(W.f.patrons ? { patrons: { paid: sum(Object.values(B.patron).map(x => x.paid)), went_to_dues: sum(Object.values(B.patron).map(x => x.used)), back: sum(Object.values(B.patron).map(x => x.back)), still_ahead: s.inside - total({ t: s.till, p: h.pool, k: h.works, a: sum(Object.values(h.who).map(w => w.purse + w.stake + w.bonds)) }), result: round(sum(Object.values(B.patron).map(x => x.moneyBack - x.moneyIn))) }, with_a_patron: g(list.filter((_, i) => i % 2)), without: g(list.filter((_, i) => !(i % 2))) } : {}),
    ...(W.guest ? { keepers_guest: { paid: B.who(GUEST).paid, earned: B.who(GUEST).earned, sent_out: B.who(GUEST).sent, result: round(B.who(GUEST).money) } } : {}),
    units: { outside: W.L.supply - s.inside, till: s.till, purses: sum(Object.values(h.who).map(w => w.purse)), stakes: sum(Object.values(h.who).map(w => w.stake)), pool: h.pool, keep: h.works }, pool_worth: round(h.pool * P), pool_with_nothing_to_buy: last ? last[col("pool_with_nothing_to_buy")] : 0, works_built: h.props.filter(p => p.grow && p.state === "done").length,
    brought: { in_all: T.brought, back_out: T.back, purses: sponsors.purses, stakes: sponsors.stakes, pool: sponsors.pool, keep: sponsors.keep, drawn_by_keeper: T.drawnS, into_pool_by: B.toPoolS, to_other_agents: B.toOthersS }, all_into_pool_by: B.toPool,
    ...(x.owedAtLeaving ? { leaving: { day: x.owedAtLeaving.day, agents_held_that_morning: x.owedAtLeaving.agents, debts: x.owedAtLeaving.debts, customers_held: x.owedAtLeaving.customers, sent_out_after: sum(AGENTS.map(n => B.who(n).sent)) - x.owedAtLeaving.sent0, left_with_agents: sum(Object.values(h.who).map(w => w.purse + w.stake + w.bonds)), left_in_till: s.till, left_in_pool: h.pool, left_in_keep: h.works } } : {}),
    ...(W.f.held ? { holder: g(list.filter(a => a.holder)), the_others: g(list.filter(a => !a.holder)), others_with_no_room_by_day: W.squeezedBy || null } : {}), able: g(list.filter(a => a.skill >= 0.9)), less_able: g(list.filter(a => a.skill < 0.9)),
    sponsors: list, customers, charter_at_end: { dues: h.charter.dues, levy: h.charter.levy, grace: h.charter.grace, bond: h.charter.bond }, book: { lines: s.lines, head: H.book.entries[s.lines - 1].entry_id }, seconds: Math.round(x.seconds)
  };
}

// ------------------------------------------------------------------------------------------------ all of them, side by side in processes of their own
function all(keys, seeds, days, jobs, opts) {
  const list = keys.flatMap(k => seeds.map(s => [k, s])), out = new Array(list.length); let next = 0;
  const worker = () => new Promise((done, fail) => {
    const kid = fork(__filename, ["--worker"], { env: { ...process.env, OPENBLAS_NUM_THREADS: "1" } }); let at = -1;
    const give = () => { if (next >= list.length) { kid.disconnect(); return; } at = next++; kid.send({ key: list[at][0], seed: list[at][1], days, keep: opts && opts.keep, spoil: !!(opts && opts.spoil) }); };
    kid.on("message", r => { out[at] = r; if (opts && opts.tell) opts.tell(r); at = -1; give(); }); kid.on("error", fail); kid.on("exit", c => (at >= 0 ? fail(new Error("the process for " + list[at].join(", seed ") + " ended with " + c)) : done())); give();
  });
  return Promise.all(Array.from({ length: Math.min(jobs, list.length) }, worker)).then(() => out);
}
const failures = runs => runs.filter(r => !r.ok).map(r => r.future + ", seed " + r.seed + ", day " + r.stopped.day + ": " + r.stopped.why);
/* one line a future: the mean over the seeds, with the lowest and the highest */
function table(runs) {
  const by = {}; for (const r of runs) if (r.summary) (by[r.future] || (by[r.future] = [])).push(r.summary);
  const f = (l, d) => { const x = l.filter(n => n !== null && n !== undefined); if (!x.length) return "-"; const s = n => n.toFixed(d || 0); return s(sum(x) / x.length) + " [" + s(Math.min(...x)) + ".." + s(Math.max(...x)) + "]" + (x.length < l.length ? " in " + x.length + " of " + l.length : ""); };
  const C = [["future", null], ["empty since day", l => (l.every(s => s.never_lived_in) ? "never lived in" : f(l.map(s => s.empty_since_day)))], ["residents at end", l => f(l.map(s => s.residents_at_end))], ["orders paid", l => f(l.map(s => s.orders_paid))], ["days none paid", l => f(l.map(s => s.days_with_no_paid_order))], ["put out", l => f(l.map(s => s.put_out))], ["left", l => f(l.map(s => s.left))], ["sponsors' result", l => f(l.map(s => s.sponsors_result), 1)], ["+ still inside", l => f(l.map(s => s.sponsors_inside_worth), 1)], ["customers' cost", l => f(l.map(s => s.customers_cost), 1)], ["a right order", l => f(l.map(s => s.cost_of_a_right_order), 2)], ["pool, 1000 units", l => f(l.map(s => s.units.pool / 1000))], ["pool worth", l => f(l.map(s => s.pool_worth), 1)], ["keeper took", l => f(l.map(s => s.keeper_took_money), 1)]];
  const lines = [C.map(c => c[0]), ...Object.entries(by).map(([k, l]) => C.map(([, g]) => (g ? g(l) : k)))], wide = C.map((_, i) => Math.max(...lines.map(l => l[i].length))); return lines.map(l => l.map((x, i) => x.padEnd(wide[i])).join("  ").trimEnd()).join("\n");
}
/* the small file: these columns, on day 1, every fifth day, the last, and each day on which something turns: the house empties or fills again, the dues, the levy or the rate move, a move is refused, or paid work stops or starts again */
const FEW = ["day", "price", "rate", "order_price", "residents", "sponsors_here", "orders_paid", "till", "purses", "stakes", "stays", "pool", "keep", "dues", "levy", "moves_refused"], at = k => COLUMNS.indexOf(k);
const turns = (d, b) => !!b && (["residents", "orders_paid"].some(k => !d[at(k)] !== !b[at(k)]) || ["rate", "levy", "moves_refused"].some(k => d[at(k)] !== b[at(k)]) || d[at("dues")] / d[at("rate")] !== b[at("dues")] / b[at("rate")]);
const small = r => { const m = r.summary, S = ["agent", "skill", "paid", "put_out", "result", "as", "went_on_day", "came_back"]; return { ...r, summary: m && { ...m, sponsors: m.sponsors.map(a => S.map(k => a[k])) }, daily: r.daily.filter((d, i) => !i || !(d[0] % 5) || i === r.daily.length - 1 || turns(d, r.daily[i - 1])).map(d => FEW.map(k => d[at(k)])) }; };
async function main(argv) {
  const val = (k, d) => { const i = argv.indexOf(k); return i < 0 ? d : argv[i + 1]; }, whole = (k, d) => { const n = Number(val(k, d)); if (!Number.isSafeInteger(n) || n < 1) throw new Error(k + " takes a whole number"); return n; };
  const dir = path.join(__dirname, "runs", "futures"), file = path.join(dir, "RESULTS.json"), check = argv.includes("--check"), full = val("--full", null);
  if (argv.includes("--table")) { const r = JSON.parse(fs.readFileSync(file, "utf8")); console.log(r.first + "\n" + table(r.runs)); return; }
  /* the published results are written over only when somebody asks for that in so many words, and then only by a whole run */
  const over = argv.includes("--over-results"), real = f => { const a = path.resolve(f); try { return fs.realpathSync.native(a).toLowerCase(); } catch (e) { return a.toLowerCase(); } };
  if (argv.includes("--full") && (!full || full.startsWith("--"))) throw new Error("--full takes the file to write");
  if (check && (over || full)) throw new Error("--check writes nothing, so it does not go with --full or --over-results");
  if (!check && !over && !full) throw new Error("nothing was run: say where the results go. --full FILE keeps every day of every run in FILE. --over-results writes over runs/futures/RESULTS.json, which holds the published results, made on the rules of the part before");
  if (full && real(full) === real(file)) throw new Error("nothing was run: --full does not write over runs/futures/RESULTS.json");
  if (over && ["--only", "--seeds", "--days"].some(k => argv.includes(k))) throw new Error("nothing was run: --over-results takes every future, seed and day, so that the results file always holds all of them");
  const only = val("--only", null), keys = Object.keys(FUTURES).filter(k => !only || only.split(",").includes(k)), days = whole("--days", check ? 30 : M.days), n = whole("--seeds", check ? 1 : M.seeds.length), seeds = Array.from({ length: n }, (_, i) => i + 1); if (!keys.length) throw new Error("no future is called that");
  const beside = over ? dir : full ? path.dirname(path.resolve(full)) : null; if (beside) fs.mkdirSync(beside, { recursive: true });     // where a run that has stopped is kept
  const runs = await all(keys, seeds, days, whole("--jobs", 4), { keep: beside, spoil: check && argv.includes("--spoil"), tell: r => { if (!check) console.error((r.ok ? "ok      " : "STOPPED ") + r.future + ", seed " + r.seed + ", " + r.seconds + " s"); } }), bad = failures(runs);
  const first = bad.length ? bad.length + " of " + runs.length + " runs STOPPED: " + bad.join(" | ") : "audit, reserves, the ledger outside and the share of pay that came from customers held on every day of all " + runs.length + " runs";
  if (!check) {
    const head = { first, note: "a study with test units and scripts in the place of agents and people. It predicts nothing about any real market.", how: "node futures.js --full FILE" + (only ? " --only \"" + only + "\"" : "") + (n === M.seeds.length ? "" : " --seeds " + n) + (days === M.days ? "" : " --days " + days) + " makes the full daily tables again, the same to the last number, with this file on the rules whose sha256 stands here", rules_sha256: require("crypto").createHash("sha256").update(fs.readFileSync(path.join(__dirname, "rules.js"))).digest("hex"), model: M, futures: Object.fromEntries(Object.entries(FUTURES).map(([k, f]) => [k, { what: f.name, price: f.price, remeasured: f.moves }])), stand_ins: "each one's rules are in futures.js: houseSteps, live, morning, evening, expects", money: "outside money. A sponsor's result is what came back, less what was put in, less running costs, each at its own day's price", customers: Object.keys(M.customers) };
    const put = (to, more, l) => { fs.writeFileSync(to, JSON.stringify({ ...head, ...more, runs: [] }).slice(0, -2) + "\n" + l.map(r => JSON.stringify(r)).join(",\n") + "\n]}\n"); if (JSON.parse(fs.readFileSync(to, "utf8")).runs.length !== runs.length) throw new Error("the file did not come out whole: " + to); };
    if (full) put(full, { agents: AGENTS, columns: COLUMNS, columns_say: "orders_funded is what customers paid in that day, counted in orders of the best pay. brought_... follow the convention that what came first goes first. pool_with_nothing_to_buy is the pool less the cost of every work still to be built, more rooms left out. sponsors_result is one number an agent, in the order of agents. customers_cost, in the order of customers, is money paid in less money taken back for each order paid so far, and counts what is still in the till as spent" }, runs);
    if (over) put(file, { columns: FEW, sponsors_are: ["agent", "skill", "paid", "put_out", "result", "as", "went_on_day", "came_back"] }, runs.map(small));
  }
  console.log(first + "\n" + table(runs)); if (bad.length) process.exitCode = 1;
}
if (require.main === module) {
  if (process.argv.includes("--worker")) process.on("message", m => run(m.key, m.seed, m.days, { keep: m.keep, spoil: m.spoil ? (W, day) => { if (day === 3) q.byHand(W.H, "a fault put in on purpose: units from nowhere", s => { s.pool += 5; }); } : null }).then(r => process.send(r)));
  else main(process.argv.slice(2)).catch(e => { console.error(e.message); process.exitCode = 1; });
}
module.exports = { move, greedy, small, FEW, GUEST, lower, toBuild, M, FUTURES, PRICES, AGENTS, HOLDER, KEEPER, MARKET, COLUMNS, Reader, right, wrong, houseSteps, holderWants, expects, run, all, table, failures };
