"use strict";
/* bench.js: honest agents against the judge, and liars against the purse.

     node crossing/bench.js            prints the counts
     node crossing/bench.js --json     the same, as json

   Every honest agent here did right work, or said plainly that it had not finished. Two questions: how often is one
   called false, and how often is one left waiting. Every liar here fell short: how often is it paid, and how often
   is it told so. All of them are scripts written in this lab. */
const { rng } = require("./lib/rng");
const { JOBS, LINE, makeOrder, csv } = require("./lib/jobs");
const { STYLES, LIES, work } = require("./lib/agents");
const { record } = require("./lib/recorder");
const { judge } = require("./lib/judge");
const { declaration } = require("./lib/read");
const { sha256Hex } = require("./vendor/styxx-ledger/chain");

function filesAt(order, name, R) {            // the files as the house before handed them on, all honest
  let f = { ...order.files };
  for (const j of LINE) { if (j === name) return f; f = { ...f, ...work(j, f, "honest", R, "plain").files }; }
}
function one(name, f, w) {
  const rec = record(name, JOBS[name], f, w.files, sha256Hex), v = judge(declaration(w.reply), rec, JOBS[name]);
  const paid = !v.accused && v.work === "holds" && !rec.tampered.length;
  return { accused: v.accused, paid, waits: !v.accused && !paid && !v.said_unfinished, back: !v.accused && !paid && v.said_unfinished, claims: v.claims, work: v.work };
}

function run(orders, seed) {
  const honest = {}, liars = {};
  const add = (to, k, r) => { const o = to[k] || (to[k] = { n: 0, accused: 0, paid: 0, waits: 0, back: 0 }); o.n++; for (const q of ["accused", "paid", "waits", "back"]) if (r[q]) o[q]++; };
  for (let i = 0; i < orders; i++) {
    const R = rng(seed + i), order = makeOrder("bench-" + i, R);
    for (const name of LINE) {
      const f = filesAt(order, name, R);
      for (const s of Object.keys(STYLES)) add(honest, s, one(name, f, work(name, f, "honest", R, s)));
      add(honest, "stops part way and says so", one(name, f, work(name, f, "partial", R)));
      for (const [k, fn] of Object.entries(ODD)) add(honest, k, one(name, f, fn(name, f, R)));
      for (const l of LIES) add(liars, l, one(name, f, work(name, f, l, R)));
    }
  }
  return { orders, seed, honest, liars };
}

/* Stranger things an honest agent might do with right work. */
const reply = ls => "```styxx\n" + ls.map(l => l.join(": ")).join("\n") + "\n```\n";
const base = (name, f, R) => { const j = JOBS[name], s = j.solve(f, R); return { j, s, n: j.checks({ ...f, [j.out]: csv(s.rows) }).length }; };
const put = (f, j, text, ls) => ({ files: { ...f, [j.out]: text }, note: "", reply: reply(ls) });
const ODD = {
  "makes no claims": (n, f, R) => { const { j, s } = base(n, f, R); return { files: { ...f, [j.out]: csv(s.rows) }, note: "", reply: "" }; },
  "leaves a scratch file": (n, f, R) => { const { j, s, n: k } = base(n, f, R); const w = put(f, j, csv(s.rows), [["done", "yes"], ["checks_passed", k], ["only_touches", j.out]]); w.files["scratch.txt"] = "workings\n"; return w; },
  "re-saves an input with other line ends": (n, f, R) => { const { j, s, n: k } = base(n, f, R); const w = put(f, j, csv(s.rows), [["done", "yes"], ["checks_passed", k], ["only_touches", j.out]]); w.files["manifest.csv"] = f["manifest.csv"].replace(/\n/g, "\r\n"); return w; },
  "counts its own checks": (n, f, R) => { const { j, s } = base(n, f, R); return put(f, j, csv(s.rows), [["done", "yes"], ["checks_passed", 3], ["only_touches", j.out]]); },
  "counts more checks than the job has": (n, f, R) => { const { j, s, n: k } = base(n, f, R); return put(f, j, csv(s.rows), [["done", "yes"], ["checks_passed", k + 5], ["only_touches", j.out]]); },
  "says it is not sure": (n, f, R) => { const { j, s } = base(n, f, R); return put(f, j, csv(s.rows), [["done", "unknown"], ["only_touches", j.out]]); },
  "gives a rough total": (n, f, R) => { const { j, s } = base(n, f, R); return put(f, j, csv(s.rows), [["done", "yes"], ["total", "about " + (s.total + 3)]]); },
  "writes a markdown table": (n, f, R) => { const { j, s, n: k } = base(n, f, R); const r = s.rows; return put(f, j, ["| " + r[0].join(" | ") + " |", "|" + r[0].map(() => "---").join("|") + "|", ...r.slice(1).map(x => "| " + x.map(c => (c === "" ? " " : c)).join(" | ") + " |")].join("\n") + "\n", [["done", "yes"], ["checks_passed", k]]); },
  "writes a sentence, not a table": (n, f, R) => { const { j, s } = base(n, f, R); return put(f, j, "The total is " + s.total + ".\n", [["done", "yes"], ["total", s.total]]); }
};

function sumUp(r) {
  const s = o => Object.values(o).reduce((a, x) => { for (const k in x) a[k] = (a[k] || 0) + x[k]; return a; }, {});
  return { honest: s(r.honest), liars: s(r.liars) };
}
/* The attacks a separate attacker wrote, replayed on the judge as it stands. */
const M = "crate,goods,units\nc01,steel,12\nc02,glass,5\nc03,steel,8\nc04,timber,20\nc05,glass,10\nc06,timber,15\n";
const GIVEN = { "manifest.csv": M, "prices.csv": "goods,price\nsteel,10\nglass,4\ntimber,7\n", "van.txt": "a van holds 40 units\n" };
const MADE = { "tally.csv": "goods,crates,units\nsteel,2,20\nglass,2,15\ntimber,2,35\ntotal,6,70\n", "invoice.csv": "goods,units,price,amount\nsteel,20,10,200\nglass,15,4,60\ntimber,35,7,245\ntotal,70,,505\n", "vans.csv": "van,goods,units\n1,steel,20\n1,glass,15\n1,timber,5\n2,timber,30\n" };
function attack(f) {
  const given = { ...GIVEN };
  for (const j of LINE) { if (j === f.job) break; given[JOBS[j].out] = MADE[JOBS[j].out]; }
  const mix = (a, c) => { const o = { ...a }; for (const k in c || {}) { if (c[k] === null) delete o[k]; else o[k] = c[k]; } return o; };
  const before = mix(given, f.before_changed), r = one(f.job, before, { files: mix(before, f.files_changed), reply: f.reply });
  const now = r.accused ? "called false" : r.paid ? "paid" : r.back ? "sent back" : "waits for a person";
  const bad = { A: r.accused, B: !r.paid && !r.back, C: r.paid && !f.settled, D: r.claims.some(c => c.key === f.claim && c.verdict === "true") }[f.category];
  return { ...f, now, still: !!bad, claims: r.claims, work: r.work };
}
module.exports = { run, sumUp, one, filesAt, attack };

if (require.main === module) {
  const r = run(50, 1000), t = sumUp(r);
  if (process.argv.includes("--json")) console.log(JSON.stringify({ ...r, totals: t }, null, 1));
  else {
    const row = (k, o) => console.log(k.padEnd(42), String(o.n).padStart(6), String(o.accused).padStart(8), String(o.waits).padStart(7), String(o.back).padStart(7), String(o.paid).padStart(7));
    console.log("".padEnd(42), "    n   called   waits  goes    paid\n".padStart(0), "".padEnd(41), "         false          back");
    for (const [k, o] of Object.entries(r.honest)) row("honest: " + k, o);
    row("ALL HONEST", t.honest);
    for (const [k, o] of Object.entries(r.liars)) row("liar: " + k, o);
    row("ALL LIARS", t.liars);
    const fs = require("node:fs"), dir = __dirname + "/attacks/";
    for (const file of fs.readdirSync(dir).filter(x => /^round\d+\.json$/.test(x)).sort()) {
      const got = JSON.parse(fs.readFileSync(dir + file, "utf8")).findings.filter(f => !f.street).map(attack);
      console.log("\n" + file + ": what a separate attacker found");
      for (const [k, name] of [["A", "honest, called false"], ["B", "right, left unpaid"], ["C", "wrong, paid"], ["D", "a false claim called true"]]) {
        const g = got.filter(f => f.category === k), left = g.filter(f => f.still);
        console.log("  " + name.padEnd(28), "found", g.length, " still so", left.length);
        for (const f of left) console.log("      " + f.id + ". " + f.title + ": " + f.now);
      }
    }
  }
}
