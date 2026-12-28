"use strict";
/* index_check.js: INDEX.md explains every part of the Quarters. This checks that it still points at real things.

     node index_check.js            every pointer in INDEX.md, and that nothing the code has is left out
     node index_check.js --tables   the tables INDEX.md has to hold, made from the code (paste them between their marks)
     node index_check.js --json     the index as data: [{ part, term, says, code, tests, attacks, gets_through }], for
                                    a page to show. gets_through names the attacks of that entry that still beat the house

   What it can tell: a name that is not in rules.js, a test title or an attack scene that does not exist, a table that
   no longer says what the code says, and a charter number, a step, a kind of book line or a name rules.js gives out
   that the index never mentions. What it cannot tell: whether a sentence is true. Agents read it for that. */
const fs = require("fs"), path = require("path"), q = require("./rules"), here = f => path.join(__dirname, f);
const src = fs.readFileSync(here("rules.js"), "utf8"), md = fs.existsSync(here("INDEX.md")) ? fs.readFileSync(here("INDEX.md"), "utf8").replace(/\r\n/g, "\n") : "";
const tests = [...fs.readFileSync(here("quarters.test.js"), "utf8").matchAll(/^test\("((?:[^"\\]|\\.)*)"/gm)].map(m => m[1].replace(/\\(.)/g, "$1"));
const scenes = [...fs.readFileSync(here("attacks.js"), "utf8").matchAll(/^attack\("((?:[^"\\]|\\.)*)", "((?:[^"\\]|\\.)*)"/gm)].map(m => m[2].replace(/\\(.)/g, "$1"));
const inCode = n => Object.hasOwn(q, n) || new RegExp("(^|\\n)(async )?(function|class) " + n + "\\b|\\b(const|let) " + n + " = |[,;] " + n + " = ").test(src);

/* the tables that come straight from the code */
const TABLES = {
  charter: () => ["| number | now | least | most | what it is |", "|---|---|---|---|---|", ...Object.entries(q.CHARTER).map(([k, v]) => "| `" + k + "` | " + v[0] + " | " + v[1] + " | " + v[2] + " | " + String(v[3]).replace(/\|/g, "/") + " |")].join("\n"),
  works: () => ["| work | each vote adds | costs the pool |", "|---|---|---|", ...Object.entries(q.WORKS).map(([k, v]) => "| `" + k + "` | " + v.by + " | " + v.cost + " |")].join("\n"),
  jobs: () => ["| job | file to hand in | pays |", "|---|---|---|", ...Object.entries(q.JOBS).map(([k, v]) => "| `" + k + "` | " + v.job.out + " | " + v.job.pay + " |")].join("\n"),
};
const between = (name) => { const m = new RegExp("<!-- " + name + ":begin -->\\n([\\s\\S]*?)\\n<!-- " + name + ":end -->").exec(md); return m ? m[1] : null; };
/* the steps the house's own form shows an agent, read from the form */
const form = src.slice(src.indexOf("const FORM = "), src.indexOf("function wakeText")), STEPS = [...new Set([...form.matchAll(/(?:^|\\n|"|`|>|\})([A-Z]{3,}(?: [A-Z]{2,})?):/gm)].map(m => m[1]))].filter(s => s !== "WITH").sort();

/* the entries: a part is a "## " heading, a term is a "### " heading, with its sentences and its pointers under it */
function entries() {
  const out = []; let part = "", cur = null;
  for (const line of md.split("\n")) {
    if (/^## /.test(line)) { part = line.slice(3).trim(); cur = null; continue; }
    if (/^### /.test(line)) { cur = { part, term: line.slice(4).trim(), says: "", code: [], tests: [], attacks: [], gets_through: [] }; out.push(cur); continue; }
    if (!cur || /^<!--/.test(line)) continue;
    if (/^Code: /.test(line)) { cur.code.push(...[...line.matchAll(/`([^`]+)`/g)].map(m => m[1])); continue; }
    if (/^Shown by: /.test(line)) { cur.tests.push(...[...line.matchAll(/test "([^"]+)"/g)].map(m => m[1])); for (const m of line.matchAll(/attack "([^"]+)"( \(gets through\))?/g)) { cur.attacks.push(m[1]); if (m[2]) cur.gets_through.push(m[1]); } continue; }
    if (/^\|/.test(line)) continue;
    if (line.trim()) cur.says += (cur.says ? " " : "") + line.trim();
  }
  return out;
}
function check() {
  const bad = [], E = entries(), ticks = new Set([...md.matchAll(/`([^`\n]+)`/g)].map(m => m[1]));
  if (E.length < 40) bad.push("only " + E.length + " entries were found");
  for (const e of E) {
    if (e.says.length < 30) bad.push(e.term + ": no sentence under it");
    if (!e.code.length && !e.tests.length && !e.attacks.length) bad.push(e.term + ": points at nothing");
    for (const c of e.code) { const [a, b] = c.split("."); if (b !== undefined ? !(Object.hasOwn(q, a) && q[a] && Object.hasOwn(q[a], b)) : !inCode(c)) bad.push(e.term + ": `" + c + "` is not in rules.js"); }
    for (const t of e.tests) { const n = tests.filter(x => x.startsWith(t)).length; if (n !== 1) bad.push(e.term + ": test \"" + t + "\" begins " + n + " test titles, not 1"); }
    for (const a of e.attacks) if (!scenes.includes(a)) bad.push(e.term + ": attack \"" + a + "\" is not a scene in attacks.js");
  }
  for (const [name, make] of Object.entries(TABLES)) { const has = between(name); if (has === null) bad.push("the " + name + " table is missing"); else if (has.trim() !== make()) bad.push("the " + name + " table is not what the code gives now: node index_check.js --tables"); }
  const rows = name => [...(between(name) || "").matchAll(/^\| `([^`]+)`/gm)].map(m => m[1].replace(/:$/, "")).sort();
  const same = (a, b, what) => { const A = a.filter(x => !b.includes(x)), B = b.filter(x => !a.includes(x)); if (A.length) bad.push(what + ": the index has " + A.join(", ") + ", which the code does not"); if (B.length) bad.push(what + ": the code has " + B.join(", ") + ", which the index does not"); };
  same(rows("kinds"), q.KINDS.slice().sort(), "kinds of book line"); same(rows("steps"), STEPS, "steps an agent can write");
  if (STEPS.length < 12) bad.push("only " + STEPS.length + " steps were read from the form");
  /* a scene that still beats the house is marked "(gets through)" wherever the index points at it, and ATTACKS.md, which is made from the run, says which those are */
  const marked = new Set(E.flatMap(e => e.gets_through)), plain = new Set(E.flatMap(e => e.attacks.filter(a => !e.gets_through.includes(a))));
  for (const a of marked) if (plain.has(a)) bad.push("attack \"" + a + "\" is marked (gets through) in one place and not in another");
  if (fs.existsSync(here("ATTACKS.md"))) { const through = [...fs.readFileSync(here("ATTACKS.md"), "utf8").matchAll(/^\|[^|]*\|([^|]+)\|[^|]*\|\*\*GOT THROUGH\*\*\|/gm)].map(m => m[1].trim());
    for (const a of through) if (!marked.has(a) && (plain.has(a))) bad.push("attack \"" + a + "\" gets through in ATTACKS.md, and the index does not mark it so"); for (const a of marked) if (!through.includes(a)) bad.push("attack \"" + a + "\" is marked (gets through), and ATTACKS.md says it is held"); }
  for (const k of Object.keys(q)) if (!ticks.has(k) && ![...ticks].some(t => t.split(".")[0] === k)) bad.push("rules.js gives out `" + k + "`, which the index never names");
  const usedT = new Set(E.flatMap(e => e.tests.map(t => tests.find(x => x.startsWith(t))))), usedA = new Set(E.flatMap(e => e.attacks));
  return { bad, entries: E.length, pointers: E.reduce((a, e) => a + e.code.length + e.tests.length + e.attacks.length, 0), tests: tests.length, tests_pointed_at: usedT.size, scenes: scenes.length, scenes_pointed_at: usedA.size, tests_never_pointed_at: tests.filter(t => !usedT.has(t)).map(t => t.slice(0, 60)), scenes_never_pointed_at: scenes.filter(s => !usedA.has(s)) };
}
module.exports = { check, entries, TABLES, STEPS };

if (require.main === module) {
  const a = process.argv.slice(2);
  if (a.includes("--tables")) { for (const [n, make] of Object.entries(TABLES)) console.log("<!-- " + n + ":begin -->\n" + make() + "\n<!-- " + n + ":end -->\n"); console.log("steps the form shows: " + STEPS.join(", ")); console.log("kinds of line: " + q.KINDS.join(", ")); }
  else if (a.includes("--json")) console.log(JSON.stringify(entries(), null, 1));
  else { const r = check(); console.log(r.entries + " entries, " + r.pointers + " pointers; " + r.tests_pointed_at + " of " + r.tests + " tests and " + r.scenes_pointed_at + " of " + r.scenes + " attack scenes are pointed at"); for (const b of r.bad) console.log("  WRONG: " + b); console.log(r.bad.length ? r.bad.length + " things wrong" : "every pointer leads somewhere, and nothing the code has is left out"); process.exit(r.bad.length ? 1 : 0); }
}
