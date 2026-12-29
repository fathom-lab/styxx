"use strict";
/* index_check.js: INDEX.md explains every part of the Quarters. This checks that it still points at real things.

     node index_check.js            every pointer in INDEX.md, and that no name the code gives out is left out
     node index_check.js --tables   the tables INDEX.md has to hold, made from the code (paste them between their marks)
     node index_check.js --json     the index as data: [{ part, term, says, code, tests, attacks, gets_through }], for
                                    a page to show. gets_through names the attacks of that entry that still beat the house

   What it can tell: a name that is not in rules.js, a test title or an attack scene that does not exist, a table that
   no longer says what the code says, and a charter number, a step, a kind of book line or a name rules.js gives out
   that the index never mentions. What it cannot tell: whether a sentence is true. Agents read it for that.

   What changed when the part on a house on a fixed supply came in. A test may also be one of supply.test.js, and an
   attack one of attacks_supply.js. The names of those scenes are long, so the index gives the beginning of one, which has
   to begin one scene only, and the data gives the whole name. Which of them still get through is not read from
   ATTACKS.md: attacks_supply.js is run, which takes some seconds, and every scene that gets through has to be pointed at and
   marked so. `supply.NAME` in a Code line is a name supply.js gives out, and the index has to name each of those too. A
   name rules.js gives out counts here also when it does not show in a list of its names. Four tables were added: the money
   numbers at two rates, and the steps, the kinds of line and the reasons of a move that only such a house has. The
   counts of tests and scenes from before are still those of quarters.test.js and attacks.js alone */
const fs = require("fs"), path = require("path"), { spawnSync } = require("child_process"), S = require("./supply"), q = require("./rules"), here = f => path.join(__dirname, f);
const src = fs.readFileSync(here("rules.js"), "utf8"), md = fs.existsSync(here("INDEX.md")) ? fs.readFileSync(here("INDEX.md"), "utf8").replace(/\r\n/g, "\n") : "";
const tests = [...fs.readFileSync(here("quarters.test.js"), "utf8").matchAll(/^test\("((?:[^"\\]|\\.)*)"/gm)].map(m => m[1].replace(/\\(.)/g, "$1"));
const scenes = [...fs.readFileSync(here("attacks.js"), "utf8").matchAll(/^attack\("((?:[^"\\]|\\.)*)", "((?:[^"\\]|\\.)*)"/gm)].map(m => m[2].replace(/\\(.)/g, "$1"));
/* the same two for a house on a fixed supply: its own tests, and its own scenes, which carry a number before the group. A test written once and run in a loop (the long run, five times) counts once here, by the beginning of its title */
const supplyTests = [...fs.readFileSync(here("supply.test.js"), "utf8").matchAll(/^(?:for .*\) )?test\("((?:[^"\\]|\\.)*)"/gm)].map(m => m[1].replace(/\\(.)/g, "$1")), allTests = [...tests, ...supplyTests];
const supplyScenes = [...fs.readFileSync(here("attacks_supply.js"), "utf8").matchAll(/^attack\(\d+, "(?:[^"\\]|\\.)*", "((?:[^"\\]|\\.)*)"/gm)].map(m => m[1].replace(/\\(.)/g, "$1"));
/* the whole name of the scene an attack pointer means: a scene of attacks.js by its name, one of attacks_supply.js by its beginning. A pointer that means no scene, or more than one, stays as it is written */
const sceneOf = a => { if (scenes.includes(a)) return a; const l = supplyScenes.filter(x => x.startsWith(a)); return l.length === 1 ? l[0] : a; };
/* what each of those scenes says of itself when it is run: { name, result }, or the reason there is no answer */
function runSupply() {
  const r = spawnSync(process.execPath, [here("attacks_supply.js"), "--json"], { encoding: "utf8", timeout: 240000, maxBuffer: 1 << 26, windowsHide: true });
  try { return { attacks: JSON.parse(r.stdout).attacks }; } catch (e) { return { why: r.error ? r.error.message : String(r.stderr || "it printed no answer").trim().slice(0, 200) }; }
}
const inCode = n => Object.hasOwn(q, n) || new RegExp("(^|\\n)(async )?(function|class) " + n + "\\b|\\b(const|let) " + n + " = |[,;] " + n + " = ").test(src);

/* the tables that come straight from the code */
const TABLES = {
  charter: () => ["| number | now | least | most | what it is |", "|---|---|---|---|---|", ...Object.entries(q.CHARTER).map(([k, v]) => "| `" + k + "` | " + v[0] + " | " + v[1] + " | " + v[2] + " | " + String(v[3]).replace(/\|/g, "/") + " |")].join("\n"),
  works: () => ["| work | each vote adds | costs the pool |", "|---|---|---|", ...Object.entries(q.WORKS).map(([k, v]) => "| `" + k + "` | " + v.by + " | " + v.cost + " |")].join("\n"),
  jobs: () => ["| job | file to hand in | pays |", "|---|---|---|", ...Object.entries(q.JOBS).map(([k, v]) => "| `" + k + "` | " + v.job.out + " | " + v.job.pay + " |")].join("\n"),
  /* read from two houses that were just opened: the numbers that differ are the ones the rate moves */
  money: () => { const at = rate => { const H = q.open({ supply: 1000, rate }); return Object.fromEntries([...q.charter(H).matchAll(/^- ([a-z]+) is (\d+) \((\d+) to (\d+)\)/gm)].map(m => [m[1], m.slice(2, 5)])); }, a = at(1), b = at(10); return ["| number | at rate 1 | at rate 10 | least at 10 | most at 10 |", "|---|---|---|---|---|", ...Object.keys(a).filter(k => a[k][0] !== b[k][0]).map(k => "| `" + k + "` | " + a[k][0] + " | " + b[k].join(" | ") + " |")].join("\n"); },
};
const between = (name) => { const m = new RegExp("<!-- " + name + ":begin -->\\n([\\s\\S]*?)\\n<!-- " + name + ":end -->").exec(md); return m ? m[1] : null; };
/* the steps the house's own form shows an agent, read from the form */
const form = src.slice(src.indexOf("const FORM = "), src.indexOf("function wakeText")), STEPS = [...new Set([...form.matchAll(/(?:^|\\n|"|`|>|\})([A-Z]{3,}(?: [A-Z]{2,})?):/gm)].map(m => m[1]))].filter(s => s !== "WITH").sort();
/* what only a house on a fixed supply has: the steps its form shows a guest and the other house's does not, its kinds of line, and the reasons of a move that tell.js has words of its own for */
const stepsIn = o => { const H = q.open(o), w = q.wake(H, "ana", "a mark"); return [...new Set([...q.wakeText(H, w).matchAll(/^([A-Z]{3,}(?: [A-Z]{2,})?):/gm)].map(m => m[1]))]; }, SUPPLY_STEPS = (() => { const old = stepsIn({}); return stepsIn({ supply: 1000 }).filter(s => !old.includes(s)).sort(); })();
const SUPPLY_KINDS = q.CAP_KINDS.filter(k => !q.KINDS.includes(k)), teller = fs.readFileSync(here("tell.js"), "utf8"), SUPPLY_MOVES = [...teller.slice(teller.indexOf("const MOVES = {"), teller.indexOf("const supplied = ")).matchAll(/^  "([^"]+)": e => /gm)].map(m => m[1]).sort();

/* the entries: a part is a "## " heading, a term is a "### " heading, with its sentences and its pointers under it */
function entries() {
  const out = []; let part = "", cur = null;
  for (const line of md.split("\n")) {
    if (/^## /.test(line)) { part = line.slice(3).trim(); cur = null; continue; }
    if (/^### /.test(line)) { cur = { part, term: line.slice(4).trim(), says: "", code: [], tests: [], attacks: [], gets_through: [] }; out.push(cur); continue; }
    if (!cur || /^<!--/.test(line)) continue;
    if (/^Code: /.test(line)) { cur.code.push(...[...line.matchAll(/`([^`]+)`/g)].map(m => m[1])); continue; }
    if (/^Shown by: /.test(line)) { cur.tests.push(...[...line.matchAll(/test "([^"]+)"/g)].map(m => m[1])); for (const m of line.matchAll(/attack "([^"]+)"( \(gets through\))?/g)) { const a = sceneOf(m[1]); cur.attacks.push(a); if (m[2]) cur.gets_through.push(a); } continue; }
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
    for (const c of e.code) { const [a, b] = c.split("."); if (a === "supply" && b !== undefined ? !Object.hasOwn(S, b) : b !== undefined ? !(Object.hasOwn(q, a) && q[a] && Object.hasOwn(q[a], b)) : !inCode(c)) bad.push(e.term + ": `" + c + "` is not in " + (a === "supply" && b !== undefined ? "what supply.js gives out" : "rules.js")); }
    for (const t of e.tests) { const n = allTests.filter(x => x.startsWith(t)).length; if (n !== 1) bad.push(e.term + ": test \"" + t + "\" begins " + n + " test titles, not 1"); }
    for (const a of e.attacks) if (!scenes.includes(a) && !supplyScenes.includes(a)) bad.push(e.term + ": attack \"" + a + "\" is not a scene in attacks.js, and does not begin one scene, and only one, in attacks_supply.js");
  }
  for (const [name, make] of Object.entries(TABLES)) { const has = between(name); if (has === null) bad.push("the " + name + " table is missing"); else if (has.trim() !== make()) bad.push("the " + name + " table is not what the code gives now: node index_check.js --tables"); }
  const rows = name => [...(between(name) || "").matchAll(/^\| `([^`]+)`/gm)].map(m => m[1].replace(/:$/, "")).sort();
  const same = (a, b, what) => { const A = a.filter(x => !b.includes(x)), B = b.filter(x => !a.includes(x)); if (A.length) bad.push(what + ": the index has " + A.join(", ") + ", which the code does not"); if (B.length) bad.push(what + ": the code has " + B.join(", ") + ", which the index does not"); };
  same(rows("kinds"), q.KINDS.slice().sort(), "kinds of book line"); same(rows("steps"), STEPS, "steps an agent can write");
  same(rows("supply-kinds"), SUPPLY_KINDS, "kinds of book line of a house on a fixed supply"); same(rows("supply-steps"), SUPPLY_STEPS, "steps of a house on a fixed supply"); same(rows("supply-moves"), SUPPLY_MOVES, "reasons of a move in a house on a fixed supply");
  if (!SUPPLY_KINDS.length || !SUPPLY_STEPS.length || SUPPLY_MOVES.length < 8) bad.push("the steps, kinds and moves of a house on a fixed supply were not all read from the code");
  if (STEPS.length < 12) bad.push("only " + STEPS.length + " steps were read from the form");
  /* a scene that still beats the house is marked "(gets through)" wherever the index points at it, and ATTACKS.md, which is made from the run, says which those are */
  const marked = new Set(E.flatMap(e => e.gets_through)), plain = new Set(E.flatMap(e => e.attacks.filter(a => !e.gets_through.includes(a))));
  for (const a of marked) if (plain.has(a)) bad.push("attack \"" + a + "\" is marked (gets through) in one place and not in another");
  if (fs.existsSync(here("ATTACKS.md"))) { const through = [...fs.readFileSync(here("ATTACKS.md"), "utf8").matchAll(/^\|[^|]*\|([^|]+)\|[^|]*\|\*\*GOT THROUGH\*\*\|/gm)].map(m => m[1].trim());
    for (const a of through) if (!marked.has(a) && (plain.has(a))) bad.push("attack \"" + a + "\" gets through in ATTACKS.md, and the index does not mark it so"); for (const a of marked) if (!supplyScenes.includes(a) && !through.includes(a)) bad.push("attack \"" + a + "\" is marked (gets through), and ATTACKS.md says it is held"); }
  /* the scenes of a house on a fixed supply say it themselves, when they are run */
  const ran = runSupply(); if (!ran.attacks) bad.push("attacks_supply.js gave no answer: " + ran.why);
  else { if (ran.attacks.length !== supplyScenes.length || ran.attacks.some(x => !supplyScenes.includes(x.name))) bad.push("the scenes read from attacks_supply.js are not the ones it runs");
    for (const x of ran.attacks) { if (x.result === "still gets through") { if (!marked.has(x.name)) bad.push("attack \"" + x.name + "\" still gets through, and the index does not say so"); } else if (x.result !== "stopped") bad.push("attack \"" + x.name + "\" ends in " + x.result); else if (marked.has(x.name)) bad.push("attack \"" + x.name + "\" is marked (gets through), and it is stopped"); } }
  for (const k of Object.keys(S)) if (!ticks.has("supply." + k)) bad.push("supply.js gives out `" + k + "`, which the index never names as `supply." + k + "`");
  for (const k of Object.getOwnPropertyNames(q)) if (!ticks.has(k) && ![...ticks].some(t => t.split(".")[0] === k)) bad.push("rules.js gives out `" + k + "`, which the index never names");
  const usedT = new Set(E.flatMap(e => e.tests.map(t => allTests.find(x => x.startsWith(t))))), usedA = new Set(E.flatMap(e => e.attacks));
  for (const t of [...supplyTests, ...supplyScenes].filter(t => !usedT.has(t) && !usedA.has(t))) bad.push("nothing in the index points at \"" + t.slice(0, 60) + "\"");
  return { bad, entries: E.length, pointers: E.reduce((a, e) => a + e.code.length + e.tests.length + e.attacks.length, 0), tests: tests.length, tests_pointed_at: tests.filter(t => usedT.has(t)).length, scenes: scenes.length, scenes_pointed_at: scenes.filter(s => usedA.has(s)).length, tests_never_pointed_at: tests.filter(t => !usedT.has(t)).map(t => t.slice(0, 60)), scenes_never_pointed_at: scenes.filter(s => !usedA.has(s)),
    supply_tests: supplyTests.length, supply_tests_pointed_at: supplyTests.filter(t => usedT.has(t)).length, supply_scenes: supplyScenes.length, supply_scenes_pointed_at: supplyScenes.filter(s => usedA.has(s)).length, supply_never_pointed_at: [...supplyTests, ...supplyScenes].filter(t => !usedT.has(t) && !usedA.has(t)) };
}
module.exports = { check, entries, TABLES, STEPS };

if (require.main === module) {
  const a = process.argv.slice(2);
  if (a.includes("--tables")) { for (const [n, make] of Object.entries(TABLES)) console.log("<!-- " + n + ":begin -->\n" + make() + "\n<!-- " + n + ":end -->\n"); console.log("steps the form shows: " + STEPS.join(", ")); console.log("kinds of line: " + q.KINDS.join(", ")); console.log("only in a house on a fixed supply: steps " + SUPPLY_STEPS.join(", ") + "; kinds of line " + SUPPLY_KINDS.join(", ") + "; reasons of a move " + SUPPLY_MOVES.join("; ")); }
  else if (a.includes("--json")) console.log(JSON.stringify(entries(), null, 1));
  else { const r = check(); console.log(r.entries + " entries, " + r.pointers + " pointers; " + r.tests_pointed_at + " of " + r.tests + " tests and " + r.scenes_pointed_at + " of " + r.scenes + " attack scenes are pointed at; of a house on a fixed supply " + r.supply_tests_pointed_at + " of " + r.supply_tests + " tests and " + r.supply_scenes_pointed_at + " of " + r.supply_scenes + " scenes"); for (const b of r.bad) console.log("  WRONG: " + b); console.log(r.bad.length ? r.bad.length + " things wrong" : "every pointer leads somewhere, and no name the code gives out is left out"); process.exit(r.bad.length ? 1 : 0); }
}
