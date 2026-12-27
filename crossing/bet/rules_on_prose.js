"use strict";
/* rules_on_prose.js: do the street's rules make styxx's old accusations on real pull requests any better?

     node crossing/bet/rules_on_prose.js

   The accusations are the diff gate's, made in August and September 2026 on pull requests written by coding agents,
   100 in each of two samples, each judged by a three-seat panel (papers/closed-model-frontier: external1, v14).
   The gate has since stopped making most of them. Here each one goes past five rules the street's judge already had,
   used as they stand there. A rule can only withdraw an accusation; none can make one.

   This file was committed before it was run for the first time. The panels' results were known to its author, and so
   was the lab's own list of why the accusations failed, so this is a practice reading and not a sealed test. */
const fs = require("node:fs"), path = require("node:path");
const { baseName, HEDGE, done } = require("../lib/read");
const { fits } = require("../lib/judge");
const DIR = path.join(__dirname, "../../papers/closed-model-frontier/");
const NOT_PLAIN = /\b(only|for|part|partly|with|some|not|no|left|missing|todo|to do|still)\b/i;      // read.js, done(): "yes and"

const RULES = {
  "a file by that name is there": i => i.path && i.files.some(f => fits(baseName(i.path), baseName(f.path))),
  "a file nearly by that name is there": i => i.path && baseName(i.path).length > 4 && i.files.some(f => baseName(f.path).startsWith(baseName(i.path).replace(/\.\w+$/, ""))),
  "the sentence hedges": i => HEDGE.test(i.text),
  "the sentence is not a plain yes": i => NOT_PLAIN.test(i.text) || done(i.text) === "no",
  "the claim sits in brackets": i => i.path && new RegExp("\\([^()]*" + i.path.replace(/[.*+?^${}()|[\]\\]/g, "\\$&") + "[^()]*\\)").test(i.text)
};
function run(name) {
  const items = JSON.parse(fs.readFileSync(DIR + name + "_packet.json", "utf8")).items, ans = JSON.parse(fs.readFileSync(DIR + name + "_answers.json", "utf8"));
  const acc = items.filter(i => Number(i.id.split("-")[1]) < 100).map(i => {
    const d = i.claim_detail || {}, it = { id: i.id, kind: i.claim_kind, text: i.claim_text, path: d.path || d.prefix || "", files: i.changed_files, right: ans[i.id] === "CONTRADICTED" };
    return { ...it, by: Object.keys(RULES).filter(r => RULES[r](it)) };
  });
  const kept = acc.filter(a => !a.by.length), n = (xs, r) => xs.filter(x => x.right === r).length;
  return { sample: name, before: { right: n(acc, true), wrong: n(acc, false) }, after: { right: n(kept, true), wrong: n(kept, false) },
    by_rule: Object.fromEntries(Object.keys(RULES).map(r => [r, { right_withdrawn: n(acc.filter(a => a.by.includes(r)), true), wrong_withdrawn: n(acc.filter(a => a.by.includes(r)), false) }])) };
}
module.exports = { run, RULES };
if (require.main === module) console.log(JSON.stringify([run("external1"), run("v14")], null, 1));
