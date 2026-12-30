"use strict";
/* record.js: a record that shows when a line in it was changed. One JSON line for each thing, with a clock time in
   milliseconds, and in `after` the seal of the line before it.
     node record.js FILE     goes through a record and says whether every line still follows from the one before */
const fs = require("node:fs"), path = require("node:path"), crypto = require("node:crypto");
const seal = t => crypto.createHash("sha256").update(String(t)).digest("hex"), first = seal("the first line").slice(0, 24);
const mask = t => String(t).replace(/\bdc[ipk]_[\w-]+/g, "(pass)");
const lines = f => (fs.existsSync(f) ? fs.readFileSync(f, "utf8").split("\n").filter(Boolean) : []);
const read = f => lines(f).map(l => JSON.parse(l));
function open(f) {
  fs.mkdirSync(path.dirname(f), { recursive: true }); const had = lines(f); let prev = had.length ? seal(had[had.length - 1]).slice(0, 24) : first, n = had.length;
  return { put(o) { const t = JSON.stringify({ n: ++n, t: Date.now(), ...o, after: prev }); prev = seal(t).slice(0, 24); fs.appendFileSync(f, t + "\n"); return n; } };
}
function check(f) { let prev = first, i = 0; for (const l of lines(f)) { i++; if (JSON.parse(l).after !== prev) return { ok: false, line: i }; prev = seal(l).slice(0, 24); } return { ok: true, lines: i, last: prev }; }
module.exports = { open, read, check, seal, mask };
if (require.main === module) { const r = check(process.argv[2]); console.log(r.ok ? "whole: " + r.lines + " lines, the last seal is " + r.last : "line " + r.line + " doesn't follow from the one before it"); process.exit(r.ok ? 0 : 1); }
