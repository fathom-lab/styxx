"use strict";
/* heads.js: the line to keep somewhere else, for every book under runs/.

     node heads.js            prints runs/HEADS.md as it should be now
     node heads.js --check    compares that with runs/HEADS.md, and says what differs

   A line is the house's anchor line, made from the last line of a book: quarters anchor DAY head ID seq N. A book that
   still opens with the rules in this folder is also audited against its line. Kept beside the book, a line shows
   nothing against whoever holds both files. Kept somewhere else (another machine, a printed page, a message), it
   shows a book that was written again, put back to an older day, or added to. */
const fs = require("fs"), path = require("path"), q = require("./rules"), chain = require("../../vendor/styxx-ledger/chain");
const runs = path.join(__dirname, "runs"), rows = [];
for (const name of fs.existsSync(runs) ? fs.readdirSync(runs).sort() : []) {
  const book = path.join(runs, name, "book.jsonl"); if (!fs.existsSync(book)) continue;
  const text = fs.readFileSync(book, "utf8"), L = text.split("\n").filter(Boolean).map(l => JSON.parse(l)), last = L[L.length - 1];
  const line = chain.anchorText(L[0].agent, last.day, last.entry_id, last.seq), hf = path.join(runs, name, "house.json"); let how = "there is no house.json beside it, so it was not opened";
  if (fs.existsSync(hf)) {
    try { const d = JSON.parse(fs.readFileSync(hf, "utf8")); if (!d.book) d.book = text; const H = q.load(d, { clock: () => last.timestamp }), a = q.audit(H, { head: line, last: true }); how = a.ok ? "opens with the rules in this folder, and audit passes with this line" : "opens with the rules in this folder, and audit says: " + a.problems[0]; }
    /* the reason is `load`'s own. An older version's house and a house changed by hand can fail the same check, so the page does not say which it is */
    catch (e) { how = "does not open with the rules in this folder. The reason given: " + String((e && e.message) || e).replace(/\s+/g, " ").replace(/\|/g, "/").slice(0, 200) + ". A house written by an older version of the rules and a house changed since can both fail so"; }
  }
  rows.push("| `runs/" + name + "` | " + (L.length - 1) + " | `" + line + "` | " + how + " |");
}
const page = ["# The line to keep for each book in this folder", "",
  "Made by `node heads.js` from the last line of each `book.jsonl`. `node heads.js --check` makes it again and compares.", "",
  "A line kept here, beside the books, shows nothing against whoever can change this folder: they can change this page",
  "too. It is worth something kept somewhere else. The commit that holds this page is one such place for anyone who",
  "has noted the commit's own number. To check a book against a line: open the house with `load`, then",
  "`audit(H, { head: LINE, last: true })`, as `heads.js` does.", "",
  "| book | lines | the line to keep | checked |", "|---|---|---|---|", ...rows, ""].join("\n");
if (process.argv.includes("--check")) { const at = path.join(runs, "HEADS.md"), has = fs.existsSync(at) ? fs.readFileSync(at, "utf8").replace(/\r\n/g, "\n") : null; if (has === page) console.log("runs/HEADS.md is what the books give now: " + rows.length + " books"); else { console.log(has === null ? "runs/HEADS.md is missing" : "runs/HEADS.md is not what the books give now"); process.exitCode = 1; } }
else process.stdout.write(page);
