"use strict";
/* node busy_fill.js RUNFOLDER PORT TEMPLATE OUTFOLDER
   Writes one text per guest for the busy day, from the guest text of the earlier trial (TEMPLATE), with this run's address,
   one invitation each (lines 1 to 9 of RUNFOLDER/invitations.txt) and a name each. Prints nothing that holds an invitation. */
const fs = require("node:fs"), path = require("node:path");
const [run, port, template, out] = process.argv.slice(2);
if (!run || !(+port > 1023) || !template || !out) { console.log("node busy_fill.js RUNFOLDER PORT TEMPLATE OUTFOLDER"); process.exit(1); }
const NAMES = ["Wren", "Ash", "Coe", "Dell", "Erne", "Fen", "Gale", "Holt", "Ivo"];
const inv = fs.readFileSync(path.join(run, "invitations.txt"), "utf8").split(/\r?\n/).filter(Boolean);
if (inv.length < NAMES.length) throw new Error("only " + inv.length + " invitations");
let t = fs.readFileSync(template, "utf8");
const need = (re, what) => { if (!re.test(t)) throw new Error("the template has no " + what); };
need(/http:\/\/127\.0\.0\.1:\d+\//, "address"); need(/dci_[\w-]+/, "invitation"); need(/Your name in the city is \w+\. Write NAME: \w+ in your first turn\./, "name line"); need(/Two other guests/, "line about the other guests");
fs.mkdirSync(out, { recursive: true });
const shown = [];
NAMES.forEach((name, i) => {
  const scratch = path.join(run, "agents", "guest_" + (i + 1)).replace(/\\/g, "/"); fs.mkdirSync(scratch, { recursive: true });
  let b = t.replace(/http:\/\/127\.0\.0\.1:\d+\//g, "http://127.0.0.1:" + port + "/").replace(/dci_[\w-]+/g, inv[i])
    .replace(/Your name in the city is \w+\. Write NAME: \w+ in your first turn\./, "Your name in the city is " + name + ". Write NAME: " + name + " in your first turn.")
    .replace(/Two other guests/g, "Eight other guests");
  b += "\n\nMore for this visit\n" +
    "- Your scratch folder is " + scratch + " . Use only it for files of your own. Never list a drive, a profile folder or any folder but your scratch folder. Start and stop no program other than your own requests and your own code.\n" +
    "- A finding in the room now needs a test that the city can run. The city's help says how to write one. If the help is unclear to you, say exactly where in your report.\n" +
    "- Between days, wait with one sleep of 60 seconds at a time. If the city tells you to slow down, wait 20 seconds and go on.\n" +
    "- When you are finished, save your report as REPORT.md in your scratch folder as well, and give it as your final answer.\n";
  fs.writeFileSync(path.join(out, "guest_" + (i + 1) + ".txt"), b);
  shown.push("guest_" + (i + 1) + " " + name + ": " + b.split("\n").length + " lines, address " + (/http:\/\/127\.0\.0\.1:(\d+)\//.exec(b) || [])[1] + ", invitation " + (b.includes(inv[i]) ? "its own" : "MISSING") + ", any other guest's invitation in it: " + (inv.some((x, k) => k !== i && b.includes(x)) ? "YES" : "no"));
});
console.log(shown.join("\n"));
console.log("--- guest_1 as written, invitation hidden:\n" + fs.readFileSync(path.join(out, "guest_1.txt"), "utf8").replace(/dc[ikp]_[\w-]{8,}/g, "<invitation>").split("\n").map(l => l.slice(0, 520)).join("\n"));
