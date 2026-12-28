"use strict";
/* build.js: puts the recorded ledgers, the drawing and the page into one file.   node crossing/life/page/build.js [--check]
   Everything the page counts is counted here or in app.js from the ledgers in life/runs and runs/. */
const fs = require("node:fs"), path = require("node:path");
const { makeTongue, NAMES } = require("../tongue");
const root = path.join(__dirname, "../.."), read = f => fs.readFileSync(path.join(root, f), "utf8");
const rows = f => read(f).split("\n").filter(Boolean).slice(1).map(l => JSON.parse(l));
const { DISTRICTS } = require("../../lib/city");

function world(name) {
  const conf = JSON.parse(read("life/runs/" + name + ".settings.json")), T = makeTongue(conf.seed), order = T.order;
  return rows("life/runs/" + name + ".jsonl").filter(e => ["wake", "answer", "leave", "erase", "end", "say", "settle"].includes(e.kind)).map(e => {
    const o = { k: e.kind, life: e.life, gen: e.generation, seq: e.seq };
    if (e.kind === "wake") o.received = JSON.parse(e.received);
    if (e.kind === "answer") {
      const ws = e.heard.split(" "), turned = ws[0] === T.small, four = turned ? ws.slice(1) : ws, seat = turned ? order.slice().reverse() : order, word = s => four[seat.indexOf(s)];
      Object.assign(o, { n: e.n, heard: e.heard, said: e.said, right: e.right, sure: e.sure, rests: e.rests, thinking: e.thinking, held: e.right.map(word), broke: NAMES.filter(s => e.said[s] && !e.right.includes(s)).map(word) });
    }
    if (e.kind === "leave") Object.assign(o, { place: e.place, text: e.text });
    if (e.kind === "erase") o.place = e.place;
    if (e.kind === "end") o.words = e.last_words;
    if (e.kind === "say" || e.kind === "settle") Object.assign(o, { words: e.words, both: e.both });
    return o;
  });
}
const WHERE = { "The Meridian": [0, 0], "The Exchange": [-0.18, -0.38], "The Vault": [0.28, -0.65], "Neon Row": [0.58, -0.38], "Ghost Market": [-0.5, -0.58], "The Archive": [-0.72, -0.1], "Silicon Quarter": [-0.35, 0.5], "The Foundry": [0.65, 0.12], "Dead Channel": [0.82, 0.62], "The Flats": [-0.78, 0.38], "Axiom Park": [0.12, 0.32], "Carbon Row": [0.32, 0.52], "The Wire": [-0.6, 0.65], "The Undercroft": [0.78, -0.15] };
function gather() {
  const T = makeTongue(JSON.parse(read("life/runs/kept.settings.json")).seed), street = rows("runs/honest.jsonl"), paid = street.filter(e => e.kind === "crossing" && e.decision === "pay");
  const next = { tally: "The Exchange", price: "The Wire", load: "The Vault", find: "Neon Row" }, jobs = { tally: "counts crates", price: "prices the load", load: "loads the vans", seal: "seals the vans", find: "answers questions from a day's log", write: "writes the day up as a story" };
  return {
    words: NAMES.flatMap(s => Object.entries(T.words).filter(([, x]) => x.slot === s).map(([w, x]) => [w, x.means, s])), small: T.small,
    kept: world("kept"), bare: world("bare").filter(e => e.k === "answer").map(e => ({ life: e.life, right: e.right.length })), six: world("six"), split: world("split"),
    districts: DISTRICTS.map(d => { const n = paid.filter(e => e.job === d.job).length; return { name: d.name, x: WHERE[d.name][0], y: WHERE[d.name][1], open: !!d.job, does: d.job ? jobs[d.job] : d.plan, needs: d.needs, paid: n, to: next[d.job] ? [[next[d.job], n]] : [] }; }),
    stories: street.filter(e => e.kind === "crossing" && e.job === "write").map(e => ({ order: e.order, attempt: e.attempt, decision: e.decision, text: e.record.text }))
  };
}
function build() {
  const data = gather();
  const safe = s => s.replace(/<\/script/gi, "<\\/script").replace(/<!--/g, "<\\!--");
  const code = "{\n\"use strict\";\nconst DATA = " + JSON.stringify(data) + ";\nconst myco = (() => { const module = {};\n" + read("life/page/myco.js") + "return module.exports; })();\n" + read("life/page/app.js") + "}";
  return read("life/page/city.html").replace("/*BUNDLE*/", () => safe(code));
}
module.exports = { build, gather, world };
if (require.main === module) {
  const out = path.join(__dirname, "mycelium.html"), html = build();
  if (process.argv.includes("--check")) { const ok = fs.existsSync(out) && fs.readFileSync(out, "utf8") === html; console.log(ok ? "up to date" : "mycelium.html is not what the sources give"); process.exit(ok ? 0 : 1); }
  fs.writeFileSync(out, html); console.log("wrote mycelium.html", html.length);
}
