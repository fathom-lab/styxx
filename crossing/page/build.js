"use strict";
/* build.js: puts the street, the page and its data into one html file, as written, nothing squeezed.

     node crossing/page/build.js           writes crossing/page/crossing.html
     node crossing/page/build.js --check   says whether the committed file is what the sources give */
const fs = require("node:fs"), path = require("node:path");
const root = path.join(__dirname, "..");
const read = f => fs.readFileSync(path.join(root, f), "utf8");
const MODULES = ["vendor/styxx-ledger/jcs.js", "vendor/styxx-ledger/day.js", "vendor/styxx-ledger/chain.js", "vendor/styxx-ledger/verify.js",
  "lib/rng.js", "lib/read.js", "lib/jobs.js", "lib/recorder.js", "lib/judge.js", "lib/agents.js", "lib/darkcity_rule.js", "lib/street.js", "bench.js", "page/sha256.js", "page/scene.js", "page/app.js"];

function build() {
  const rounds = fs.readdirSync(path.join(root, "attacks")).filter(f => /^round\d+\.json$/.test(f)).sort().map(f => {
    const r = JSON.parse(read("attacks/" + f));
    return { findings: r.findings.map(({ why, likelihood, ...x }) => x) };
  });
  const data = { rounds, listening: JSON.parse(read("data/listening.json")) };
  const body = "{\n\"use strict\";\nconst __m = {}, __c = {};\n" +
    "const __r = name => { const k = name === \"node:crypto\" ? \"sha256\" : name.split(\"/\").pop().replace(/\\.js$/, \"\"); if (!__c[k]) { const m = __c[k] = { exports: {} }; __m[k](m, m.exports, __r, __b); } return __c[k].exports; };\n" +
    "const __b = { from: s => new TextEncoder().encode(s) };\n" +
    MODULES.map(f => "// " + "-".repeat(20) + " crossing/" + f + "\n__m[" + JSON.stringify(path.basename(f, ".js")) + "] = (module, exports, require, Buffer) => {\n" + read(f) + "};\n").join("") +
    "__m[\"page-data\"] = module => { module.exports = " + JSON.stringify(data) + "; };\n__r(\"app\");\n}";
  const safe = body.replace(/<\/script/gi, "<\\/script").replace(/<!--/g, "<\\!--");
  const page = read("page/street.html");
  if (!page.includes("/*BUNDLE*/")) throw new Error("no place for the code in street.html");
  return page.replace("/*BUNDLE*/", () => safe);
}
module.exports = { build };
if (require.main === module) {
  const out = path.join(__dirname, "crossing.html"), html = build();
  if (process.argv.includes("--check")) { const ok = fs.existsSync(out) && fs.readFileSync(out, "utf8") === html; console.log(ok ? "up to date" : "crossing.html is not what the sources give: run node crossing/page/build.js"); process.exit(ok ? 0 : 1); }
  fs.writeFileSync(out, html); console.log("wrote", path.relative(process.cwd(), out), html.length, "characters");
}
