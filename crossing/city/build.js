"use strict";
/* build.js: puts the city, its rules and the page into one file.   node crossing/city/build.js [--out file] [--check] */
const fs = require("node:fs"), path = require("node:path"), at = f => path.join(__dirname, f), read = f => fs.readFileSync(at(f), "utf8");
function build() {
  const safe = s => s.replace(/<\/script/gi, "<\\/script").replace(/<!--/g, "<\\!--"), mod = (n, f, uses) => "const " + n + " = (() => { const module = {}, require = k => (" + (uses || "({})") + ");\n" + read(f) + "return module.exports; })();\n";
  const code = "{\n\"use strict\";\nconst DATA = " + JSON.stringify(require("../life/deep/data")()) + ";\nconst BUILT = " + (fs.existsSync(at("city.json")) ? read("city.json").trim() : "null") + ";\n" + mod("rngmod", "../lib/rng.js") + mod("rules", "rules.js", "rngmod") + mod("world", "../life/deep/world.js") + mod("plan", "plan.js", "/world/.test(k) ? world : rules") + mod("cam", "../life/deep/cam.js") + mod("glmod", "../life/deep/gl.js") + mod("gpumod", "../life/deep/gpu.js") + "const { makeGL } = glmod, { makeGPU } = gpumod;\n" + read("app.js") + "}";
  return read("page.html").replace("/*BUNDLE*/", () => safe(code));
}
module.exports = { build };
if (require.main === module) { const a = process.argv, out = a.includes("--out") ? a[a.indexOf("--out") + 1] : at("darkcity.html"), html = build(); if (a.includes("--check")) { const ok = fs.existsSync(out) && fs.readFileSync(out, "utf8") === html; console.log(ok ? "up to date" : "darkcity.html is not what the sources give"); process.exit(ok ? 0 : 1); } fs.writeFileSync(out, html); console.log("wrote " + path.basename(out), html.length); }
