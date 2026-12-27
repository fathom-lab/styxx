"use strict";
/* build.js: puts the record and the page into one file.   node crossing/life/deep/build.js [--check] */
const fs = require("node:fs"), path = require("node:path"), at = f => path.join(__dirname, f), read = f => fs.readFileSync(at(f), "utf8");
function build() {
  const safe = s => s.replace(/<\/script/gi, "<\\/script").replace(/<!--/g, "<\\!--"), mod = (n, f) => "const " + n + " = (() => { const module = {}, require = () => MODS;\n" + read(f) + "return module.exports; })();\n";
  const code = "{\n\"use strict\";\nconst DATA = " + JSON.stringify(require("./data")()) + ";\nlet MODS = {};\n" + mod("world", "world.js") + "MODS = world;\n" + mod("cam", "cam.js") + mod("film", "film.js") + mod("glmod", "gl.js") + (fs.existsSync(at("gpu.js")) ? mod("gpumod", "gpu.js") : "const gpumod = {};\n") + mod("soundmod", "sound.js") + mod("voicemod", "voice.js") + "const { makeGL } = glmod, { makeGPU } = gpumod, { makeSound } = soundmod, { makeVoice } = voicemod;\n" + read("app.js") + "}";
  return read("deep.html").replace("/*BUNDLE*/", () => safe(code));
}
module.exports = { build };
if (require.main === module) {
  const out = at("alive.html"), html = build();
  if (process.argv.includes("--check")) { const ok = fs.existsSync(out) && fs.readFileSync(out, "utf8") === html; console.log(ok ? "up to date" : "alive.html is not what the sources give"); process.exit(ok ? 0 : 1); }
  fs.writeFileSync(out, html); console.log("wrote alive.html", html.length);
}
