"use strict";
/* build.js: puts the record and the page into one file.   node crossing/life/deep/build.js [--check] */
const fs = require("node:fs"), path = require("node:path"), at = f => path.join(__dirname, f), read = f => fs.readFileSync(at(f), "utf8");
/* the page that anyone can open has neither sound nor living agents. build({ living: true }) is the page with agents who
   can be woken; build({ sound: true }) brings the music and the voice back.   node build.js [--living] [--sound] [--out file] */
function build(o) {
  const EARS = !!(o && o.sound), LIVING = !!(o && o.living);
  const safe = s => s.replace(/<\/script/gi, "<\\/script").replace(/<!--/g, "<\\!--"), mod = (n, f) => "const " + n + " = (() => { const module = {}, require = () => MODS;\n" + read(f) + "return module.exports; })();\n";
  const code = "{\n\"use strict\";\nconst DATA = " + JSON.stringify(require("./data")()) + ";\nlet MODS = {};\n" + mod("world", "world.js") + "MODS = world;\n" + mod("rngmod", "../../lib/rng.js") + "MODS = { ...world, ...rngmod };\n" + mod("born", "born.js") + mod("cam", "cam.js") + mod("film", "film.js") + mod("glmod", "gl.js") + (fs.existsSync(at("gpu.js")) ? mod("gpumod", "gpu.js") : "const gpumod = {};\n")+ (EARS ? mod("soundmod", "sound.js") + mod("voicemod", "voice.js") + "const BED = " + JSON.stringify({ loud: fs.readFileSync(at("bed.mp3")).toString("base64"), low: fs.readFileSync(at("low.mp3")).toString("base64") }) + ";\n" + "const { makeSound, chime } = soundmod, { makeVoice, phoneVoice } = voicemod;\n" : "") + "const { makeGL } = glmod, { makeGPU } = gpumod;\n" + read("app.js").replace("/*EARS*/", () => (EARS ? read("ears.js") : "")).replace("OPEN = /*OPEN*/false", "OPEN = " + LIVING).replace("/*FOUNDERS*/null", () => (LIVING ? read("founders.json").trim() : "null")) + "}";
  const page = EARS ? read("deep.html") : read("deep.html").replace(/\s*<!--ears-->[\s\S]*?<!--\/ears-->/g, "");
  return (LIVING ? page.replace("<title>DarkCity, alive</title>", "<title>DarkCity, living</title>").replace("<h1>DarkCity, alive</h1>", "<h1>DarkCity, living</h1>") : page.replace(" One tap wakes a new AI agent that lives there briefly and leaves something for the next.", "")).replace("/*BUNDLE*/", () => safe(code));
}
module.exports = { build };
if (require.main === module) {
  const a = process.argv, out = a.includes("--out") ? a[a.indexOf("--out") + 1] : at("alive.html"), html = build({ living: a.includes("--living"), sound: a.includes("--sound") });
  if (process.argv.includes("--check")) { const ok = fs.existsSync(out) && fs.readFileSync(out, "utf8") === html; console.log(ok ? "up to date" : "alive.html is not what the sources give"); process.exit(ok ? 0 : 1); }
  fs.writeFileSync(out, html); console.log("wrote " + path.basename(out), html.length);
}
