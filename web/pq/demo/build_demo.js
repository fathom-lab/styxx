// Build the self-contained demo page. usage: node build_demo.js <template> <verifier.js> <sample.json> <receipt.json> <out.html>
"use strict";
const fs = require("fs"), crypto = require("crypto");
const [tpl, ver, samplePath, receiptPath, out] = process.argv.slice(2);
const src = fs.readFileSync(ver, "utf8"), sample = JSON.parse(fs.readFileSync(samplePath, "utf8"));
const r = JSON.parse(fs.readFileSync(receiptPath, "utf8"));
if (!r.gate.holds) throw new Error("the kill gate did not hold; no demo");
if (src.includes("</script")) throw new Error("verifier contains </script");
const frac = (x) => `${x.ok.toLocaleString("en")}/${x.n.toLocaleString("en")}`;
const sha = crypto.createHash("sha256").update(src.replace(/\r\n/g, "\n")).digest("hex");
if (sha !== r.inputs.verifier.sha256) throw new Error("the verifier changed since the gate ran");
const subs = {
  "{{BYTES}}": Buffer.byteLength(src).toLocaleString("en"), "{{SHA}}": sha, "{{GATE_UTC}}": r.run_utc.replace("T", " ").replace("Z", " utc"),
  "{{A}}": frac(r.a.check), "{{B_VALID}}": frac(r.b.valid_verify), "{{B_FLIPS}}": frac(r.b.flips_reject),
  "{{C}}": frac(r.c.all), "{{FRESH}}": String(r.c.fresh_signatures), "{{D}}": frac(r.d.all), "{{NOBLE}}": r.inputs.oracle.package.split(" ")[1],
  "/*VERIFIER*/": src, "/*SAMPLE*/": JSON.stringify({ message: sample.message, context: sample.context,
    sets: Object.fromEntries(Object.entries(sample.sets).map(([k, v]) => [k, { pk: v.pk, sig: v.sig }])) }),
};
let html = fs.readFileSync(tpl, "utf8");
for (const [k, v] of Object.entries(subs)) {
  if (!html.includes(k)) throw new Error("placeholder missing: " + k);
  html = html.split(k).join(v);
}
if (/\{\{[A-Z_]+\}\}/.test(html)) throw new Error("unfilled placeholder");
fs.writeFileSync(out, html);
if (fs.readFileSync(out, "utf8") !== html) throw new Error("write check failed");
console.log("wrote", out, Buffer.byteLength(html), "bytes; verifier", Buffer.byteLength(src), "bytes, sha256", sha);
