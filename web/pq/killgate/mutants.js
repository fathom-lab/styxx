// Calibration: does the gate catch planted faults? Each mutant is the verifier with one edit; it is run on every case
// and counted as caught when at least one verdict differs from the expectation.
// usage: node mutants.js <cases.json> <slhdsa_verify.js> <out dir>
"use strict";
const fs = require("fs"), path = require("path");
const [casesPath, srcPath, outDir] = process.argv.slice(2).map((p) => path.resolve(p));
const src = fs.readFileSync(srcPath, "utf8");
const MUTANTS = [
  ["MGF1 counter stuck at 0 (only bytes 32.. of H_msg change: 128f only)", "new Uint8Array([0, 0, 0, ctr])", "new Uint8Array([0, 0, 0, 0])"],
  ["top bit of the tree index dropped", "0xffffffff >>> (64 - (p.h - p.hp))", "0xffffffff >>> (65 - (p.h - p.hp))"],
  ["WOTS checksum not shifted", "csum <<= 4;", "csum <<= 0;"],
  ["key pair address lost in the WOTS public-key address", "    pkAdrs.set(adrs.subarray(10, 14), 10);", "    // removed"],
  ["last root byte not compared", "for (let i = 0; i < n; i++) diff |=", "for (let i = 0; i < n - 1; i++) diff |="],
  ["context length check removed", "ctx.length > 255) return false;", "ctx.length > 256) return false;"],
  ["hypertree stops one layer short", "for (let j = 0; j < p.d; j++) {", "for (let j = 0; j < p.d - 1; j++) {"],
];
const doc = JSON.parse(fs.readFileSync(casesPath, "utf8"));
const B = {};
for (const [id, hex] of Object.entries(doc.blobs)) B[id] = Uint8Array.from(Buffer.from(hex, "hex"));
function apply(c) {
  const f = { msg: B[c.msg], ctx: B[c.ctx], sig: B[c.sig], pk: B[c.pk] };
  if (c.op) {
    const [kind, field] = c.op, s = f[field];
    if (kind === "flip") { const x = s.slice(); x[c.op[2]] ^= 1 << c.op[3]; f[field] = x; }
    else if (kind === "trunc") f[field] = s.slice(0, s.length - 1);
    else if (kind === "ext") { const x = new Uint8Array(s.length + 1); x.set(s); f[field] = x; }
  }
  return f;
}
fs.mkdirSync(outDir, { recursive: true });
const results = [];
for (const [name, from, to] of MUTANTS) {
  if (src.split(from).length !== 2) throw new Error("mutant does not apply exactly once: " + name);
  const file = path.join(outDir, "mutant_" + results.length + ".js");
  fs.writeFileSync(file, src.replace(from, to));
  const M = require(file);
  let wrong = 0, wrongAccept = 0;
  const groups = {};
  for (const c of doc.cases) {
    const f = apply(c);
    const v = c.mode === "pure" ? M.verify(f.msg, f.sig, f.pk, f.ctx, c.set) : M.verifyInternal(f.msg, f.sig, f.pk, c.set);
    if (v !== c.expect) { wrong++; if (v === true) wrongAccept++; groups[c.group + " " + c.set.slice(-4)] = (groups[c.group + " " + c.set.slice(-4)] || 0) + 1; }
  }
  results.push({ mutant: name, caught: wrong > 0, wrong_verdicts: wrong, of_which_false_accepts: wrongAccept, by_group: groups });
  console.log(JSON.stringify(results[results.length - 1]));
}
fs.writeFileSync(path.join(outDir, "mutants.json"), JSON.stringify(results, null, 1));
