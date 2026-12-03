// Verdicts of slhdsa_verify.js on every case. usage: node run_js.js <cases.json> <slhdsa_verify.js> <out.json>
"use strict";
const fs = require("fs"), path = require("path"), crypto = require("crypto");
const [casesPath, verifierPath, outPath] = process.argv.slice(2).map((p) => path.resolve(p));
const S = require(verifierPath);
const doc = JSON.parse(fs.readFileSync(casesPath, "utf8"));
const B = {};
for (const [id, hex] of Object.entries(doc.blobs)) B[id] = Uint8Array.from(Buffer.from(hex, "hex"));
function apply(c) {
  const f = { msg: B[c.msg], ctx: B[c.ctx], sig: B[c.sig], pk: B[c.pk] };
  if (c.op) {
    const [kind, field] = c.op, src = f[field];
    if (kind === "flip") { const x = src.slice(); x[c.op[2]] ^= 1 << c.op[3]; f[field] = x; }
    else if (kind === "trunc") f[field] = src.slice(0, src.length - 1);
    else if (kind === "ext") { const x = new Uint8Array(src.length + 1); x.set(src); f[field] = x; }
    else throw new Error("unknown op " + kind);
  }
  return f;
}
const verdicts = [], ms = [];
let threw = 0;
for (const c of doc.cases) {
  const f = apply(c);
  const t0 = process.hrtime.bigint();
  let v;
  try {
    v = c.mode === "pure" ? S.verify(f.msg, f.sig, f.pk, f.ctx, c.set) : S.verifyInternal(f.msg, f.sig, f.pk, c.set);
  } catch (e) { threw++; v = "threw: " + e.message; }
  ms.push(Number(process.hrtime.bigint() - t0) / 1e6);
  verdicts.push(v);
}
// a steady-state timing: one valid fresh signature per set, verified 50 times after 5 warm-up runs
const bench = {};
for (const set of ["SLH-DSA-SHA2-128s", "SLH-DSA-SHA2-128f"]) {
  const c = doc.cases.find((x) => x.group === "fresh" && x.set === set && x.op === null && x.expect === true);
  const f = apply(c), runs = [];
  for (let i = 0; i < 55; i++) {
    const t0 = process.hrtime.bigint();
    if (!S.verify(f.msg, f.sig, f.pk, f.ctx, set)) throw new Error("bench signature did not verify");
    if (i >= 5) runs.push(Number(process.hrtime.bigint() - t0) / 1e6);
  }
  runs.sort((a, b) => a - b);
  bench[set] = { runs: runs.length, median_ms: +runs[runs.length >> 1].toFixed(3), min_ms: +runs[0].toFixed(3), max_ms: +runs[runs.length - 1].toFixed(3) };
}
const out = { runner: "slhdsa_verify.js", node: process.version, verifier: verifierPath,
  verifier_sha256: crypto.createHash("sha256").update(fs.readFileSync(verifierPath)).digest("hex"),
  verifier_bytes: fs.statSync(verifierPath).size, threw, bench, verdicts, ms: ms.map((x) => +x.toFixed(3)) };
fs.writeFileSync(outPath, JSON.stringify(out));
console.log(JSON.stringify({ runner: out.runner, cases: verdicts.length, accepted: verdicts.filter((v) => v === true).length, threw, bench }));
