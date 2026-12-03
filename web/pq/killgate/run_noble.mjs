// Verdicts of @noble/post-quantum's slh-dsa (the independent oracle) on every case.
// usage: node run_noble.mjs <oracle dir with node_modules> <cases.json> <out.json>
// A throw (noble throws on some malformed inputs, e.g. a context over 255 bytes) is recorded and counts as a reject.
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

const [oracleDir, casesPath, outPath] = process.argv.slice(2).map((p) => path.resolve(p));
const pkgDir = path.join(oracleDir, "node_modules", "@noble", "post-quantum");
const pkg = JSON.parse(fs.readFileSync(path.join(pkgDir, "package.json"), "utf8"));
const mod = await import(pathToFileURL(path.join(pkgDir, "slh-dsa.js")).href);
const IMPL = { "SLH-DSA-SHA2-128s": mod.slh_dsa_sha2_128s, "SLH-DSA-SHA2-128f": mod.slh_dsa_sha2_128f };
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
const verdicts = [], throws = [];
for (const c of doc.cases) {
  const f = apply(c), impl = IMPL[c.set];
  try {
    verdicts.push(c.mode === "pure" ? impl.verify(f.sig, f.msg, f.pk, { context: f.ctx }) : impl.internal.verify(f.sig, f.msg, f.pk));
  } catch (e) {
    verdicts.push(false);
    throws.push({ id: c.id, why: c.why, error: String(e && e.message) });
  }
}
fs.writeFileSync(outPath, JSON.stringify({ runner: "@noble/post-quantum " + pkg.version, node: process.version, verdicts, throws }));
console.log(JSON.stringify({ runner: "@noble/post-quantum " + pkg.version, cases: verdicts.length, accepted: verdicts.filter((v) => v === true).length, throws: throws.length }));
