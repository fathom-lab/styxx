// Build the kill-gate case file: every SLH-DSA-SHA2-128s/128f ACVP sigVer and sigGen vector, one-bit flips of each
// sigGen signature's parts, the fresh Python signatures with the same flips, and malformed inputs.
// usage: node make_cases.js <acvp dir> <fresh_sigs.json> <out cases.json>
// Each case: {id, group, set, mode: "pure"|"internal", msg, ctx, sig, pk (blob ids), op, expect, why}
//   op: null | ["flip", field, byte, bit] | ["trunc", field] | ["ext", field]   (field: msg|ctx|sig|pk)
// Every runner applies op the same way; preHash M' (FIPS 205 Algorithm 23/25) is built here, once.
"use strict";
const fs = require("fs"), path = require("path"), crypto = require("crypto");
const [acvpDir, freshPath, outPath] = process.argv.slice(2).map((p) => path.resolve(p));
const SETS = { "SLH-DSA-SHA2-128s": { n: 16, k: 14, a: 12, d: 7, hp: 9 }, "SLH-DSA-SHA2-128f": { n: 16, k: 33, a: 6, d: 22, hp: 3 } };
for (const s of Object.values(SETS)) { s.forsEnd = (1 + s.k * (1 + s.a)) * s.n; s.xl = (35 + s.hp) * s.n; }

const blobs = {}, cases = [];
function blob(bytes) {
  const b = Buffer.from(bytes), id = crypto.createHash("sha256").update(b).digest("hex").slice(0, 24);
  blobs[id] = b.toString("hex");
  return id;
}
let seed = 0x5eed2026;                                   // mulberry32: the flipped positions are reproducible
function rnd() { seed = (seed + 0x6d2b79f5) | 0; let t = seed; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }
const pick = (lo, hi) => lo + Math.floor(rnd() * (hi - lo));   // [lo, hi)

const PH = {   // FIPS 205 Algorithm 23: last OID byte under 2.16.840.1.101.3.4.2 and PH(M)
  "SHA2-256": [1, (m) => crypto.createHash("sha256").update(m).digest()],
  "SHA2-384": [2, (m) => crypto.createHash("sha384").update(m).digest()],
  "SHA2-512": [3, (m) => crypto.createHash("sha512").update(m).digest()],
  "SHA2-224": [4, (m) => crypto.createHash("sha224").update(m).digest()],
  "SHA2-512/224": [5, (m) => crypto.createHash("sha512-224").update(m).digest()],
  "SHA2-512/256": [6, (m) => crypto.createHash("sha512-256").update(m).digest()],
  "SHA3-224": [7, (m) => crypto.createHash("sha3-224").update(m).digest()],
  "SHA3-256": [8, (m) => crypto.createHash("sha3-256").update(m).digest()],
  "SHA3-384": [9, (m) => crypto.createHash("sha3-384").update(m).digest()],
  "SHA3-512": [10, (m) => crypto.createHash("sha3-512").update(m).digest()],
  "SHAKE-128": [11, (m) => crypto.createHash("shake128", { outputLength: 32 }).update(m).digest()],
  "SHAKE-256": [12, (m) => crypto.createHash("shake256", { outputLength: 64 }).update(m).digest()],
};
function prehashM(m, ctx, alg) {
  if (!PH[alg]) throw new Error("unknown hashAlg " + alg);
  const [last, f] = PH[alg];
  return Buffer.concat([Buffer.from([1, ctx.length]), ctx, Buffer.from([6, 9, 0x60, 0x86, 0x48, 1, 0x65, 3, 4, 2, last]), f(m)]);
}
const H = (s) => Buffer.from(s || "", "hex");
function add(c) { c.id = cases.length; cases.push(c); }

// The flips of one valid signature: R, FORS, each hypertree layer, the message, the context, PK.seed, PK.root.
// For preHash the message and context flips are made in the raw message and context, then M' is rebuilt.
function mutations(base, set, raw) {
  const s = SETS[set], n = s.n, sigParts = [["R", 0, n], ["FORS", n, s.forsEnd]];
  for (let j = 0; j < s.d; j++) sigParts.push(["HT" + j, s.forsEnd + j * s.xl, s.forsEnd + (j + 1) * s.xl]);
  for (const [part, lo, hi] of sigParts) add({ ...base, op: ["flip", "sig", pick(lo, hi), pick(0, 8)], expect: false, why: "flip " + part });
  add({ ...base, op: ["flip", "pk", pick(0, n), pick(0, 8)], expect: false, why: "flip PK.seed" });
  add({ ...base, op: ["flip", "pk", pick(n, 2 * n), pick(0, 8)], expect: false, why: "flip PK.root" });
  if (raw) {                                             // preHash: M' rebuilt from a flipped raw message / context
    for (const field of ["msg", "ctx"]) {
      const src = Buffer.from(raw[field]);
      if (!src.length) { add({ ...base, skip: true, why: "flip " + field + " (empty, none made)" }); continue; }
      src[pick(0, src.length)] ^= 1 << pick(0, 8);
      const m = field === "msg" ? prehashM(src, raw.ctx, raw.alg) : prehashM(raw.msg, src, raw.alg);
      add({ ...base, msg: blob(m), op: null, expect: false, why: "flip " + field + " (preHash, M' rebuilt)" });
    }
    return;
  }
  for (const field of base.mode === "pure" ? ["msg", "ctx"] : ["msg"]) {
    const len = Buffer.from(blobs[base[field]], "hex").length;
    if (!len) { add({ ...base, skip: true, why: "flip " + field + " (empty, none made)" }); continue; }
    add({ ...base, op: ["flip", field, pick(0, len), pick(0, 8)], expect: false, why: "flip " + field });
  }
}

const EMPTY = blob(Buffer.alloc(0));
function load(kind) {
  const p = JSON.parse(fs.readFileSync(path.join(acvpDir, kind + "_prompt.json")));
  const e = JSON.parse(fs.readFileSync(path.join(acvpDir, kind + "_expectedResults.json")));
  const exp = new Map();
  for (const g of e.testGroups) for (const t of g.tests) exp.set(t.tcId, t);
  return [p.testGroups.filter((g) => SETS[g.parameterSet]), exp];
}

// (a) sigVer: pure through the external interface, preHash through the internal one on our own M', internal as is.
{
  const [groups, exp] = load("sigVer");
  for (const g of groups) for (const t of g.tests) {
    const want = exp.get(t.tcId).testPassed, m = H(t.message), ctx = H(t.context);
    const base = { group: "acvp-sigVer", set: g.parameterSet, tcId: t.tcId, sig: blob(H(t.signature)), pk: blob(H(t.pk)), op: null };
    const tag = g.signatureInterface === "internal" ? "internal" : g.preHash;
    if (tag === "internal") add({ ...base, iface: "internal", mode: "internal", msg: blob(m), ctx: EMPTY, expect: want, why: "acvp" });
    else if (tag === "pure") add({ ...base, iface: "external-pure", mode: "pure", msg: blob(m), ctx: blob(ctx), expect: want, why: "acvp" });
    else {
      add({ ...base, iface: "external-preHash", mode: "internal", msg: blob(prehashM(m, ctx, t.hashAlg)), ctx: EMPTY, expect: want, why: "acvp, M' built here (" + t.hashAlg + ")" });
      if (want) add({ ...base, group: "domain-separation", iface: "external-preHash", mode: "pure", msg: blob(m), ctx: blob(ctx), expect: false, why: "a valid HashSLH-DSA signature under the pure verify" });
    }
  }
}

// (b) sigGen: each expected signature must verify under PK = sk[2n:], and fail after each flip.
{
  const [groups, exp] = load("sigGen");
  for (const g of groups) for (const t of g.tests) {
    const set = g.parameterSet, n = SETS[set].n, m = H(t.message), ctx = H(t.context);
    const base = { group: "acvp-sigGen", set, tcId: t.tcId, sig: blob(H(exp.get(t.tcId).signature)), pk: blob(H(t.sk).subarray(2 * n, 4 * n)), op: null };
    const tag = g.signatureInterface === "internal" ? "internal" : g.preHash;
    if (tag === "internal") {
      const c = { ...base, iface: "internal", mode: "internal", msg: blob(m), ctx: EMPTY };
      add({ ...c, expect: true, why: "acvp expected signature" }); mutations(c, set, null);
    } else if (tag === "pure") {
      const c = { ...base, iface: "external-pure", mode: "pure", msg: blob(m), ctx: blob(ctx) };
      add({ ...c, expect: true, why: "acvp expected signature" }); mutations(c, set, null);
    } else {
      const c = { ...base, iface: "external-preHash", mode: "internal", msg: blob(prehashM(m, ctx, t.hashAlg)), ctx: EMPTY };
      add({ ...c, expect: true, why: "acvp expected signature, M' built here (" + t.hashAlg + ")" });
      mutations(c, set, { msg: m, ctx, alg: t.hashAlg });
      add({ ...base, group: "domain-separation", iface: "external-preHash", mode: "pure", msg: blob(m), ctx: blob(ctx), expect: false, why: "a valid HashSLH-DSA signature under the pure verify" });
    }
  }
}

// (c) fresh signatures from styxx/slhdsa.py (throwaway keys), their flips, and malformed inputs.
{
  const fresh = JSON.parse(fs.readFileSync(freshPath)).signatures;
  const seen = {};
  for (const [i, f] of fresh.entries()) {
    const c = { group: "fresh", set: f.parameterSet, fresh: i, iface: "external-pure", mode: "pure", msg: blob(H(f.message)), ctx: blob(H(f.context)), sig: blob(H(f.signature)), pk: blob(H(f.pk)), op: null };
    add({ ...c, expect: true, why: "fresh python signature" });
    mutations(c, f.parameterSet, null);
    const fm = H(f.message);
    if (!f.context.length && fm.length >= 256) {         // without the 255-byte check, len(ctx) = 256 wraps to 0 and
      add({ ...c, group: "malformed", msg: blob(fm.subarray(256)), ctx: blob(fm.subarray(0, 256)), expect: false,
        why: "context of 256 bytes aliasing an empty-context signature" });   // M' would equal the signed M'
    }
    seen[f.parameterSet] = (seen[f.parameterSet] || 0) + 1;
    if (seen[f.parameterSet] <= 3) {                     // malformed: lengths, an over-long context, the other set's name
      const m = { ...c, group: "malformed", expect: false };
      add({ ...m, op: ["trunc", "sig"], why: "signature one byte short" });
      add({ ...m, op: ["ext", "sig"], why: "signature one byte long" });
      add({ ...m, op: ["trunc", "pk"], why: "public key one byte short" });
      add({ ...m, op: ["ext", "pk"], why: "public key one byte long" });
      add({ ...m, sig: EMPTY, why: "empty signature" });
      add({ ...m, ctx: blob(Uint8Array.from({ length: 256 }, () => pick(0, 256))), why: "context of 256 bytes" });
      const other = f.parameterSet.endsWith("128s") ? "SLH-DSA-SHA2-128f" : "SLH-DSA-SHA2-128s";
      add({ ...m, set: other, why: "verified under the other parameter set" });
    }
  }
}

const doc = { built_by: "make_cases.js", cases: cases.filter((c) => !c.skip), skipped: cases.filter((c) => c.skip).map((c) => ({ group: c.group, set: c.set, tcId: c.tcId, fresh: c.fresh, why: c.why })), blobs };
doc.cases.forEach((c, i) => { c.id = i; });
const data = JSON.stringify(doc);
fs.writeFileSync(outPath, data);
if (fs.readFileSync(outPath, "utf8") !== data) throw new Error("write check failed");
const count = {};
for (const c of doc.cases) { const k = c.group + " " + c.set.slice(-4) + " expect=" + c.expect; count[k] = (count[k] || 0) + 1; }
console.log(JSON.stringify({ cases: doc.cases.length, skipped: doc.skipped.length, blobs: Object.keys(blobs).length, bytes: data.length, count }, null, 1));
