// Tests of slhdsa_verify.js that need nothing but node and the repo.
//
//   node web/pq/test_slhdsa_verify.js                 the committed ACVP subset, one-bit flips, malformed input,
//                                                     SHA-256 against node:crypto, and the file loaded as a bare
//                                                     browser-style global (no require, no Buffer); exit 1 on a failure
//   node web/pq/test_slhdsa_verify.js --cases FILE    verdicts for {"cases": [{set, mode, msg, ctx, sig, pk}]} (hex),
//                                                     printed as a JSON array (tests/test_port_slhdsa_verify.py
//                                                     compares them with styxx/slhdsa.py)
"use strict";
const fs = require("fs"), path = require("path"), crypto = require("crypto"), vm = require("vm");
const HERE = __dirname, SRC = path.join(HERE, "slhdsa_verify.js");
const S = require(SRC);
const H = (s) => Uint8Array.from(Buffer.from(s || "", "hex"));
const N = 16, SETS = { "SLH-DSA-SHA2-128s": { k: 14, a: 12, d: 7, hp: 9 }, "SLH-DSA-SHA2-128f": { k: 33, a: 6, d: 22, hp: 3 } };

if (process.argv[2] === "--cases") {
  const doc = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
  const out = doc.cases.map((c) => c.mode === "pure"
    ? S.verify(H(c.msg), H(c.sig), H(c.pk), H(c.ctx), c.set)
    : S.verifyInternal(H(c.msg), H(c.sig), H(c.pk), c.set));
  process.stdout.write(JSON.stringify(out) + "\n");
  process.exit(0);
}

const fails = [], counts = {};
function check(ok, label) { counts[label.split(":")[0]] = (counts[label.split(":")[0]] || 0) + 1; if (!ok) fails.push(label); }
function flip(b, i, bit) { const x = b.slice(); x[i] ^= 1 << bit; return x; }
function noThrow(f) { try { return f(); } catch (e) { return "threw " + e.message; } }

// SHA-256 against node:crypto, across the one- and two-block padding boundaries and a long input
for (const len of [...Array(130).keys(), 1000, 100003]) {
  const m = crypto.createHash("sha512").update("len" + len).digest();
  const msg = Buffer.alloc(len).map((_, i) => m[i % 64] ^ (i >>> 6));
  check(Buffer.from(S.sha256(msg)).equals(crypto.createHash("sha256").update(msg).digest()), "sha256: length " + len);
}

const fx = JSON.parse(fs.readFileSync(path.join(HERE, "..", "..", "tests", "fixtures", "slhdsa_acvp_subset.json"), "utf8")).tests;
const verifyAs = (iface, m, sig, pk, ctx, set) => iface === "internal" ? S.verifyInternal(m, sig, pk, set) : S.verify(m, sig, pk, ctx, set);

for (const t of fx.sigVer) {
  const got = noThrow(() => verifyAs(t.signatureInterface, H(t.message), H(t.signature), H(t.pk), H(t.context), t.parameterSet));
  check(got === t.testPassed, `sigVer: ${t.parameterSet} ${t.signatureInterface} tc${t.tcId} (${t.reason}) want ${t.testPassed} got ${got}`);
}

for (const t of fx.sigGen) {
  const set = t.parameterSet, p = SETS[set], iface = t.signatureInterface;
  const sig = H(t.signature), pk = H(t.sk).subarray(2 * N), m = H(t.message), ctx = H(t.context);
  const label = `${set} ${iface} tc${t.tcId}`;
  check(verifyAs(iface, m, sig, pk, ctx, set) === true, `sigGen: ${label} expected signature verifies`);
  const forsEnd = (1 + p.k * (1 + p.a)) * N, xl = (35 + p.hp) * N;
  const parts = [["R", 0], ["FORS", N + 7]];
  for (let j = 0; j < p.d; j++) parts.push(["HT" + j, forsEnd + j * xl + ((j * 37) % xl)]);
  for (const [name, i] of parts) check(verifyAs(iface, m, flip(sig, i, i % 8), pk, ctx, set) === false, `flip: ${label} ${name}`);
  check(verifyAs(iface, flip(m, m.length - 1, 3), sig, pk, ctx, set) === false, `flip: ${label} message`);
  if (iface !== "internal" && ctx.length) check(S.verify(m, sig, pk, flip(ctx, 0, 0), set) === false, `flip: ${label} context`);
  check(verifyAs(iface, m, sig, flip(pk, 3, 5), ctx, set) === false, `flip: ${label} PK.seed`);
  check(verifyAs(iface, m, sig, flip(pk, N + 9, 2), ctx, set) === false, `flip: ${label} PK.root`);
}

// malformed input: false, never an exception
{
  const t = fx.sigGen.find((x) => x.signatureInterface === "external" && x.parameterSet.endsWith("128f"));
  const set = t.parameterSet, sig = H(t.signature), pk = H(t.sk).subarray(2 * N), m = H(t.message), ctx = H(t.context);
  const bad = {
    "signature one byte short": () => S.verify(m, sig.subarray(1), pk, ctx, set),
    "signature one byte long": () => S.verify(m, Uint8Array.from([...sig, 0]), pk, ctx, set),
    "empty signature": () => S.verify(m, new Uint8Array(0), pk, ctx, set),
    "public key one byte short": () => S.verify(m, sig, pk.subarray(1), ctx, set),
    "context of 256 bytes": () => S.verify(m, sig, pk, new Uint8Array(256), set),
    "the other parameter set": () => S.verify(m, sig, pk, ctx, "SLH-DSA-SHA2-128s"),
    "an unknown parameter set": () => S.verify(m, sig, pk, ctx, "SLH-DSA-SHAKE-128f"),
    "a parameter set named by an inherited key": () => S.verify(m, sig, pk, ctx, "toString"),
    "message as a string": () => S.verify("hello", sig, pk, ctx, set),
    "signature as a plain array": () => S.verify(m, Array.from(sig), pk, ctx, set),
    "signature as an ArrayBuffer": () => S.verify(m, sig.slice().buffer, pk, ctx, set),
    "public key as hex": () => S.verify(m, sig, t.sk.slice(4 * N), ctx, set),
    "context as a string": () => S.verify(m, sig, pk, "ctx", set),
    "nothing at all": () => S.verify(),
    "null everywhere": () => S.verifyInternal(null, null, null, null),
  };
  for (const [what, f] of Object.entries(bad)) { const got = noThrow(f); check(got === false, `malformed: ${what} got ${got}`); }
  check(S.verify(m, sig, pk, ctx, set) === true, "malformed: the unmodified control still verifies");
}

// inputs built to trip it (the review of 2026-12-03 made each of these throw or mislead the earlier version):
// false and no exception; real bytes in other containers (a view, another realm, a Buffer, shared memory) verify
{
  const t = fx.sigGen.find((x) => x.signatureInterface === "external" && x.parameterSet.endsWith("128s"));
  const set = t.parameterSet, sig = H(t.signature), pk = H(t.sk).subarray(2 * N), m = H(t.message), ctx = H(t.context);
  const detached = (u) => { const c = u.slice(); structuredClone(c.buffer, { transfer: [c.buffer] }); return c; };
  const { proxy: revoked, revoke } = Proxy.revocable(pk, {}); revoke();
  const lieLong = m.slice(0, m.length - 1); Object.defineProperty(lieLong, "length", { value: m.length });
  const lieShort = m.slice(); Object.defineProperty(lieShort, "length", { value: m.length - 1 });
  const hostile = {
    "set name Object.create(null)": () => S.verify(m, sig, pk, ctx, Object.create(null)),
    "set name whose toString throws": () => S.verify(m, sig, pk, ctx, { toString() { throw new Error("boom"); } }),
    "set name String object": () => S.verify(m, sig, pk, ctx, new String(set)),
    "signature Object.create(Uint8Array.prototype)": () => S.verify(m, Object.create(Uint8Array.prototype), pk, ctx, set),
    "message Object.create(Uint8Array.prototype)": () => S.verify(Object.create(Uint8Array.prototype), sig, pk, ctx, set),
    "signature behind a Proxy": () => S.verify(m, new Proxy(sig, {}), pk, ctx, set),
    "key behind a revoked Proxy": () => S.verify(m, sig, revoked, ctx, set),
    "detached message": () => S.verify(detached(m), sig, pk, ctx, set),
    "detached context": () => S.verify(m, sig, pk, detached(ctx), set),
    "detached signature": () => S.verify(m, detached(sig), pk, ctx, set),
    "verifyInternal, detached message": () => S.verifyInternal(detached(m), sig, pk, set),
    "message whose length property claims one byte more": () => S.verify(lieLong, sig, pk, ctx, set),
    "sha256 of undefined is null": () => S.sha256(undefined) === null ? false : "not null",
  };
  for (const [what, f] of Object.entries(hostile)) { const got = noThrow(f); check(got === false, `hostile: ${what} got ${got}`); }
  const big = new Uint8Array(sig.length + 40); big.set(sig, 17);
  const shared = new Uint8Array(new SharedArrayBuffer(sig.length)); shared.set(sig);
  const fine = {
    "message whose length property claims one byte less (its real bytes are signed)": () => S.verify(lieShort, sig, pk, ctx, set),
    "signature as a view at byte offset 17": () => S.verify(m, big.subarray(17, 17 + sig.length), pk, ctx, set),
    "signature from another realm": () => S.verify(m, vm.runInNewContext("Uint8Array.from(a)", { a: Array.from(sig) }), pk, ctx, set),
    "node Buffers": () => S.verify(Buffer.from(m), Buffer.from(sig), Buffer.from(pk), Buffer.from(ctx), set),
    "signature in shared memory": () => S.verify(m, shared, pk, ctx, set),
  };
  for (const [what, f] of Object.entries(fine)) { const got = noThrow(f); check(got === true, `realm: ${what} got ${got}`); }
  for (let off = 0; off < 5; off++) for (const len of [0, 55, 56, 63, 64, 65, 119, 120, 1000]) {
    const raw = crypto.randomBytes(len + 9), view = new Uint8Array(raw.buffer, raw.byteOffset + off, len);
    check(Buffer.from(S.sha256(view)).equals(crypto.createHash("sha256").update(view).digest()), `sha256: view offset ${off} length ${len}`);
  }
}

// a page where `module` is clobbered (e.g. by an element named module) still gets the global
{
  const sandbox = { module: { exports: {} } };
  vm.runInNewContext(fs.readFileSync(SRC, "utf8"), sandbox, { filename: "slhdsa_verify.js" });
  check(typeof sandbox.SLHDSA === "object", "global: SLHDSA defined beside a clobbered module object");
}

// the same source as a bare global, the way a page's <script> runs it: no require, no module, no Buffer
{
  const sandbox = { Uint8Array, Int32Array, DataView, Object, Math, Array };
  sandbox.globalThis = sandbox;
  vm.runInNewContext(fs.readFileSync(SRC, "utf8"), sandbox, { filename: "slhdsa_verify.js" });
  const G = sandbox.SLHDSA;
  check(!!G && typeof G.verify === "function", "global: SLHDSA defined as a global");
  const t = fx.sigVer.find((x) => x.testPassed && x.signatureInterface === "external");
  check(!!G && G.verify(H(t.message), H(t.signature), H(t.pk), H(t.context), t.parameterSet) === true, "global: a valid ACVP vector verifies");
}

const ok = fails.length === 0;
console.log(JSON.stringify({ ok, counts, failures: fails.slice(0, 20), bytes: fs.statSync(SRC).size }));
process.exit(ok ? 0 : 1);
