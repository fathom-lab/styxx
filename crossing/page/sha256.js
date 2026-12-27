"use strict";
/* sha256.js: the one thing the ledger takes from node:crypto, for a browser. FIPS 180-4, checked against node:crypto
   in crossing/tests. */
const K = [], H0 = [];
for (let n = 2; K.length < 64; n++) {
  let prime = true;
  for (let d = 2; d * d <= n; d++) if (n % d === 0) { prime = false; break; }
  if (!prime) continue;
  const frac = v => Math.floor((v - Math.floor(v)) * 4294967296) | 0;
  if (H0.length < 8) H0.push(frac(Math.sqrt(n)));
  K.push(frac(Math.cbrt(n)));
}
function digest(bytes) {
  const len = bytes.length, size = ((len + 9 + 63) >> 6) << 6, b = new Uint8Array(size), dv = new DataView(b.buffer), h = H0.slice(), w = new Int32Array(64);
  b.set(bytes); b[len] = 0x80;
  dv.setUint32(size - 8, Math.floor(len / 536870912)); dv.setUint32(size - 4, (len << 3) >>> 0);
  const rot = (x, n) => (x >>> n) | (x << (32 - n));
  for (let o = 0; o < size; o += 64) {
    for (let i = 0; i < 16; i++) w[i] = dv.getInt32(o + 4 * i);
    for (let i = 16; i < 64; i++) {
      const s0 = rot(w[i - 15], 7) ^ rot(w[i - 15], 18) ^ (w[i - 15] >>> 3), s1 = rot(w[i - 2], 17) ^ rot(w[i - 2], 19) ^ (w[i - 2] >>> 10);
      w[i] = (w[i - 16] + s0 + w[i - 7] + s1) | 0;
    }
    let [a, c, d, e, f, g, p, q] = h;
    for (let i = 0; i < 64; i++) {
      const t1 = (q + (rot(f, 6) ^ rot(f, 11) ^ rot(f, 25)) + ((f & g) ^ (~f & p)) + K[i] + w[i]) | 0;
      const t2 = ((rot(a, 2) ^ rot(a, 13) ^ rot(a, 22)) + ((a & c) ^ (a & d) ^ (c & d))) | 0;
      q = p; p = g; g = f; f = (e + t1) | 0; e = d; d = c; c = a; a = (t1 + t2) | 0;
    }
    [a, c, d, e, f, g, p, q].forEach((v, i) => { h[i] = (h[i] + v) | 0; });
  }
  return h.map(v => (v >>> 0).toString(16).padStart(8, "0")).join("");
}
module.exports = { digest, createHash: () => { let u; return { update(b) { u = b; return this; }, digest: () => digest(u) }; } };
