"use strict";
/* sha256.js: SHA-256 of a text, written out so that it gives the same answer in Node and in a page, without waiting */
const K = [], H0 = []; { const root = (n, p) => { const x = Math.pow(n, 1 / p); return Math.floor((x - Math.floor(x)) * 4294967296); }; for (let n = 2; K.length < 64; n++) { let prime = true; for (let d = 2; d * d <= n; d++) if (n % d === 0) prime = false; if (prime) { if (H0.length < 8) H0.push(root(n, 2)); K.push(root(n, 3)); } } }
const rot = (x, n) => (x >>> n) | (x << (32 - n));
function sha256Hex(text) {
  const src = new TextEncoder().encode(text), len = Math.ceil((src.length + 9) / 64) * 64, b = new Uint8Array(len), v = new DataView(b.buffer), h = H0.slice(), w = new Array(64); b.set(src); b[src.length] = 128; v.setUint32(len - 8, Math.floor(src.length / 536870912)); v.setUint32(len - 4, (src.length << 3) >>> 0);
  for (let o = 0; o < len; o += 64) { for (let i = 0; i < 16; i++) w[i] = v.getUint32(o + i * 4); for (let i = 16; i < 64; i++) { const a = w[i - 15], c = w[i - 2]; w[i] = (w[i - 16] + (rot(a, 7) ^ rot(a, 18) ^ (a >>> 3)) + w[i - 7] + (rot(c, 17) ^ rot(c, 19) ^ (c >>> 10))) >>> 0; }
    let [a, c, d, e, f, g, i, j] = h; for (let k = 0; k < 64; k++) { const x = (j + (rot(f, 6) ^ rot(f, 11) ^ rot(f, 25)) + ((f & g) ^ (~f & i)) + K[k] + w[k]) >>> 0, y = ((rot(a, 2) ^ rot(a, 13) ^ rot(a, 22)) + ((a & c) ^ (a & d) ^ (c & d))) >>> 0; j = i; i = g; g = f; f = (e + x) >>> 0; e = d; d = c; c = a; a = (x + y) >>> 0; } [a, c, d, e, f, g, i, j].forEach((x, k) => { h[k] = (h[k] + x) >>> 0; }); }
  return h.map(x => x.toString(16).padStart(8, "0")).join("");
}
module.exports = { sha256Hex };
