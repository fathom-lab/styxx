/* slhdsa_verify.js: SLH-DSA (FIPS 205) signature verification for SLH-DSA-SHA2-128s and SLH-DSA-SHA2-128f.
 *
 * Verify only: no keys, no signing. No dependencies, synchronous, one file, small enough to inline into a page.
 * Browser: a <script> gives the global SLHDSA. Node: const SLHDSA = require("./slhdsa_verify.js").
 *
 *   SLHDSA.verify(msg, sig, pk, ctx, paramSet)     Algorithm 24, pure: checks sig over M' = 0x00 || len(ctx) || ctx || msg
 *   SLHDSA.verifyInternal(msg, sig, pk, paramSet)  Algorithm 20: checks sig over msg exactly as given
 *   SLHDSA.sha256(bytes)                           the SHA-256 it uses (null for anything but bytes)
 *
 * msg, sig, pk and ctx are Uint8Array, from any realm (another frame's arrays and node Buffers pass); ctx defaults
 * to empty, paramSet to "SLH-DSA-SHA2-128s" (the default of styxx/slhdsa.py, whose argument order this follows).
 * The result is true or false and never an exception: anything else (a wrong type or length, a set name that is
 * not one of the two strings, a context over 255 bytes, a detached buffer) gives false. Inputs are read through
 * the typed-array intrinsics, so a redefined length or offset is not believed.
 *
 * Both sets use only SHA-256 (FIPS 205 section 11.2.1), written out below and fed block by block, so no message
 * is copied. Not constant-time; verification handles only public data. Section and algorithm numbers are FIPS
 * 205's (August 2024).
 */
(function (root, factory) {
  "use strict";
  const api = factory();
  if (typeof module === "object" && module && typeof module.exports === "object" && typeof require === "function") {
    module.exports = api;                             // node; a clobbered `module` in a page has no require
  } else if (root) root.SLHDSA = api;
})(typeof globalThis !== "undefined" ? globalThis : typeof self !== "undefined" ? self : this, function () {
  "use strict";

  // ---- SHA-256 (FIPS 180-4) ----------------------------------------------------------------------------------
  const K = new Int32Array([
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2]);
  const IV = new Int32Array([
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19]);
  const W = new Int32Array(64);

  function compress(H, b, off) {                      // one 64-byte block of b at off into the state H
    for (let i = 0; i < 16; i++, off += 4) W[i] = (b[off] << 24) | (b[off + 1] << 16) | (b[off + 2] << 8) | b[off + 3];
    for (let i = 16; i < 64; i++) {
      const x = W[i - 15], y = W[i - 2];
      const s0 = ((x >>> 7) | (x << 25)) ^ ((x >>> 18) | (x << 14)) ^ (x >>> 3);
      const s1 = ((y >>> 17) | (y << 15)) ^ ((y >>> 19) | (y << 13)) ^ (y >>> 10);
      W[i] = (W[i - 16] + s0 + W[i - 7] + s1) | 0;
    }
    let a = H[0], b1 = H[1], c = H[2], d = H[3], e = H[4], f = H[5], g = H[6], h = H[7];
    for (let i = 0; i < 64; i++) {
      const t1 = (h + (((e >>> 6) | (e << 26)) ^ ((e >>> 11) | (e << 21)) ^ ((e >>> 25) | (e << 7)))
        + ((e & f) ^ (~e & g)) + K[i] + W[i]) | 0;
      const t2 = ((((a >>> 2) | (a << 30)) ^ ((a >>> 13) | (a << 19)) ^ ((a >>> 22) | (a << 10)))
        + ((a & b1) ^ (a & c) ^ (b1 & c))) | 0;
      h = g; g = f; f = e; e = (d + t1) | 0; d = c; c = b1; b1 = a; a = (t1 + t2) | 0;
    }
    H[0] = (H[0] + a) | 0; H[1] = (H[1] + b1) | 0; H[2] = (H[2] + c) | 0; H[3] = (H[3] + d) | 0;
    H[4] = (H[4] + e) | 0; H[5] = (H[5] + f) | 0; H[6] = (H[6] + g) | 0; H[7] = (H[7] + h) | 0;
  }

  // SHA-256 of the concatenated parts, fed block by block: whole blocks are read in place, only a tail of under
  // 64 bytes is carried, and the length is counted in ordinary numbers, so any message length works. With a state,
  // it continues a hash that has already taken `done` bytes (a multiple of 64): the SHA2 functions of section
  // 11.2.1 all begin with the same block, PK.seed || 0^(64-n).
  function sha256(parts, state, done) {
    const H = new Int32Array(state || IV), tail = new Uint8Array(128);
    let fill = 0, total = done || 0;
    for (const p of parts) {
      const len = p.length;
      let i = 0;
      total += len;
      if (fill > 0) {                                 // top up the carried tail
        i = Math.min(64 - fill, len);
        tail.set(p.subarray(0, i), fill);
        fill += i;
        if (fill === 64) { compress(H, tail, 0); fill = 0; }
      }
      for (; i + 64 <= len; i += 64) compress(H, p, i);
      if (i < len) { tail.set(p.subarray(i), 0); fill = len - i; }
    }
    tail.fill(0, fill);
    tail[fill] = 0x80;
    const end = fill < 56 ? 64 : 128, bits = total * 8, dv = new DataView(tail.buffer);
    dv.setUint32(end - 8, Math.floor(bits / 4294967296));
    dv.setUint32(end - 4, bits >>> 0);
    compress(H, tail, 0);
    if (end === 128) compress(H, tail, 64);
    const out = new Uint8Array(32), ov = new DataView(out.buffer);
    for (let i = 0; i < 8; i++) ov.setInt32(4 * i, H[i]);
    return out;
  }

  // ---- parameters (Table 2) ----------------------------------------------------------------------------------
  function params(name, n, h, d, a, k, m) {
    const hp = h / d, len1 = 2 * n, len2 = 3, len = len1 + len2;   // lg_w = 4, so w = 16, len1 = 8n/4, len2 = 3
    return Object.freeze({ name, n, h, d, hp, a, k, m, len,
      pkBytes: 2 * n, sigBytes: (1 + k * (1 + a) + h + d * len) * n });
  }
  const PARAMS = Object.freeze({
    "SLH-DSA-SHA2-128s": params("SLH-DSA-SHA2-128s", 16, 63, 7, 12, 14, 30),
    "SLH-DSA-SHA2-128f": params("SLH-DSA-SHA2-128f", 16, 66, 22, 6, 33, 34),
  });

  // ---- addresses (section 4.2), kept in the 22-byte compressed form ADRSc of section 11.2 ------------------
  // layer at 0, tree address at 1..8, type at 9, key pair at 10..13, chain/tree height at 14..17,
  // hash/tree index at 18..21.
  const WOTS_HASH = 0, WOTS_PK = 1, TREE = 2, FORS_TREE = 3, FORS_ROOTS = 4;
  function put32(a, off, v) { a[off] = v >>> 24; a[off + 1] = v >>> 16; a[off + 2] = v >>> 8; a[off + 3] = v; }
  function setTypeAndClear(a, t) { a[9] = t; a.fill(0, 10, 22); }
  function setTree(a, hi, lo) { put32(a, 1, hi); put32(a, 5, lo); }      // the tree address as two 32-bit halves

  // ---- the tweakable hashes F, H, T_l (section 11.2.1): Trunc_n(SHA-256(PK.seed || 0^(64-n) || ADRSc || M)) --
  function hasher(p, pkSeed) {
    const block = new Uint8Array(64);
    block.set(pkSeed);
    const state = new Int32Array(IV);
    compress(state, block, 0);
    return function (adrs, msgParts) { return sha256([adrs].concat(msgParts), state, 64).subarray(0, p.n); };
  }

  // Algorithm 4: x read as outLen base-2^b digits, most significant bits leading.
  function base2b(x, b, outLen) {
    const out = new Array(outLen);
    let i = 0, bits = 0, total = 0;
    for (let o = 0; o < outLen; o++) {
      while (bits < b) { total = (total << 8) | x[i++]; bits += 8; }
      bits -= b;
      out[o] = (total >>> bits) & ((1 << b) - 1);
      total &= (1 << bits) - 1;
    }
    return out;
  }

  // Algorithm 8: the WOTS+ public key a signature implies (w = 16, len2 = 3).
  function wotsPkFromSig(p, th, sig, m, adrs) {
    const n = p.n, digits = base2b(m, 4, p.len - 3);
    let csum = 0;
    for (const v of digits) csum += 15 - v;
    csum <<= 4;                                       // (8 - (len2 * lg_w) mod 8) mod 8 = 4
    digits.push(...base2b(new Uint8Array([csum >>> 8, csum & 255]), 4, 3));
    const ends = [];
    for (let i = 0; i < p.len; i++) {                 // Algorithm 5, chain, from digit v up to w - 1
      put32(adrs, 14, i);
      let x = sig.subarray(i * n, (i + 1) * n);
      for (let j = digits[i]; j < 15; j++) { put32(adrs, 18, j); x = th(adrs, [x]); }
      ends.push(x);
    }
    const pkAdrs = adrs.slice();
    setTypeAndClear(pkAdrs, WOTS_PK);
    pkAdrs.set(adrs.subarray(10, 14), 10);            // keep the key pair address
    return th(pkAdrs, ends);
  }

  // Climb an authentication path of `height` nodes from leaf `node` at index idx (Algorithms 11 and 17).
  // The tree index is set at the leaf, then halved at each height.
  function climb(th, node, idx, base, auth, n, height, adrs) {
    let ti = base + idx;
    for (let j = 0; j < height; j++) {
      put32(adrs, 14, j + 1);
      const au = auth.subarray(j * n, (j + 1) * n);
      if (((idx >>> j) & 1) === 0) { ti = ti / 2; put32(adrs, 18, ti); node = th(adrs, [node, au]); }
      else { ti = (ti - 1) / 2; put32(adrs, 18, ti); node = th(adrs, [au, node]); }
    }
    return node;
  }

  // Algorithm 17: the FORS public key a FORS signature implies.
  function forsPkFromSig(p, th, sigFors, md, adrs) {
    const n = p.n, a = p.a, indices = base2b(md, a, p.k), roots = [];
    for (let t = 0; t < p.k; t++) {
      const off = t * (a + 1) * n, ix = indices[t];
      put32(adrs, 14, 0);
      put32(adrs, 18, t * (1 << a) + ix);
      const leaf = th(adrs, [sigFors.subarray(off, off + n)]);
      roots.push(climb(th, leaf, ix, t * (1 << a), sigFors.subarray(off + n, off + (a + 1) * n), n, a, adrs));
    }
    const rAdrs = adrs.slice();
    setTypeAndClear(rAdrs, FORS_ROOTS);
    rAdrs.set(adrs.subarray(10, 14), 10);
    return th(rAdrs, roots);
  }

  // Algorithm 11: the XMSS root a signature implies.
  function xmssPkFromSig(p, th, idx, sigXmss, m, adrs) {
    const n = p.n;
    setTypeAndClear(adrs, WOTS_HASH);
    put32(adrs, 10, idx);
    const leaf = wotsPkFromSig(p, th, sigXmss.subarray(0, p.len * n), m, adrs);
    setTypeAndClear(adrs, TREE);
    return climb(th, leaf, idx, 0, sigXmss.subarray(p.len * n), n, p.hp, adrs);
  }

  // H_msg for the SHA2 sets of category 1 (section 11.2.1): MGF1-SHA-256(R || PK.seed || SHA-256(R || PK.seed ||
  // PK.root || M), m). M comes as a list of parts (the pure interface's M' is prefix, context and message).
  function hMsg(p, r, pkSeed, pkRoot, mParts) {
    const seed = [r, pkSeed, sha256([r, pkSeed, pkRoot].concat(mParts))], out = new Uint8Array(64);
    for (let ctr = 0; ctr < 2; ctr++) out.set(sha256(seed.concat([new Uint8Array([0, 0, 0, ctr])])), 32 * ctr);
    return out.subarray(0, p.m);
  }

  // Algorithm 20, with Algorithm 13 (the hypertree) inline.
  function slhVerifyInternal(p, mParts, sig, pk) {
    const n = p.n, pkSeed = pk.subarray(0, n), pkRoot = pk.subarray(n), th = hasher(p, pkSeed);
    const forsEnd = (1 + p.k * (1 + p.a)) * n;
    const digest = hMsg(p, sig.subarray(0, n), pkSeed, pkRoot, mParts);
    const ka = Math.ceil((p.k * p.a) / 8), tb = Math.ceil((p.h - p.hp) / 8), lb = Math.ceil(p.hp / 8);
    let hi = 0, lo = 0, leaf = 0;                     // idx_tree < 2^(h - h') as two 32-bit halves, 32 < h - h' < 64
    for (let i = ka; i < ka + tb; i++) { hi = ((hi << 8) | (lo >>> 24)) >>> 0; lo = ((lo << 8) | digest[i]) >>> 0; }
    hi = (hi & (0xffffffff >>> (64 - (p.h - p.hp)))) >>> 0;
    for (let i = ka + tb; i < ka + tb + lb; i++) leaf = (leaf << 8) | digest[i];
    leaf &= (1 << p.hp) - 1;
    const adrs = new Uint8Array(22);
    setTree(adrs, hi, lo);
    setTypeAndClear(adrs, FORS_TREE);
    put32(adrs, 10, leaf);
    let node = forsPkFromSig(p, th, sig.subarray(n, forsEnd), digest.subarray(0, ka), adrs);
    const xl = (p.len + p.hp) * n;
    for (let j = 0; j < p.d; j++) {
      if (j > 0) {                                    // the next layer up: idx_leaf, idx_tree = low h' bits, the rest
        leaf = lo & ((1 << p.hp) - 1);
        lo = ((lo >>> p.hp) | (hi << (32 - p.hp))) >>> 0;
        hi = hi >>> p.hp;
      }
      adrs[0] = j;
      setTree(adrs, hi, lo);
      node = xmssPkFromSig(p, th, leaf, sig.subarray(forsEnd + j * xl, forsEnd + (j + 1) * xl), node, adrs);
    }
    let diff = 0;
    for (let i = 0; i < n; i++) diff |= node[i] ^ pkRoot[i];
    return diff === 0;
  }

  // ---- the public interface: false, never an exception, on anything malformed ----------------------------
  // Inputs are read through the typed-array intrinsics, never through properties a caller can redefine: a
  // Uint8Array of any realm passes, anything else gives null, and the verifier works on a fresh view of the bytes
  // at their true offset and length. A detached buffer makes the view throw, inside the try below.
  const TA = Object.getPrototypeOf(Uint8Array.prototype), get = (k) => Object.getOwnPropertyDescriptor(TA, k).get;
  const TAG = get(Symbol.toStringTag), BUF = get("buffer"), OFF = get("byteOffset"), LEN = get("length");
  function bytes(x) {
    return TAG.call(x) === "Uint8Array" ? new Uint8Array(BUF.call(x), OFF.call(x), LEN.call(x)) : null;
  }
  function verifyWith(paramSet, mParts, sig, pk) {
    const name = paramSet === undefined ? "SLH-DSA-SHA2-128s" : paramSet;
    if (typeof name !== "string" || !Object.prototype.hasOwnProperty.call(PARAMS, name)) return false;
    const p = PARAMS[name];
    if (sig === null || pk === null || sig.length !== p.sigBytes || pk.length !== p.pkBytes) return false;
    return slhVerifyInternal(p, mParts, sig, pk) === true;
  }

  return Object.freeze({
    PARAMS,
    verifyInternal(msg, sig, pk, paramSet) {
      try {
        const m = bytes(msg);
        return m !== null && verifyWith(paramSet, [m], bytes(sig), bytes(pk));
      } catch (e) { return false; }                   // fail closed
    },
    verify(msg, sig, pk, ctx, paramSet) {
      try {
        const m = bytes(msg), c = ctx === undefined || ctx === null ? new Uint8Array(0) : bytes(ctx);
        if (m === null || c === null || c.length > 255) return false;
        return verifyWith(paramSet, [new Uint8Array([0, c.length]), c, m], bytes(sig), bytes(pk));   // M' = 0 || |ctx| || ctx || M
      } catch (e) { return false; }                   // fail closed
    },
    sha256(x) {
      try { const b = bytes(x); return b === null ? null : sha256([b]); } catch (e) { return null; }
    },
  });
});
