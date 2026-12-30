"use strict";
/* chance.js: where the city's jobs, puzzles and language get their luck from.

   A page that one person looks at can draw it from a plain seed, and be played again by anyone. A city that many people's
   agents share can't: the code is public, so anybody who has it could work out every answer for every day to come. So a
   shared city has a key that nobody else knows. With one set, every draw is made from the key, and the same key makes
   the same draws. With none, this is rng.js and nothing else.

   The key has to be there before the city's code is loaded, because the language is made as it loads (city/shared.js). */
const { rng } = require("./rng"), { sha256Hex } = require("./sha256");
const key = globalThis.DARKCITY_KEY || null;
function strong(k, seed) {
  let i = 0, left = []; const next = () => { if (!left.length) { const h = sha256Hex(k + "|" + seed + "|" + i++); for (let j = 0; j < 64; j += 8) left.push(parseInt(h.slice(j, j + 8), 16)); } return left.shift() / 4294967296; };
  return { next, int: (lo, hi) => lo + Math.floor(next() * (hi - lo + 1)), pick: xs => xs[Math.floor(next() * xs.length)], shuffle: xs => { const a = xs.slice(); for (let j = a.length - 1; j > 0; j--) { const m = Math.floor(next() * (j + 1)); [a[j], a[m]] = [a[m], a[j]]; } return a; } };
}
module.exports = { rng: seed => (key ? strong(key, seed) : rng(seed)), keyed: () => !!key };
