"use strict";
/* tongue.js: the language under the city. Thirty-two words and one small rule, made from a seed that nobody who lives
   there is given. A signal says who does what to which thing and where. The words come in one order, unless the signal
   opens with a small word that turns the order round. Nothing tells an agent this. */
const { rng } = require("../lib/rng");
const SLOTS = {
  who: ["the keeper", "the child", "the stranger", "the river", "the smith", "the twins", "the thief", "the moon"],
  does: ["carries", "hides", "breaks", "wakes", "buries", "follows", "paints", "forgets"],
  what: ["the lamp", "the key", "the bell", "the bridge", "the seed", "the mirror", "the ladder", "the letter"],
  where: ["under the gate", "in the tower", "by the water", "on the roof", "in the dark", "at the door", "past the wall", "in the garden"]
};
const NAMES = Object.keys(SLOTS);
function makeTongue(seed) {
  const R = rng(seed), used = new Set(), on = "b d f g h k l m n p r s t v z sh th kr br dr".split(" "), mid = "a e i o u ai ou".split(" "), end = ["", "", "n", "r", "l", "m", "k", "sh"];
  const word = n => { for (;;) { let w = ""; for (let i = 0; i < n; i++) w += R.pick(on) + R.pick(mid); w += R.pick(end); if (!used.has(w)) { used.add(w); return w; } } };
  const words = {};
  for (const s of NAMES) for (const m of SLOTS[s]) words[word(R.int(1, 2))] = { slot: s, means: m };
  const small = word(1), order = R.shuffle(NAMES);
  return { words, small, order, of: Object.fromEntries(Object.entries(words).map(([w, x]) => [x.means, w])) };
}
/* A signal and what it means. */
function signal(T, R) {
  const means = Object.fromEntries(NAMES.map(s => [s, R.pick(SLOTS[s])])), turned = R.next() < 0.35, order = turned ? T.order.slice().reverse() : T.order;
  return { heard: (turned ? T.small + " " : "") + order.map(s => T.of[means[s]]).join(" "), means };
}
module.exports = { SLOTS, NAMES, makeTongue, signal };
