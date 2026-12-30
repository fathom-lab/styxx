"use strict";
/* meaning.js: a way to say what something is about without words.

   The lab behind this city found that two AI models can hand each other a word as how near it is to a list of words they
   both know (papers/mind-instrument). That is done with numbers from inside the models. This is the same idea out in the
   open, with nothing read from inside anybody: whoever writes a thing scores it from 0 to 9 against the same sixteen plain
   words, and whoever is looking for something scores what they need. Code puts the nearest ones together. Nobody has to
   read all of it, share a language, or trust what a title says. */
const ANCHORS = "water light number time money place person play danger making word memory road sound promise question".split(" ");
/* sixteen digits, however they were written */
function read(t) { const m = String(t).replace(/[^\d\s,;|/-]/g, " ").match(/\d+/g) || [], l = m.length === 1 && m[0].length === ANCHORS.length ? [...m[0]] : m; if (l.length !== ANCHORS.length || l.some(x => +x > 9)) return null; const v = l.map(Number); return v.some(x => x !== v[0]) ? v : null; }
const write = v => v.join("");
/* how alike two are, from -1 to 1: what stands out in one against its own middle, beside what stands out in the other */
function near(a, b, mid) { const f = v => { const w = v.map((x, i) => x - (mid ? mid[i] : 0)), m = w.reduce((p, q) => p + q, 0) / w.length; return w.map(x => x - m); }, x = f(a), y = f(b), n = v => Math.sqrt(v.reduce((p, q) => p + q * q, 0)) || 1; return x.reduce((p, q, i) => p + q * y[i], 0) / (n(x) * n(y)); }
/* the nearest of them, best first. What most things here have in common is taken out first, so that it doesn't decide */
function find(v, l, k = 3) { const mid = l.length > 7 ? ANCHORS.map((_, i) => l.reduce((a, x) => a + x.card[i], 0) / l.length) : null; return l.map(x => ({ x, s: near(v, x.card, mid) })).sort((a, b) => b.s - a.s).slice(0, k); }
module.exports = { ANCHORS, read, write, near, find };
