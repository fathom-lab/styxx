/* steps.js: for each of the city's open problems, a few answers, each better than the one before. Written by hand for the tests
   and for the stand-ins in grow.js, so that they show what is possible and not what a resident did */
module.exports = {
  tour: [
`(s) => { const n = s.length, D = (a, b) => Math.hypot(s[a][0] - s[b][0], s[a][1] - s[b][1]), l = s.map((_, i) => i), o = [l.shift()]; while (l.length) { const a = o[o.length - 1]; l.sort((x, y) => D(a, x) - D(a, y)); o.push(l.shift()); }
 for (let r = 0; r < 2; r++) for (let i = 0; i < n - 1; i++) for (let j = i + 2; j < n; j++) { const a = o[i], b = o[i + 1], c = o[j], d = o[(j + 1) % n]; if (a !== d && D(a, c) + D(b, d) < D(a, b) + D(c, d) - 1e-9) { const m = o.slice(i + 1, j + 1).reverse(); m.forEach((x, k) => { o[i + 1 + k] = x; }); } }
 return o; }`,
`(s) => { const n = s.length, D = (a, b) => Math.hypot(s[a][0] - s[b][0], s[a][1] - s[b][1]), o = [0, 1, 2], l = s.map((_, i) => i).slice(3);
 while (l.length) { let best = 1e9, p = 0, q = 0; l.forEach((x, k) => { for (let i = 0; i < o.length; i++) { const e = D(o[i], x) + D(x, o[(i + 1) % o.length]) - D(o[i], o[(i + 1) % o.length]); if (e < best) { best = e; p = i; q = k; } } }); o.splice(p + 1, 0, l.splice(q, 1)[0]); }
 for (let i = 0; i < n - 1; i++) for (let j = i + 2; j < n; j++) { const a = o[i], b = o[i + 1], c = o[j], d = o[(j + 1) % n]; if (a !== d && D(a, c) + D(b, d) < D(a, b) + D(c, d) - 1e-9) o.slice(i + 1, j + 1).reverse().forEach((x, k) => { o[i + 1 + k] = x; }); }
 return o; }`],
  pack: [
`(size, room) => { let b = -1; room.forEach((r, i) => { if (r >= size && (b < 0 || r < room[b])) b = i; }); return b; }`,
`(size, room) => { let b = -1, d = 1e9; room.forEach((r, i) => { const l = r - size; if (l < 0) return; const c = l === 0 ? -1 : l < 10 ? 40 + l : l; if (c < d) { d = c; b = i; } }); return b; }`],
  squeeze: [
`(text, back) => { const a = "abcdefghijklmnopqrstuvwxyz .,'".split(""), p = ["e ", " t", "th", "he", "s ", " a", "t ", "in", "d ", "er", "an", "re", " o", " i", "on", " s", "at", "en", "es", "ou", "y ", "it", "r ", "n ", "ar", "o ", " w", " h", "st", "ed", "nd", "or", "to", "is"], k = [...p, ...a], b = "${"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"}"; if (back) return text.split("").map(c => k[b.indexOf(c)]).join(""); let o = "", i = 0; while (i < text.length) { const j = k.indexOf(text.slice(i, i + 2)), q = j >= 0 ? j : k.indexOf(text[i]); o += b[q]; i += k[q].length; } return o; }`,
`(text, back) => { const a = "abcdefghijklmnopqrstuvwxyz .,'".split(""), p = [" the ", "e ", " a", "th", "s ", "t ", "in", "d ", "er", "an", "re", " o", " i", "on", " s", "at", "en", "ou", "y ", "it", "ar", " w", " h", "st", "ing ", "or", "he", "and ", " of ", "you", ". ", "is ", "to ", "ed "], k = [...p, ...a], b = "${"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"}"; if (back) return text.split("").map(c => k[b.indexOf(c)]).join(""); let o = "", i = 0; while (i < text.length) { let m = 5, q = -1; while (q < 0) { q = k.indexOf(text.slice(i, i + m)); m--; } o += b[q]; i += k[q].length; } return o; }`],
};
