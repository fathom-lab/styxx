"use strict";
/* scene.js: the street, drawn in text. draw(S) gives rows of cells {c, k}; it touches nothing and can be run in Node
   to look at a frame:  node crossing/page/scene.js

   S = { at, lit, names, phase, p, marks, end, chain, broken, say, to, t }
     phase   "walk" (p 0..1), "check", "end"
     end     "pay", "back" or "hold"            marks   one letter for each claim judged so far: + x ? -      */
const W = 66, H = 21, DOOR = 6, X = [2, 18, 34, 50], MID = 32;

const HOUSES = [[
  "   ________   ", "  /  .--.  \\  ", " /  ( ww )  \\ ", "|____'--'____|", "|  _      _  |", "| |w| .. |w| |", "|_|_|_||_|_|_|"
], [
  "      /\\      ", "   .-'  '-.   ", " .'________'. ", " |_|_|__|_|_| ", "  | |w||w| |  ", "  | |w||w| |  ", " _|_|_||_|_|_ "
], [
  "      |  \\|/  ", "    \\ | / |   ", "   ---+---|   ", "    __|___|_  ", "  | w w  w w| ", "  | w w  w w| ", "  |____||___| "
], [
  "    .----.    ", "  .'      '.  ", " |  .-**-.  | ", " | ( *  * ) | ", " |  '-**-'  | ", " | w      w | ", " |____||____| "
]];
const STARS = [[3, 0], [15, 1], [29, 0], [41, 1], [47, 0], [63, 1], [9, 1], [55, 0], [34, 1], [22, 0]];

function draw(S) {
  const g = Array.from({ length: H }, () => Array.from({ length: W }, () => ({ c: " ", k: "" })));
  const put = (x, y, s, k) => { for (let i = 0; i < s.length; i++) if (g[y] && g[y][x + i]) g[y][x + i] = { c: s[i], k: k || "" }; };
  const t = S.t || 0;
  STARS.forEach(([x, y], i) => put(x, y, (t + i) % 9 < 1 ? "+" : ".", "star"));
  HOUSES.forEach((h, i) => {
    const on = i === S.at;
    h.forEach((l, y) => { for (let j = 0; j < l.length; j++) if (l[j] !== " ") put(X[i] + j, 2 + y, l[j] === "w" ? "#" : l[j], l[j] === "w" || l[j] === "*" ? (on ? "lit" : "win") : on ? "on" : "house"); });
  });
  put(0, 9, "_".repeat(W), "ground");
  S.names.forEach((n, i) => { const s = " " + n + " "; put(X[i] + 7 - Math.floor(s.length / 2), 9, s, i === S.at ? "on" : "dim"); });

  put(0, 13, "_".repeat(W), "ground");
  for (let y = 14; y < 18; y++) for (let x = 0; x < W; x++) if ((x * 7 + y * 13 + (y % 2 ? t : -t)) % 11 < 5 || (x + y * 5 + t) % 17 === 0) put(x, y, (x + y + t) % 6 < 1 ? "-" : "~", "river");
  const bl = MID - 6, br = MID + 7;
  for (let y = 13; y < 19; y++) { put(bl, y, " ".repeat(br - bl + 1)); put(bl, y, "|", "post"); put(br, y, "|", "post"); }
  put(0, 18, "_".repeat(bl), "ground"); put(br + 1, 18, "_".repeat(W - br - 1), "ground");

  // the gate and what is on the bridge
  const end = S.phase === "end" ? S.end : null, k = end === "hold" ? "bad" : end === "pay" ? "ok" : "gate";
  if (end === "pay") { put(bl + 1, 16, "=", "ok"); put(br - 1, 16, "=", "ok"); }
  else put(bl + 1, 16, (end === "hold" ? "X" : "=").repeat(br - bl - 1), k);
  const marks = S.marks || "";
  for (let i = 0; i < marks.length; i++) put(MID - marks.length + 1 + i * 2, 17, { "+": "+", x: "x", "?": "?", "-": "-" }[marks[i]], { "+": "ok", x: "bad", "?": "maybe", "-": "ok" }[marks[i]]);
  if (end === "hold") put(MID - 2, 14, " HELD ", "bad");

  // whoever is at work, walking down to the gate
  const from = X[Math.max(0, S.at)] + DOOR, p = S.phase === "walk" ? S.p : 1, x = Math.round(from + (MID - from) * p);
  const step = S.phase === "walk" && Math.round(p * 14) % 2;
  put(x, 10, "o", "man"); put(x - 1, 11, "/|\\", "man"); put(x - 1, 12, step ? " | " : "/ \\", "man");
  const e = S.phase === "end" ? S.p : 0;
  if (S.phase === "walk") put(x + 2, 11, "[#]", "box");
  else if (end === "pay") put(MID - 1, Math.min(19, 14 + Math.round(e * 5)), "[#]", "box");
  else if (end === "back") put(x + 2, 11, "[#]", "box");
  else put(MID - 1, 15, "[#]", end === "hold" ? "bad" : "box");
  if (S.say && S.phase !== "walk") put(x + (end === "back" ? 6 : 3), 10, '"' + S.say + '"', "say");
  if (S.to && end === "pay" && e > 0.7) put(MID + 4, 19, "to " + S.to, "ok");

  // the far bank keeps the record
  const c = (S.chain || []).slice(-10);
  let at = 1;
  c.forEach((h, i) => { const bad = S.broken !== null && S.broken !== undefined && h.seq >= S.broken; put(at, 20, "[" + h.id + "]" + (i < c.length - 1 ? (bad ? " " : "-") : ""), bad ? "bad" : "link"); at += 6; });
  return g;
}

/* `cols` columns of the drawing, following whoever is walking, as rows of [class, text]. */
function view(S, cols) {
  const g = draw(S), from = X[Math.max(0, S.at)] + DOOR, p = S.phase === "walk" ? S.p : 1, x = from + (MID - from) * p;
  const left = Math.max(0, Math.min(W - cols, Math.round(x - cols / 2)));
  return g.map(row => {
    const out = [];
    for (const c of row.slice(left, left + cols)) { const l = out[out.length - 1]; if (l && l[0] === c.k) l[1] += c.c; else out.push([c.k, c.c]); }
    return out;
  });
}
module.exports = { draw, view, W, H, HOUSES };

if (typeof process !== "undefined" && require.main === module) {
  const S = { at: 2, names: ["WREN", "KITE", "CRANE", "ROOK"], phase: "end", p: 1, end: "hold", marks: "xx+", say: "done", t: 3, chain: ["a3f", "07b", "9c1"].map((id, i) => ({ id, seq: i + 1 })), broken: null };
  for (const s of [S, { ...S, at: 0, phase: "walk", p: 0.4 }, { ...S, at: 1, end: "pay", to: "The Wire", marks: "+++" }]) console.log(view(s, W).map(r => r.map(x => x[1]).join("")).join("\n") + "\n");
}
