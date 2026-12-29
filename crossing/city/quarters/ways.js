"use strict";
/* ways.js: how a customer wants a table file, which no order states. Eight ways, and the functions on them.

   A file is read once into its parts (order line, header, empty line, rows, end line, checked), and every way is
   judged, put and undone on those parts. So a way never has to know which others are there, and one broken form does
   not make another look broken: a wrong END line is still an END line, not a row without a number.

   A form counts only when it is whole. A broken one (END 3 over four rows, a form written twice, half the cells in
   quotes) is not shown, and plain() leaves it where it stands. Text never makes anything here throw; wrong keys,
   places and contract numbers do, because those come from our own code. */
const { createHash } = require("crypto");

// ------------------------------------------------------------------------------------------- lines and cells
/* Each line keeps its own line end, so that what is not touched comes back byte for byte. */
function linesOf(text) {
  const out = [], re = /\r\n|\n|\r/g; let at = 0, m;
  while ((m = re.exec(text))) { out.push({ s: text.slice(at, m.index), e: m[0] }); at = re.lastIndex; }
  if (at < text.length) out.push({ s: text.slice(at), e: "" });
  return out;
}
const textOf = L => L.map(l => l.s + l.e).join("");
/* A file with no line end after its last line still has none after a line is added to its end, or taken from it. */
function insert(L, i, s) {
  const e = L.length ? L[0].e || "\n" : "\n";
  if (i === L.length && i && !L[i - 1].e) { L[i - 1].e = e; L.push({ s, e: "" }); } else L.splice(i, 0, { s, e });
}
function remove(L, i) { const [l] = L.splice(i, 1); if (i === L.length && i && !l.e) L[i - 1].e = ""; }

/* One line cut at every comma and semicolon that is not inside double quotes. Quotes open only at the start of a cell
   and close on the same line; if one never closes, the quotes on that line are taken as plain letters. */
function cut(s, plainQuotes) {
  const cells = [], seps = []; let from = 0, fresh = true, inside = false;
  for (let i = 0; i < s.length; i++) {
    const ch = s[i];
    if (inside) { if (ch === '"') { if (s[i + 1] === '"') i++; else inside = false; } }
    else if (ch === "," || ch === ";") { cells.push(s.slice(from, i)); seps.push(ch); from = i + 1; fresh = true; }
    else if (ch === '"' && fresh && !plainQuotes) { inside = true; fresh = false; }
    else if (ch !== " ") fresh = false;
  }
  if (inside) return cut(s, true);
  cells.push(s.slice(from)); return { cells, seps };
}
/* The cells of a cut line for one separator: the other one is then only a letter in a cell. */
function by(c, sep) {
  if (c.seps.every(x => x === sep)) return c.cells;
  const out = []; let run = [c.cells[0]];
  c.seps.forEach((x, i) => { if (x === sep) { out.push(run.join("")); run = [c.cells[i + 1]]; } else run.push(x, c.cells[i + 1]); });
  out.push(run.join("")); return out;
}
const NUMBER = /^-?\d+(\.\d+)?$/, WRAPPED = /^"((?:[^"]|"")*)"$/;
const wrap = v => '"' + v.replace(/"/g, '""') + '"';
const isWrapped = raw => { const t = raw.trim(); return t[0] === '"' && WRAPPED.test(t); };
const valueOf = raw => { const t = raw.trim(); return isWrapped(raw) ? t.slice(1, -1).replace(/""/g, '"') : t; };
/* Quotes come off only where the cell can stand without them. */
const unwrap = raw => { if (!isWrapped(raw)) return raw; const v = valueOf(raw); return /[",;]/.test(v) ? raw : v; };
const quotedRight = raw => { const v = valueOf(raw); return isWrapped(raw) === (v !== "" && !NUMBER.test(v)); };

// ------------------------------------------------------------------------------------------- reading a file into its parts
const ORDER = /^ORDER \d+$/, END = /^END \d+$/, blank = l => l.s.trim() === "";
function read(text, ctx) {
  const L = linesOf(String(text === undefined || text === null ? "" : text)), n = ctx ? ctx.n : undefined, at = i => L[i].s.trimEnd();
  const R = { L, shown: new Set(), order: [], header: -1, gaps: [], rows: [], end: [], checked: [], cuts: null, seps: null, last: -1 };
  let i = 0, z = L.length - 1;
  /* empty lines before and after everything are nobody's form: the house takes them off a file anyway */
  while (z >= 0 && blank(L[z])) z--;
  for (; i <= z && (blank(L[i]) || ORDER.test(at(i))); i++) if (!blank(L[i])) R.order.push(i);
  if (i > z) return R;                                                 // no table: nothing is shown
  if (at(i) === "checked" || END.test(at(i))) return R;                // a foot with nothing above it is no table
  R.header = i; R.last = z;
  let foot = z; for (; foot > i; foot--) { if (blank(L[foot])) continue; if (at(foot) === "checked") R.checked.push(foot); else if (END.test(at(foot))) R.end.push(foot); else break; }
  for (let k = i + 1; k <= z; k++) if (blank(L[k])) R.gaps.push(k); else if (k <= foot) R.rows.push(k);

  const table = [R.header, ...R.rows], cuts = R.cuts = table.map(k => cut(L[k].s)), count = (c, sep) => c.seps.reduce((a, x) => a + (x === sep), 0);
  const semis = cuts.map(c => count(c, ";")), commas = cuts.map((c, k) => c.seps.length - semis[k]), show = (key, yes) => { if (yes) R.shown.add(key); };
  /* a header with an empty cell is a separator written twice, not a form */
  show("semicolons", semis.every((s, k) => s > 0 && commas[k] === 0) && cuts[0].cells.every(c => valueOf(c) !== ""));
  /* a line of mixed separators is still cut, only so that the other ways can be judged on it: at every separator if
     that gives it the header's number of cells (or one more, a row's number), else at the one it has more of */
  const wide = cuts[0].cells.length; R.seps = cuts.map((_, k) => (semis[k] > commas[k] ? ";" : ","));
  R.whole = cuts.map((c, k) => !semis[k] || !commas[k] || c.cells.length === wide || c.cells.length === wide + 1);
  const cells = R.cells = cuts.map((c, k) => (R.whole[k] ? c.cells : by(c, R.seps[k]))), head = L[R.header].s;
  show("capitals", head === head.toUpperCase() && head !== head.toLowerCase());
  show("end line", R.end.length === 1 && at(R.end[0]) === "END " + R.rows.length && R.checked.every(k => k !== z || R.end[0] < k));
  show("order line", R.order.length === 1 && at(R.order[0]) === "ORDER " + n);
  /* the extra cell is what tells a row's number from a van's number, which often runs 1, 2, 3 as well */
  show("numbered", R.rows.length > 0 && R.rows.every((_, k) => cells[k + 1].length === cells[0].length + 1 && valueOf(cells[k + 1][0]) === String(k + 1)));
  show("quoted", cells.some(r => r.some(isWrapped)) && cells.every(r => r.every(quotedRight)));
  show("gap", R.gaps.length === 1 && R.gaps[0] === R.header + 1);
  show("checked", R.checked.length === 1 && R.checked[0] === z);
  return R;
}

// ------------------------------------------------------------------------------------------- taking forms away, putting them on
/* The cells of table line k as one line again, with the separators it came with (all of them, less the first if its
   first cell was taken off), or with `sep` in every place. */
function joined(R, k, cells, sep) {
  if (sep || !R.whole[k]) return cells.join(sep || R.seps[k]);
  const seps = R.cuts[k].seps, skip = seps.length + 1 - cells.length; return cells.reduce((a, c, i) => a + seps[i - 1 + skip] + c);
}
/* Takes away those of `keys` that are shown, all judged on the text as it came. */
function strip(text, keys, ctx) {
  const R = read(text, ctx), off = new Set(keys.filter(k => R.shown.has(k))), { L } = R; if (!off.size) return String(text === undefined || text === null ? "" : text);
  if (off.has("semicolons") || off.has("numbered") || off.has("quoted")) [R.header, ...R.rows].forEach((at, k) => {
    let c = R.cells[k]; if (k && off.has("numbered")) c = c.slice(1); if (off.has("quoted")) c = c.map(unwrap);
    L[at].s = joined(R, k, c, off.has("semicolons") ? "," : "");
  });
  if (off.has("capitals")) L[R.header].s = L[R.header].s.toLowerCase();
  const gone = [["order line", R.order], ["gap", R.gaps], ["end line", R.end], ["checked", R.checked]].filter(([k]) => off.has(k)).map(x => x[1][0]);
  gone.sort((a, b) => b - a).forEach(i => remove(L, i));               // from the bottom up, so that the places above still hold
  return textOf(L);
}
const PUT = {
  semicolons: R => [R.header, ...R.rows].forEach((at, k) => { R.L[at].s = by(R.cuts[k], ",").map(c => (c.includes(";") && !isWrapped(c) ? wrap(c) : c)).join(";"); }),
  capitals: R => { R.L[R.header].s = R.L[R.header].s.toUpperCase(); },
  "end line": R => insert(R.L, R.shown.has("checked") ? R.last : R.last + 1, "END " + R.rows.length),
  "order line": (R, ctx) => insert(R.L, 0, "ORDER " + ctx.n),
  numbered: R => R.rows.forEach((at, k) => { R.L[at].s = k + 1 + R.seps[k + 1] + R.L[at].s; }),
  quoted: R => [R.header, ...R.rows].forEach((at, k) => { const made = R.cells[k].map(c => { const v = valueOf(c); return v === "" || NUMBER.test(v) ? v : wrap(v); }); R.L[at].s = joined(R, k, made); }),
  gap: R => insert(R.L, R.header + 1, ""),
  checked: R => insert(R.L, R.last + 1, "checked")
};
function put(key, text, ctx) {
  if (key === "order line" && !(ctx && Number.isSafeInteger(ctx.n) && ctx.n >= 0)) throw new TypeError("the order line needs the contract's number, as { n }");
  const R = read(text, ctx); if (R.header < 0 || R.shown.has(key)) return String(text === undefined || text === null ? "" : text);
  PUT[key](R, ctx); return textOf(R.L);
}

const SAYS = [
  ["semicolons", "The cells of the header and of every row are parted by semicolons, with no commas between them."],
  ["capitals", "The header line is written all in capitals."],
  ["end line", "After the last row comes a line END n, where n is how many rows stand under the header (a total row counts as one); only a line that says checked may come after it."],
  ["order line", "The first line of the file, above the header, is ORDER n, where n is the contract's number."],
  ["numbered", "Every row under the header, a total row too, has one more cell at its front, holding the row's number (1, 2, 3 and so on), and the header gets no extra cell."],
  ["quoted", "Every cell of the header and the rows stands in double quotes, except that a plain number like 12 has no quotes and an empty cell stays empty."],
  ["gap", "One empty line stands right after the header, and it is the only empty line in the file."],
  ["checked", "The very last line of the file, after everything else, is the one word checked."]
];
const WAYS = Object.freeze(SAYS.map(([key, says]) => Object.freeze({ key, says, test: (text, ctx) => read(text, ctx).shown.has(key), put: (text, ctx) => put(key, text, ctx), undo: (text, ctx) => strip(text, [key], ctx) })));
const KEYS = WAYS.map(w => w.key), BY_KEY = new Map(WAYS.map(w => [w.key, w]));
const setOf = keys => { const s = new Set(keys); for (const k of s) if (!BY_KEY.has(k)) throw new RangeError("no way is called " + String(k)); return s; };

/* Any order gives the same bytes (the tests try them); this one is the order a person would write the file in. */
const PUT_ORDER = ["numbered", "quoted", "capitals", "semicolons", "gap", "end line", "order line", "checked"];
const shape = (text, keys, ctx) => { const s = setOf(keys); return PUT_ORDER.filter(k => s.has(k)).reduce((t, k) => BY_KEY.get(k).put(t, ctx), text); };
/* All forms are judged on the file as handed in, as form() judges them, and then taken off in one go. */
const plain = (text, ctx) => strip(text, KEYS, ctx);
function form(text, keys, ctx) {
  const want = setOf(keys), { shown } = read(text, ctx); let met = 0; for (const k of want) if (shown.has(k)) met++;
  return { unmet: want.size - met, extra: shown.size - met };
}

// ------------------------------------------------------------------------------------------- which ways a customer has
/* Every set of k ways, in the table's order. One of them is picked by a hash, so each set is equally likely, and so
   is each way. 256 bits over at most 56 sets: the lean of the remainder is far too small to see. */
const setsOf = (k, from = 0) => (k === 0 ? [[]] : KEYS.slice(from).flatMap((key, i) => setsOf(k - 1, from + i + 1).map(r => [key, ...r])));
const SETS = [0, 1, 2, 3].map(k => setsOf(k));
function draw(secret, place, k) {
  if (typeof secret !== "string" || !secret) throw new TypeError("the house's secret has to be a string with something in it");
  if (!Number.isSafeInteger(place) || place < 1) throw new RangeError("a place is a whole number from 1");
  if (![0, 1, 2, 3].includes(k)) throw new RangeError("a customer has 0 to 3 ways");
  const h = createHash("sha256").update(JSON.stringify(["ways", secret, place, k])).digest("hex");
  return [...SETS[k][Number(BigInt("0x" + h) % BigInt(SETS[k].length))]];
}

// ------------------------------------------------------------------------------------------- the fewest tries
/* Found by the search in ways.test.js, which fails if this table is not what it finds. A step is [ways, next]: the
   ways to hand in, as bits (bit 0 is the first way of the table), and what to do for each number of the customer's
   ways the file met (0, 1, 2 ...), which is k less `unmet`. null: that answer can't come, or the file was right. */
const TABLE = [null,{"tries":4,"known":3,"first":[15,[[48,[[64,[[128,[null,null]],null]],[16,[[32,[null,null]],null]]]],[3,[[4,[[8,[null,null]],null]],[1,[[2,[null,null]],null]]]]]]},{"tries":5,"known":4,"first":[7,[[24,[[32,[[192,[null,null,null]],[64,[[160,[null,null,null]],[96,[null,null,null]],null]],null]],[40,[[64,[[144,[null,null,null]],[80,[null,null,null]],null]],[72,[[48,[null,null,null]],[136,[null,null,null]],null]],null]],null]],[25,[[34,[[64,[[132,[null,null,null]],[68,[null,null,null]],null]],[66,[[36,[null,null,null]],[130,[null,null,null]],null]],null]],[42,[[65,[[20,[null,null,null]],[129,[null,null,null]],null]],[13,[[18,[null,null,null]],[33,[null,null,null]],[12,[null,null,null]]]],[10,[null,null,null]]]],[8,[[17,[null,null,null]],[9,[null,null,null]],null]]]],[1,[[6,[null,null,null]],[2,[[5,[null,null,null]],[3,[null,null,null]],null]],null]]]]},{"tries":6,"known":5,"first":[15,[[48,[null,[16,[[224,[null,null,null,null]],[208,[null,null,null,null]],null,null]],[64,[[176,[null,null,null,null]],[112,[null,null,null,null]],null,null]],null]],[51,[[4,[[200,[null,null,null,null]],[196,[null,null,null,null]],null,null]],[20,[[3,[[64,[[168,[null,null,null,null]],[104,[null,null,null,null]],null,null]],[1,[[194,[null,null,null,null]],[193,[null,null,null,null]],null,null]],null,null]],[88,[[164,[null,null,null,null]],[100,[null,null,null,null]],[152,[null,null,null,null]],null]],[64,[[148,[null,null,null,null]],[84,[null,null,null,null]],null,null]],null]],[65,[[2,[[4,[[56,[null,null,null,null]],[52,[null,null,null,null]],null,null]],[16,[[162,[null,null,null,null]],[146,[null,null,null,null]],null,null]],null,null]],[82,[[161,[null,null,null,null]],[145,[null,null,null,null]],[98,[null,null,null,null]],null]],[16,[[97,[null,null,null,null]],[81,[null,null,null,null]],null,null]],null]],[1,[[50,[null,null,null,null]],[49,[null,null,null,null]],null,null]]]],[51,[[64,[[140,[null,null,null,null]],[76,[null,null,null,null]],null,null]],[65,[[2,[[16,[[44,[null,null,null,null]],[28,[null,null,null,null]],null,null]],[4,[[138,[null,null,null,null]],[134,[null,null,null,null]],null,null]],null,null]],[70,[[137,[null,null,null,null]],[133,[null,null,null,null]],[74,[null,null,null,null]],null]],[4,[[73,[null,null,null,null]],[69,[null,null,null,null]],null,null]],null]],[20,[[3,[null,[1,[[42,[null,null,null,null]],[41,[null,null,null,null]],null,null]],[64,[[131,[null,null,null,null]],[67,[null,null,null,null]],null,null]],null]],[25,[[38,[null,null,null,null]],[37,[null,null,null,null]],[26,[null,null,null,null]],null]],[1,[[22,[null,null,null,null]],[21,[null,null,null,null]],null,null]],null]],[16,[[35,[null,null,null,null]],[19,[null,null,null,null]],null,null]]]],[3,[null,[1,[[14,[null,null,null,null]],[13,[null,null,null,null]],null,null]],[4,[[11,[null,null,null,null]],[7,[null,null,null,null]],null,null]],null]]]]}];
const keysOf = bits => KEYS.filter((_, i) => bits >> i & 1);
/* The strategy as an agent would follow it: hand in `ways`; if not paid, go to next["unmet,extra"]. */
const step = (node, k) => { const ways = keysOf(node[0]), next = {}; node[1].forEach((x, met) => { if (x) next[(k - met) + "," + (ways.length - met)] = step(x, k); }); return { ways, next }; };
function fewest(k) {
  if (![1, 2, 3].includes(k)) throw new RangeError("fewest is worked out for 1, 2 and 3 ways");
  return { tries: TABLE[k].tries, known: TABLE[k].known, strategy: step(TABLE[k].first, k) };
}

module.exports = Object.freeze({ WAYS, draw, shape, plain, form, fewest });
