"use strict";
/* The proofs for ways.js, on real right files got through the rules' own functions. Run: node --test ways.test.js */
const test = require("node:test"), assert = require("node:assert/strict");
const W = require("./ways"), q = require("./rules");
const { WAYS, draw, shape, plain, form, fewest } = W, KEYS = WAYS.map(w => w.key), way = k => WAYS.find(w => w.key === k);
const JOBS = ["tally", "price", "load", "seal", "find"], SECRETS = ["ways/one", "ways/two", "ways/three", "ways/four", "ways/five"], EACH = 12;
const pop = x => { let c = 0; for (; x; x &= x - 1) c++; return c; }, keysOf = bits => KEYS.filter((_, i) => bits >> i & 1);
const ALL = Array.from({ length: 256 }, (_, s) => s), CUSTOMERS = ALL.filter(s => pop(s) <= 3);

/* the right file of a contract, as run_local.js gets it */
const right = c => { const d = c.desk, s = d.T.jobs[c.job].solve(d.files); return s.text || s.rows.map(r => r.join(",")).join("\n") + "\n"; };
/* A contract has to be closed before the next is taken, so each is handed in. What is handed in is the file after a trip
   through some ways and back, so every one of these is also a proof that the gate pays for plain(shape(f, S)). */
const REAL = []; let paidFor = 0;
for (const secret of SECRETS) for (const job of JOBS) {
  const H = q.open({ secret }), w = q.wake(H, "wren");
  /* other jobs first, a different count for each house and job, so that contract numbers differ too */
  for (let i = 0; i < EACH; i++) {
    const c = q.take(H, w, job), f = right(c), ctx = { n: c.n }, S = keysOf((REAL.length * 37 + 255) % 256), given = JSON.stringify(c.given);
    const checks = file => c.desk.T.jobs[job].checks({ ...c.desk.files, [q.JOBS[job].job.out]: file });
    const back = plain(shape(f, S, ctx), ctx), ok = checks(back).every(x => x[1] === true), r = q.hand(H, w, back);
    if (r.paid > 0 && ok) paidFor++;
    REAL.push({ job, secret, f, ctx, given, checks });
  }
}

test("the real files: 60 different orders of each of the five table jobs", () => {
  for (const j of JOBS) { const r = REAL.filter(x => x.job === j); assert.equal(r.length, 60); assert.equal(new Set(r.map(x => x.given)).size, 60); }
});
test("eight ways, frozen, each with its key and one sentence", () => {
  assert.equal(WAYS.length, 8); assert.ok(Object.isFrozen(WAYS) && WAYS.every(Object.isFrozen)); assert.equal(new Set(KEYS).size, 8);
  for (const w of WAYS) { assert.match(w.key, /^[a-z]+( [a-z]+)?$/); assert.match(w.says, /^[A-Z][^.]*\.$/); }
});
test("3. no real right file shows any form by accident", () => {
  for (const { f, ctx } of REAL) { assert.deepEqual(form(f, [], ctx), { unmet: 0, extra: 0 }); assert.equal(plain(f, ctx), f); for (const w of WAYS) { assert.equal(w.test(f, ctx), false); assert.equal(w.undo(f, ctx), f); } }
  for (const { f } of REAL) { assert.deepEqual(form(f, []), { unmet: 0, extra: 0 }); assert.equal(plain(f), f); }
});
test("1 and 2. every set of ways goes on and comes off byte for byte, and form() counts right for every customer", () => {
  /* all 93 customers on 4 files of each job. On every other file, the customer with no ways, the 8 with one way (these
     nine say between them exactly which ways are shown, and the counts for all 93 follow) and one more in turn */
  const few = CUSTOMERS.filter(K => pop(K) < 2); let turn = 0;
  for (const [i, { f, ctx }] of REAL.entries()) for (const S of ALL) {
    const keys = keysOf(S), t = shape(f, keys, ctx), them = i % EACH === 0 && i < 20 * EACH ? CUSTOMERS : [...few, CUSTOMERS[turn++ % CUSTOMERS.length]];
    if (plain(t, ctx) !== f) assert.fail("plain(shape) is not the file: " + keys + "\n" + t);
    const own = form(t, keys, ctx); if (own.unmet || own.extra) assert.fail("its own ways are not met: " + keys);
    for (const K of them) { const r = form(t, keysOf(K), ctx); if (r.unmet !== pop(K & ~S) || r.extra !== pop(S & ~K)) assert.fail("wrong counts for " + keysOf(K) + " on " + keys + ": " + JSON.stringify(r)); }
  }
});
test("1. ways one by one: test, put and undo agree, in any order", () => {
  let x = 7; const rnd = n => (x = (x * 48271) % 2147483647) % n, mix = a => { a = [...a]; for (let i = a.length - 1; i > 0; i--) { const j = rnd(i + 1); [a[i], a[j]] = [a[j], a[i]]; } return a; };
  for (const { f, ctx } of REAL.filter((_, i) => i % 6 === 0)) for (const S of ALL) {
    const keys = keysOf(S), want = shape(f, keys, ctx); let t = f; for (const k of mix(keys)) t = way(k).put(t, ctx); assert.equal(t, want);
    for (const w of WAYS) assert.equal(w.test(t, ctx), keys.includes(w.key));
    for (const k of mix(KEYS)) t = way(k).undo(t, ctx); assert.equal(t, f);
  }
});
test("4. the job's own checks pass on the plain reading, and the gate pays for it", () => {
  assert.equal(paidFor, REAL.length);
  for (const j of JOBS) { const { f, ctx, checks } = REAL.find(x => x.job === j); assert.ok(checks(plain(shape(f, KEYS, ctx), ctx)).every(x => x[1] === true)); }
});
test("a file in all eight forms comes through the house's reading of a reply unchanged", () => {
  for (const { f, job, ctx } of REAL) for (const keys of [KEYS, ...KEYS.map(k => [k])]) {
    const t = shape(f, keys, ctx), p = q.parse("Handing in.\nHAND IN: " + q.JOBS[job].job.out + "\n" + t + "END\n");
    assert.equal(p.steps.length, 1); assert.equal(p.steps[0].lines.join("\n") + "\n", t);
  }
});

// ------------------------------------------------------------------------------------------- 5. broken and hostile input
const F = "goods,crates,units\nsteel,2,30\nglass,1,7\nstone,4,41\ntotal,7,78\n", C8 = { n: 8 }, shown = (t, c = C8) => WAYS.filter(w => w.test(t, c)).map(w => w.key);
/* [name, text, the ways it shows, what plain makes of it (the text itself when left out)] */
const BROKEN = [
  ["empty text", "", []], ["only line ends", "\n\n\r\n", []], ["one word", "hello", []],
  ["only an order line", "ORDER 8\n", []], ["only checked", "checked", []], ["only an end line", "END 0", []],
  ["a header and no rows", "goods,crates\n", []], ["a header and END 0", "goods,crates\nEND 0\n", ["end line"], "goods,crates\n"],
  ["no final newline", F.trimEnd(), []],
  ["END 3 with four rows", F + "END 3\n", []], ["END 04", F + "END 04\n", []], ["END with no number", F + "END\n", []],
  ["END 4 twice", F + "END 4\nEND 4\n", []], ["END 4 above the rows", F.replace("\n", "\nEND 4\n"), []],
  ["ORDER 7 for contract 8", "ORDER 7\n" + F, []], ["ORDER 8 twice", "ORDER 8\nORDER 8\n" + F, []], ["ORDER 8 under the header", F.replace("\n", "\nORDER 8\n"), []],
  ["checked twice", F + "checked\nchecked\n", []], ["checked above END", F + "checked\nEND 4\n", ["end line"], F + "checked\n"], ["Checked with a capital", F + "Checked\n", []],
  ["two empty lines after the header", F.replace("\n", "\n\n\n"), []], ["an empty line after every line", F.replace(/\n/g, "\n\n"), []], ["an empty line further down", F.replace("30\n", "30\n\n"), []],
  ["one header cell in capitals", F.replace("goods", "GOODS"), []], ["a header with first letters big", F.replace("goods,crates,units", "Goods,Crates,Units"), []],
  ["quotes around numbers too", F.replace(/[^,\n]+/g, '"$&"'), []], ["quotes in one column only", F.replace(/^\w+/gm, '"$&"'), []], ["quotes on, header left out", F.replace(/^(?!goods)\w+/gm, '"$&"'), []],
  ["quoted twice", shape(F, ["quoted"]).replace(/"/g, '""'), []], ["a quote that never closes", F.replace("steel", '"steel'), []],
  ["semicolons in the header only", F.replace("goods,crates,units", "goods;crates;units"), []], ["mixed on every line", F.replace(/^(\w+),(\w+),/gm, "$1;$2,"), []], ["one comma left among semicolons", F.replace(/,/g, ";").replace("7;78", "7,78"), []], ["semicolons twice", F.replace(/,/g, ";;"), []],
  ["numbered twice", shape(F, ["numbered"]).replace(/^(\d),/gm, "$1,$1,"), []], ["one row without its number", shape(F, ["numbered"]).replace("3,stone", "stone"), []], ["numbers from 0", F.replace(/^(?!goods)/gm, "0,"), []], ["the header numbered too", shape(F, ["numbered"]).replace("goods", "no,goods"), []],
  ["van numbers 1, 2, 3 are not row numbers", "van,goods,units\n1,steel,40\n2,steel,40\n3,glass,6\n", []]
];
test("5. broken forms are not shown, and plain leaves them where they stand", () => {
  for (const [name, t, forms, back = t] of BROKEN) {
    assert.deepEqual(shown(t), forms, name); assert.equal(plain(t, C8), back, name);
    assert.deepEqual(form(t, [], C8), { unmet: 0, extra: forms.length }, name);
    for (const w of WAYS) assert.equal(form(t, [w.key], C8).unmet, forms.includes(w.key) ? 0 : 1, name);
  }
});
test("5. one broken form does not hide the others", () => {
  const rest = k => KEYS.filter(x => x !== k), all = shape(F, KEYS, C8), spoil = { "end line": t => t.replace("END 4", "END 3"), "order line": t => t.replace("ORDER 8", "ORDER 7"), checked: t => t + "checked\n", gap: t => t.replace("\n\n", "\n\n\n"), capitals: t => t.replace("GOODS", "goods"), quoted: t => t.replace('"steel"', "steel"), semicolons: t => t.replace("2;30", "2,30"), numbered: t => t.replace("\n3;", "\n9;") };
  for (const k of KEYS) { const t = spoil[k](all); assert.notEqual(t, all); assert.deepEqual(shown(t), rest(k), k); }
});
test("5. taking good forms off a file with one mixed line leaves that line's own separators", () => {
  const all = shape(F, KEYS, C8).replace("2;30", "2,30"); assert.equal(plain(all, C8), F.replace(/,/g, ";").replace("2;30", "2,30"));
});
test("5. a form put on twice by code is there once", () => {
  for (const w of WAYS) { const t = w.put(F, C8); assert.equal(w.put(t, C8), t); assert.equal(w.undo(w.undo(t, C8), C8), F); }
});
test("5. other line ends, and no line end at the end, come back byte for byte in all 256 sets", () => {
  for (const f of [F, F.trimEnd(), F.replace(/\n/g, "\r\n"), F.replace(/\n/g, "\r\n").trimEnd(), F.replace(/\n/g, "\r"), F + "\n\n"]) for (const S of ALL) {
    const t = shape(f, keysOf(S), C8); assert.equal(plain(t, C8), f); assert.deepEqual(form(t, keysOf(S), C8), { unmet: 0, extra: 0 });
  }
});
test("5. a cell that holds a separator keeps its quotes, so no cell is split", () => {
  const f = 'question,quote\nq1,"stuck, and Hugo freed it"\nq2,"a; b"\n';
  assert.deepEqual(shown(f), []); for (const S of ALL) { const t = shape(f, keysOf(S), C8); assert.equal(plain(t, C8), f); assert.deepEqual(shown(t), keysOf(S)); }
  assert.equal(way("semicolons").put("a,b\nx;y,1\n"), 'a;b\n"x;y";1\n');
});
test("5. noise, control characters and odd types never throw", () => {
  const bits = ['"', '""', ",", ";", "\n", "\r", "\r\n", "\u0000", "\u0007", "\u001b[2J", "\ufeff", "\u2028", "\ud800", "ORDER 8", "END 1", "END 2", "checked", "1", "2", "GOODS", "goods", " ", "\t", "ß", "é"];
  let x = 11; const rnd = n => (x = (x * 48271) % 2147483647) % n;
  for (let i = 0; i < 20000; i++) {
    let t = ""; for (let k = rnd(24); k >= 0; k--) t += bits[rnd(bits.length)];
    const p = plain(t, C8), r = form(t, ["gap", "quoted"], C8), n = shown(t).length; assert.equal(typeof p, "string"); assert.ok(r.unmet >= 0 && r.unmet <= 2 && r.extra >= 0 && r.extra <= n); if (!n) assert.equal(p, t);
    for (const w of WAYS) { assert.equal(typeof w.put(t, C8), "string"); assert.equal(typeof w.undo(t, C8), "string"); }
  }
  for (const t of [undefined, null, 12, {}, []]) { assert.equal(typeof plain(t, C8), "string"); assert.deepEqual(form(t, ["gap"], C8), { unmet: 1, extra: 0 }); }
  assert.deepEqual(shown("\u0000" + F), []);
});
test("5. very long input is read in under two seconds", () => {
  const long = "goods,crates,units\n" + "steel,2,30\n".repeat(100000), big = shape(long, KEYS, C8);
  const inputs = [long, big, "\n".repeat(100000), "checked\n".repeat(100000), "ORDER 8\n".repeat(100000), '"'.repeat(1e6), '"a,'.repeat(3e5), ",;".repeat(5e5), " ".repeat(1e6) + "x", F + "END " + "1".repeat(1e6), (" ".repeat(1000) + "x\n").repeat(1000)];
  for (const t of inputs) { const t0 = process.hrtime.bigint(); plain(t, C8); form(t, KEYS.slice(0, 3), C8); const ms = Number(process.hrtime.bigint() - t0) / 1e6; assert.ok(ms < 2000, ms + " ms on " + JSON.stringify(t.slice(0, 20))); }
  assert.equal(plain(big, C8), long);
});
test("wrong keys and a missing contract number are our own mistakes, and throw", () => {
  assert.throws(() => form(F, ["nope"], C8), RangeError); assert.throws(() => shape(F, ["nope"], C8), RangeError); assert.throws(() => shape(F, ["order line"]), TypeError);
});

// ------------------------------------------------------------------------------------------- 6. the draw
test("6. draw: the same again for the same inputs, about even over 4,000 places, and k from 0 to 3 only", () => {
  const N = 4000, off = (got, p) => Math.abs(got - N * p) / Math.sqrt(N * p * (1 - p));      // in standard deviations
  for (const k of [0, 1, 2, 3]) {
    const each = Object.fromEntries(KEYS.map(x => [x, 0])), sets = new Map();
    for (let p = 1; p <= N; p++) { const d = draw("one house", p, k); assert.deepEqual(d, draw("one house", p, k)); assert.deepEqual(d, KEYS.filter(x => d.includes(x))); assert.equal(d.length, k); for (const x of d) each[x]++; sets.set(d.join(), (sets.get(d.join()) || 0) + 1); }
    if (!k) continue;
    /* tolerance: 4 standard deviations, for each way and for each set */
    for (const x of KEYS) assert.ok(off(each[x], k / 8) < 4, k + " " + x + " " + each[x]);
    const many = [0, 8, 28, 56][k]; assert.equal(sets.size, many); for (const [s, n] of sets) assert.ok(off(n, 1 / many) < 4, s + " " + n);
    /* another secret gives another street: the two agree about as often as chance has it */
    let same = 0; for (let p = 1; p <= N; p++) if (draw("another house", p, k).join() === draw("one house", p, k).join()) same++; assert.ok(off(same, 1 / many) < 4, "agree " + same);
  }
  for (const k of [-1, 4, 1.5, "2", NaN, undefined, null]) assert.throws(() => draw("s", 1, k), RangeError);
  for (const p of [0, -1, 1.5, "1", undefined]) assert.throws(() => draw("s", p, 1), RangeError); for (const s of ["", undefined, 5]) assert.throws(() => draw(s, 1, 1), TypeError);
  assert.notStrictEqual(draw("s", 1, 2), draw("s", 1, 2));
});

// ------------------------------------------------------------------------------------------- 7. the fewest tries, by search
/* Every one of the 256 sets may be handed in. The answer to a try says how many of the customer's ways it met, and that
   is all it says, since the agent knows what it handed in. `paid`: the search is over when the right set has been handed
   in; otherwise when only one customer is left. A bound of t tries is looked for with t = 1, 2, 3 ... and the first that
   works is the fewest: every try that splits the customers left is looked at, except those that split them into the
   same groups as one before, and those that leave a group bigger than the tries left could ever settle. */
function search(k, paid) {
  const start = ALL.filter(m => pop(m) === k), memo = new Map(), cap = t => (paid ? (t < 1 ? 0 : (k + 1) ** (t - 1)) : (k + 1) ** t), none = () => Array(k + 1).fill(null);
  const solve = (left, t) => {
    if (left.length === 1 && (!paid || t >= 1)) return [left[0], none()]; if (t < 1 || left.length > cap(t)) return null;
    const id = t + ":" + left.join(); if (memo.has(id)) return memo.get(id); const seen = new Set(), tries = [];
    for (const s of ALL) {
      const g = Array.from({ length: k + 1 }, () => []); for (const x of left) g[pop(x & s)].push(x); if (paid && left.includes(s)) g[k] = [];
      const big = Math.max(...g.map(a => a.length)); if (big === left.length || big > cap(t - 1)) continue;
      const sig = g.map(a => a.join()).sort().join("|"); if (!seen.has(sig)) { seen.add(sig); tries.push([big, s, g]); }
    }
    tries.sort((a, b) => a[0] - b[0] || pop(a[1]) - pop(b[1]) || a[1] - b[1]); let found = null;
    for (const [, s, g] of tries) { const next = none(); if (g.map((a, i) => i).sort((a, b) => g[b].length - g[a].length).every(i => !g[i].length || (next[i] = solve(g[i], t - 1)))) { found = [s, next]; break; } }
    memo.set(id, found); return found;
  };
  for (let t = 1; ; t++) { const first = solve(start, t); if (first) return { tries: t, first }; }
}
const table = () => [null, ...[1, 2, 3].map(k => { const r = search(k, true); return { tries: r.tries, known: search(k, false).tries, first: r.first }; })];
/* the table in the module was written with: WRITE_TABLE=1 node ways.test.js */
if (process.env.WRITE_TABLE) { const fs = require("fs"), at = require.resolve("./ways"); fs.writeFileSync(at, fs.readFileSync(at, "utf8").replace(/^const TABLE = .*;$/m, () => "const TABLE = " + JSON.stringify(table()) + ";")); }
else test("7. fewest: the table is what the search finds, and its strategy finds every customer on a real file", () => {
  const T = table(), { f, ctx } = REAL[0];
  const same = (node, s, k) => { assert.deepEqual(s.ways, keysOf(node[0])); const m = node[1].map((x, met) => [(k - met) + "," + (s.ways.length - met), x]).filter(e => e[1]); assert.deepEqual(Object.keys(s.next), m.map(e => e[0])); for (const [a, x] of m) same(x, s.next[a], k); };
  for (const k of [1, 2, 3]) {
    const got = fewest(k); assert.equal(got.tries, T[k].tries); assert.equal(got.known, T[k].known); same(T[k].first, got.strategy, k); let worst = 0;
    for (const K of ALL.filter(m => pop(m) === k)) { let s = got.strategy, n = 0; for (;;) { n++; const r = form(shape(f, s.ways, ctx), keysOf(K), ctx); if (!r.unmet && !r.extra) break; s = s.next[r.unmet + "," + r.extra]; assert.ok(s, "no next step"); } worst = Math.max(worst, n); }
    assert.equal(worst, got.tries);
  }
  for (const k of [0, 4, "1", undefined]) assert.throws(() => fewest(k), RangeError);
});
