"use strict";
/* The proofs for feed.js, on the book of the twenty lives (runs/ways-20-lives). Run: node --test feed.test.js */
const test = require("node:test"), assert = require("node:assert/strict");
const fs = require("fs"), path = require("path"), crypto = require("crypto");
const F = require("./feed"), T = require("./tell"), chain = require("../../vendor/styxx-ledger/chain"), V = require("../../vendor/styxx-ledger/verify");
const RUN = path.join(__dirname, "runs", "ways-20-lives"), BYTES = fs.readFileSync(path.join(RUN, "book.jsonl")), TEXT = BYTES.toString("utf8");
const ROWS = TEXT.split("\n").filter(Boolean), LINES = ROWS.map(r => JSON.parse(r)), node = b => crypto.createHash("sha256").update(b).digest("hex");
const withRow = (i, row) => ROWS.map((r, k) => (k === i ? row : r)).join("\n") + "\n";
/* the book with its last line changed and hashed again, so that only the rule in question is broken */
const lastAs = change => { const e = JSON.parse(ROWS[ROWS.length - 1]); change(e); delete e.entry_id; e.entry_id = F.sha256(F.jcs(e)); return withRow(ROWS.length - 1, F.jcs(e)); };
/* the book under another heading, with every line after it chained again */
const headAs = change => {
  const h = JSON.parse(ROWS[0]); change(h); let prev = F.sha256("styxx.ledger/log/v1\n" + F.jcs(h)); const out = [F.jcs(h)];
  for (const l of LINES.slice(1)) { const e = Object.assign({}, l, { prev }); delete e.entry_id; e.entry_id = F.sha256(F.jcs(e)); prev = e.entry_id; out.push(F.jcs(e)); }
  return out.join("\n") + "\n";
};
const ledger = bytes => V.verifyBytesSync(typeof bytes === "string" ? Buffer.from(bytes, "utf8") : bytes).ok;

test("sha256: the page's own arithmetic gives what node gives, at every length round a block's edge and on letters of more than one byte", () => {
  for (const n of [0, 1, 3, 54, 55, 56, 57, 63, 64, 65, 119, 120, 127, 128, 129, 1000]) { const s = "a".repeat(n); assert.equal(F.sha256(s), node(s), "length " + n); }
  for (const s of ["abc", "“Three plain loads for customer 3.”", "ü→€ 𝄞 the quarters", TEXT]) assert.equal(F.sha256(s), node(Buffer.from(s, "utf8")));
  assert.equal(F.sha256(new Uint8Array([0, 255, 128, 10])), node(Buffer.from([0, 255, 128, 10])));
});

test("the chain: every line of the book hashes to its own name by the ledger's rule, and the heading's digest is the ledger's", () => {
  assert.equal(F.sha256("styxx.ledger/log/v1\n" + F.jcs(LINES[0])), chain.headerDigest(LINES[0]));
  for (const e of LINES.slice(1)) { assert.equal(F.sha256(F.jcs(e, "entry_id")), chain.entryId(e), "line " + e.seq); assert.equal(chain.entryId(e), e.entry_id); }
  ROWS.forEach((r, i) => assert.equal(F.jcs(LINES[i]), r, "line " + i + " is in the one form"));
});

test("check: the book of the twenty lives holds, as text and as bytes, with 563 lines, and its head is the last line's hash", () => {
  for (const r of [F.check(TEXT), F.check(new Uint8Array(BYTES))]) {
    assert.deepEqual(r.bad, []); assert.equal(r.ok, true); assert.equal(r.lines, 563); assert.equal(r.entries, 562); assert.equal(r.day_checked, true);
    assert.equal(r.head, LINES[LINES.length - 1].entry_id); assert.equal(r.header, LINES[1].prev);
  }
});

test("check: one changed letter in a line's words is found, on that line", () => {
  const i = LINES.findIndex(e => e.kind === "sleep"), e = Object.assign({}, LINES[i], { words: LINES[i].words + "!" });
  const r = F.check(withRow(i, F.jcs(e)));
  assert.equal(r.ok, false); assert.deepEqual(r.bad, [{ line: i, why: "its hash is not the hash of its words" }]);
});

test("check: a line rewritten with a hash of its own is found on the line after it, which no longer names it", () => {
  const i = LINES.findIndex(e => e.kind === "move" && e.why === "the pool's levy"), e = Object.assign({}, LINES[i], { credit: 1 }); delete e.entry_id;
  e.entry_id = F.sha256(F.jcs(e));
  const r = F.check(withRow(i, F.jcs(e)));
  assert.equal(r.ok, false); assert.deepEqual(r.bad, [{ line: i + 1, why: "it does not name the line before it" }]);
});

test("check: words added to a line under the key __proto__, with no hash changed, are found on that line", () => {
  for (const added of ['"words nobody hashed"', '{"a":1}']) {
    const book = withRow(20, '{"__proto__":' + added + "," + ROWS[20].slice(1)), r = F.check(book);
    assert.equal(r.ok, false); assert.deepEqual(r.bad, [{ line: 20, why: "its hash is not the hash of its words" }]); assert.equal(ledger(book), false);
  }
});

test("check: two lines in each other's place, a line that is not in the one form, and a carriage return are each found", () => {
  const swapped = ROWS.slice(); [swapped[40], swapped[41]] = [swapped[41], swapped[40]];
  const a = F.check(swapped.join("\n") + "\n"); assert.equal(a.ok, false); assert.ok(a.bad.some(b => b.line === 40 && b.why === "its number is not its place"));
  const spaced = F.check(withRow(7, JSON.stringify(LINES[7], null, 1).replace(/\n/g, ""))); assert.equal(spaced.ok, false);
  assert.ok(spaced.bad.some(b => b.line === 7 && b.why === "its bytes are not in the one form a line may have"));
  const cr = F.check(TEXT.replace(/\n/g, "\r\n")); assert.equal(cr.ok, false); assert.ok(cr.bad.some(b => b.why === "the bytes hold a carriage return"));
  assert.equal(F.check("").ok, false); assert.equal(F.check("not a book\n").ok, false);
});

test("check: given bytes, a byte that is not utf-8 is refused, and so is a byte order mark, as bytes and as text", () => {
  const torn = Buffer.from(BYTES); torn[torn.length - 20] = 0xff;
  const r = F.check(new Uint8Array(torn)); assert.equal(r.ok, false); assert.equal(r.bad[0].why, "the bytes are not utf-8"); assert.equal(ledger(torn), false);
  const marked = Buffer.concat([Buffer.from([0xef, 0xbb, 0xbf]), BYTES]);
  assert.equal(F.check(new Uint8Array(marked)).ok, false); assert.equal(F.check("\ufeff" + TEXT).ok, false); assert.equal(ledger(marked), false);
});

test("check and the ledger's own reader: both pass the kept book, and both refuse each of twelve books that break one of the ledger's plainer rules with every hash right", () => {
  assert.equal(ledger(BYTES), true); assert.equal(F.check(BYTES).ok, true);
  const wrong = {
    "a kind the heading does not declare": lastAs(e => { e.kind = "zzz"; }),
    "a day that is not its timestamp's day": lastAs(e => { e.day = "2000-01-01"; }),
    "no timestamp": lastAs(e => { delete e.timestamp; }),
    "a line of another schema": lastAs(e => { e.schema = "styxx.ledger/entry/v0"; }),
    "a number that is not whole": lastAs(e => { e.x = 1.5; }),
    "a number past two to the 53rd": lastAs(e => { e.x = 2 ** 53 + 2; }),
    "a key that is not in plain letters": lastAs(e => { e["é"] = 1; }),
    "half of a letter pair": lastAs(e => { e.x = "\ud800"; }),
    "a value nested 40 deep": lastAs(e => { let v = 1; for (let k = 0; k < 40; k++) v = [v]; e.x = v; }),
    "a heading of another schema": headAs(h => { h.schema = "styxx.ledger/log/v0"; }),
    "a heading with no list of kinds": headAs(h => { delete h.kinds; }),
    "a heading whose kinds lack started": headAs(h => { h.kinds = h.kinds.filter(k => k !== "started"); }),
  };
  assert.equal(Object.keys(wrong).length, 12);
  for (const [name, book] of Object.entries(wrong)) { assert.equal(ledger(book), false, "the ledger's reader on " + name); assert.equal(F.check(book).ok, false, "check on " + name); }
});

test("check and the ledger's own reader: a heading with a key more passes both, and a blank line passes the ledger's reader and is refused by check, which is the stricter", () => {
  const more = headAs(h => { h.more = 1; }); assert.equal(ledger(more), true); assert.equal(F.check(more).ok, true);
  const blank = ROWS.slice(0, 50).join("\n") + "\n\n" + ROWS.slice(50).join("\n") + "\n"; assert.equal(ledger(blank), true); assert.equal(F.check(blank).ok, false);
});

test("check: a book cut short at the end still holds, and only a kept head or count of lines tells: this is what the chain cannot see", () => {
  const short = ROWS.slice(0, 300).join("\n") + "\n", r = F.check(short);
  assert.equal(r.ok, true); assert.equal(r.lines, 300); assert.notEqual(r.head, F.check(TEXT).head); assert.equal(r.head, LINES[299].entry_id);
});

test("feed: the counts are the book's: 20 lives, 57 orders taken, 77 files handed in, 43 paid, 34 sent back, 774000 in the pool", () => {
  const f = F.feed(TEXT), t = f.totals;
  assert.equal(f.schema, "quarters.feed/v1"); assert.equal(f.book.chain_holds, true); assert.equal(f.book.lines, 563); assert.equal(f.book.sha256, node(Buffer.from(TEXT, "utf8")));
  assert.deepEqual([t.lives, t.contracts, t.handed_in, t.paid, t.sent_back, t.pool], [20, 57, 77, 43, 34, 774000]);
  assert.deepEqual(f.agents, ["ash", "birch", "cedar", "dune"]);
  assert.deepEqual(f.customers.map(k => [k.id, k.name, k.ways]), [[1, "shop", 2], [2, "mill", 1], [3, "yard", 0], [4, "dock", 3]]);
  assert.deepEqual(f.left_out, { order: 57, terms: 57, seal: 25 });
  assert.equal(f.beats.length, 562 - 57 - 57 - 25);
  for (const a of f.agents) assert.equal(t.by_agent[a].lives, 5);
  assert.equal(Object.values(t.by_agent).reduce((s, a) => s + a.paid, 0), 43); assert.equal(Object.values(t.by_agent).reduce((s, a) => s + a.paid + a.not_paid, 0), 57);
  const gate = LINES.filter(e => e.kind === "move" && e.from === "the gate").reduce((s, e) => s + e.credit, 0);
  assert.equal(Object.values(t.by_agent).reduce((s, a) => s + a.earned, 0), gate);
  assert.deepEqual(F.feed(new Uint8Array(BYTES)), f);
});

test("feed: a file that was held and then paid by a later word at the gate counts as paid: on two kept books that have such files, paid is the number of contracts closed paid", () => {
  for (const [run, n] of [["7b-lives-seeded", 46], ["v2-7b-lives-seeded", 43]]) {
    const text = fs.readFileSync(path.join(__dirname, "runs", run, "book.jsonl"), "utf8"), L = text.split("\n").filter(Boolean).slice(1).map(r => JSON.parse(r)), f = F.feed(text);
    const later = L.filter(e => e.kind === "decision" && e.paid > 0).length; assert.ok(later > 0, run + " has a file paid by a later word");
    assert.equal(f.book.chain_holds, true); assert.equal(f.totals.paid, n); assert.equal(f.totals.paid, L.filter(e => e.kind === "closed" && e.paid > 0).length);
    assert.equal(f.totals.paid, L.filter(e => e.kind === "crossing" && e.decision === "pay").length + later);
  }
});

test("feed: every beat is one line of the book, in order, with the sentence tell.js gives for that line and only fields from a fixed list", () => {
  const f = F.feed(TEXT), said = new Map(T.told(TEXT).map(r => [r.seq, r.says]));
  const MAY = new Set(["seq", "kind", "line", "who", "life", "as", "purse", "stake", "calls", "wake", "contract", "customer", "customer_name", "job", "pays", "ways", "order", "attempt", "decision", "paid", "why",
    "on", "word", "tries", "words", "by", "founder", "dues", "room", "rewrite", "for", "act", "lesson", "bond", "state", "lost", "made_good", "taken_back", "words_over", "letters", "rent", "what", "proposal", "key", "was", "becomes",
    "costs_the_pool", "from", "to", "units", "supply", "rate"]);
  let last = 0;
  for (const b of f.beats) {
    assert.ok(b.seq > last, "in order"); last = b.seq; const e = LINES[b.seq];
    assert.equal(e.seq, b.seq); assert.equal(e.kind, b.kind); assert.ok(!F.LEFT_OUT.includes(b.kind)); assert.equal(b.line, said.get(b.seq)); assert.ok(b.line.length > 0);
    for (const k of Object.keys(b)) assert.ok(MAY.has(k), "a beat of kind " + b.kind + " carries " + k);
  }
  for (const b of f.beats.filter(x => x.kind === "crossing")) { assert.equal(typeof b.contract, "number"); assert.equal(LINES[b.seq].from, b.who); }
  for (const b of f.beats.filter(x => x.kind === "decision")) { assert.equal(LINES[b.on].kind, "crossing"); assert.equal(LINES[b.on].from, b.who); }
  for (const b of f.beats.filter(x => x.kind === "move")) assert.equal(b.units, LINES[b.seq].credit);
  for (const b of f.beats.filter(x => x.kind === "lesson")) assert.equal(b.state, LINES[b.seq].state);
});

test("feed: the moves of the feed, added up beat by beat, end with the pool the book ends with, and touch every account the feed lists and no other", () => {
  const f = F.feed(TEXT), bal = {};
  for (const b of f.beats) if (b.kind === "move") { bal[b.from] = (bal[b.from] || 0) - b.units; bal[b.to] = (bal[b.to] || 0) + b.units; }
  assert.equal(bal["the pool"], 774000); assert.deepEqual(Object.keys(bal).sort(), f.accounts.slice().sort());
});

test("feed: what is left in each customer's till, counted as what it paid in less what the gate paid for its orders, is what the house itself holds at the end", () => {
  const f = F.feed(TEXT), H = JSON.parse(fs.readFileSync(path.join(RUN, "house.json"), "utf8")), left = {};
  for (const k of f.customers) left[k.name] = k.paid_in;
  for (const b of f.beats) if (b.kind === "move" && b.from === "the gate") { assert.equal(typeof b.customer_name, "string"); assert.equal(typeof b.customer, "number"); left[b.customer_name] -= b.units; }
  assert.deepEqual(left, Object.fromEntries(H.q.cap.till.map(k => [k.by, k.n])));
  assert.deepEqual(left, { shop: 1900000, mill: 80000, yard: 780000, dock: 1620000 });
});

test("feed: the kept feed of the run is what feed.js writes from the kept book, byte for byte, and it is the same every time", () => {
  const out = F.write(F.feed(TEXT));
  assert.equal(out, F.write(F.feed(TEXT))); assert.deepEqual(JSON.parse(out), JSON.parse(JSON.stringify(F.feed(TEXT))));
  assert.equal(fs.readFileSync(path.join(RUN, "feed.json"), "utf8"), out);
});

test("feed: every kind of line this book holds is one feed.js knows or leaves out on purpose, and a kind it does not know still gives a beat with its sentence", () => {
  const kinds = new Set(LINES.slice(1).map(e => e.kind));
  for (const k of kinds) assert.ok(F.KNOWN.includes(k) || F.LEFT_OUT.includes(k), k);
  const spare = LINES[0].kinds.find(k => !F.KNOWN.includes(k) && !F.LEFT_OUT.includes(k)); assert.equal(typeof spare, "string");
  const e = Object.assign({}, LINES[LINES.length - 1]); delete e.entry_id; e.kind = spare; e.seq = LINES.length; e.prev = LINES[LINES.length - 1].entry_id; e.entry_id = F.sha256(F.jcs(e));
  const f = F.feed(TEXT + F.jcs(e) + "\n"), b = f.beats[f.beats.length - 1];
  assert.equal(f.book.chain_holds, true); assert.equal(b.kind, spare); assert.equal(b.line, T.tell(e));
});

test("words: the 140 texts the four agents wrote in the house are given whole, each as the book holds it, with who wrote it and in which of its lives", () => {
  const w = F.words(BYTES), by = k => w.words.filter(x => x.kind === k).length;
  assert.equal(w.schema, "quarters.words/v1"); assert.equal(w.book.chain_holds, true); assert.equal(w.book.head, LINES[LINES.length - 1].entry_id); assert.equal(w.count, 140); assert.equal(w.words.length, 140);
  assert.deepEqual([by("last words"), by("a note kept for its next life"), by("a lesson taught"), by("said with a file at the gate")], [20, 39, 4, 77]);
  const FIELD = { sleep: ["words", "who"], keep: ["text", "who"], lesson: ["text", "by"], crossing: ["note", "from"] }, life = {}; let i = 0;
  for (const e of LINES.slice(1)) {
    if (e.kind === "wake") life[e.who] = e.life; const f = FIELD[e.kind]; if (!f || typeof e[f[0]] !== "string" || !e[f[0]]) continue;
    const x = w.words[i++]; assert.deepEqual(Object.keys(x), ["seq", "who", "life", "kind", "text"]);
    assert.equal(x.seq, e.seq); assert.equal(x.text, e[f[0]]); assert.equal(x.who, e[f[1]]); assert.equal(x.life, life[e[f[1]]]); assert.ok(x.life >= 1 && x.life <= 5);
  }
  assert.equal(i, 140); assert.deepEqual([...new Set(w.words.map(x => x.who))].sort(), ["ash", "birch", "cedar", "dune"]);
  for (const e of LINES.filter(l => l.kind === "keep")) assert.equal(node(Buffer.from(e.text, "utf8")), e.sha256, "a kept note is whole: its hash is the one its line names");
  assert.equal(fs.readFileSync(path.join(RUN, "words.json"), "utf8"), F.writeWords(w)); assert.deepEqual(JSON.parse(F.writeWords(w)), JSON.parse(JSON.stringify(w)));
});
