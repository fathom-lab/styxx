"use strict";
/* feed.js: a house's book as a list of beats, for a page to play.

     node feed.js runs/NAME/book.jsonl             the feed, as JSON (runs/NAME/feed.json is this output, kept)
     node feed.js runs/NAME/book.jsonl --check     whether the chain of the book holds, and nothing else
     node feed.js runs/NAME/book.jsonl --words     what the agents themselves wrote (runs/NAME/words.json, kept)

   A beat is one line of the book that a watcher can see happen: a wake, an order taken, a file handed in at the gate,
   the gate's word, units moving, a note kept, a lesson taught, a proposal, a sleep with its last words. A beat carries
   the book's own line number (seq), the few fields a page needs to draw it, and the sentence tell.js gives for that
   line. A beat's sentence says no more than its line does, and the feed adds no reason of its own for anything an
   agent did. A few fields are carried over from the take or the hand-in a line belongs to: the contract and customer
   of a file handed in, who handed in the file a decision is about, and the customer whose order the gate paid for
   (customer, customer_name), so that a page can take the units out of that customer's till. The book writes such a
   move as from "the gate", and the till is the house's to keep.
   Three kinds of line are not beats, because a watcher sees them as part of the take that follows or not at all:
   order and terms (the customer's files and what the agent is asked) and seal (the hash of the house's state).
   `left_out` counts them. No beat carries a file or a gate record. The words of a note or a lesson are in a beat only
   as far as tell.js quotes them in its sentence.

   words(bytes or text) gives the texts the agents themselves wrote, where the book holds them whole: the words left
   at the end of a life, a note kept for the next life, a lesson taught, and what was said with a file at the gate.
   Each comes with its line number, who wrote it and in which of its lives. None of it is the house's wording, and
   nothing is cut or mended: a page that shows them shows what an agent wrote, mistakes and all.

   check(bytes or text) works the chain out again: the heading's digest, each line's own hash, that each line names
   the one before it, that its number is its place, and that its bytes are in the one form a line may have. It also
   holds the book to the ledger's plainer rules: the heading's schema and its list of kinds; each line's schema, a
   kind the heading declares, and a day that is its timestamp's day (only when the book keeps time in UTC: day_checked
   says so); whole numbers only; keys in plain letters; no half of a letter pair standing alone; nothing nested deeper
   than 32. Given bytes, it refuses bytes that are not utf-8, and a byte order mark. In a page it needs nothing but
   this file: its own sha256, no library.
   What it cannot tell: whether the house followed its rules (audit in rules.js does that, on the house); whether
   lines are missing at the end (a book cut short still holds: keep the head or the count of lines); or whether
   somebody rewrote the whole book and worked out new hashes. The ledger's own reader (vendor/styxx-ledger/verify.js)
   is the reference. check is a second, smaller reader. Where the two differ, check is the stricter one: it refuses a
   blank line, which the ledger's reader passes over, and it cannot read a book with lines withheld. STATUS.md says
   what it was tried on.

   The same file runs under node and in a page. In a page, check and words need nothing but this file. feed needs
   tell.js, which is a node module: make the feed with node and let the page read feed.json. Nothing here is needed
   by the rules. */

(function (root, make) {
  if (typeof module === "object" && module && module.exports) { module.exports = make(require("./tell")); if (require.main === module) cli(module.exports); }
  else root.QuartersFeed = make(root.QuartersTell || null);

  function cli(F) {
    const a = process.argv.slice(2), file = a.find(x => !x.startsWith("--"));
    if (!file) { console.error("node feed.js BOOK.jsonl [--check]"); process.exit(2); }
    const bytes = new Uint8Array(require("fs").readFileSync(file));
    if (a.includes("--check")) { const r = F.check(bytes); process.stdout.write(JSON.stringify(r, null, 1) + "\n"); process.exit(r.ok ? 0 : 1); }
    if (a.includes("--words")) { process.stdout.write(F.writeWords(F.words(bytes))); return; }
    process.stdout.write(F.write(F.feed(bytes)));
  }
})(typeof self !== "undefined" ? self : this, function (T) {
  /* sha256 of bytes, as 64 lowercase hex. Plain arithmetic, so that the page needs no library and no secure context. */
  const K = [0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2];
  const utf8 = s => new TextEncoder().encode(String(s));
  function sha256(bytes) {
    if (typeof bytes === "string") bytes = utf8(bytes);
    const l = bytes.length, n = ((l + 9 + 63) >> 6) << 6, m = new Uint8Array(n), dv = new DataView(m.buffer), w = new Uint32Array(64);
    m.set(bytes); m[l] = 0x80; dv.setUint32(n - 8, Math.floor(l / 0x20000000)); dv.setUint32(n - 4, (l << 3) >>> 0);
    const h = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
    for (let o = 0; o < n; o += 64) {
      for (let i = 0; i < 16; i++) w[i] = dv.getUint32(o + i * 4);
      for (let i = 16; i < 64; i++) { const x = w[i - 15], y = w[i - 2]; w[i] = (w[i - 16] + ((x >>> 7 | x << 25) ^ (x >>> 18 | x << 14) ^ (x >>> 3)) + w[i - 7] + ((y >>> 17 | y << 15) ^ (y >>> 19 | y << 13) ^ (y >>> 10))) >>> 0; }
      let a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], k = h[7];
      for (let i = 0; i < 64; i++) {
        const t1 = (k + ((e >>> 6 | e << 26) ^ (e >>> 11 | e << 21) ^ (e >>> 25 | e << 7)) + ((e & f) ^ (~e & g)) + K[i] + w[i]) >>> 0;
        const t2 = (((a >>> 2 | a << 30) ^ (a >>> 13 | a << 19) ^ (a >>> 22 | a << 10)) + ((a & b) ^ (a & c) ^ (b & c))) >>> 0;
        k = g; g = f; f = e; e = (d + t1) >>> 0; d = c; c = b; b = a; a = (t1 + t2) >>> 0;
      }
      h[0] = (h[0] + a) >>> 0; h[1] = (h[1] + b) >>> 0; h[2] = (h[2] + c) >>> 0; h[3] = (h[3] + d) >>> 0; h[4] = (h[4] + e) >>> 0; h[5] = (h[5] + f) >>> 0; h[6] = (h[6] + g) >>> 0; h[7] = (h[7] + k) >>> 0;
    }
    return h.map(x => x.toString(16).padStart(8, "0")).join("");
  }

  /* the one form a line may have: keys in order, no spaces (RFC 8785, for the values a book holds). skip: one key of
     the top object to leave out. A line's hash is taken without its entry_id, and no copy of the line is made for
     that: a copy made by plain assignment would drop a key named __proto__, and with it words nobody hashed. */
  function jcs(v, skip) {
    if (v === null || typeof v !== "object") return JSON.stringify(v);
    if (Array.isArray(v)) return "[" + v.map(x => jcs(x)).join(",") + "]";
    return "{" + Object.keys(v).filter(k => k !== skip).sort().map(k => JSON.stringify(k) + ":" + jcs(v[k])).join(",") + "}";
  }
  /* bytes to text, strictly. A byte that is not utf-8 is refused. A byte order mark is kept, so the heading fails to read. */
  function textOf(input) {
    if (typeof input === "string") return { text: input, why: "" };
    try { return { text: new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }).decode(input), why: "" }; } catch (_) { return { text: "", why: "the bytes are not utf-8" }; }
  }
  const rowsOf = text => { const rows = String(text).split("\n"); if (rows.length && rows[rows.length - 1] === "") rows.pop(); return rows; };

  /* the ledger's plainer rules for what a line may hold: "" when all is well */
  const paired = s => { for (let i = 0; i < s.length; i++) { const c = s.charCodeAt(i); if (c >= 0xd800 && c <= 0xdbff) { const d = s.charCodeAt(i + 1); if (!(d >= 0xdc00 && d <= 0xdfff)) return false; i++; } else if (c >= 0xdc00 && c <= 0xdfff) return false; } return true; };
  function odd(v, depth) {
    if (depth > 32) return "it is nested deeper than 32";
    if (typeof v === "string") return paired(v) ? "" : "a string holds half of a letter pair";
    if (typeof v === "number") return Number.isSafeInteger(v) ? "" : "a number is not a whole number a book may hold";
    if (v === null || typeof v === "boolean") return "";
    if (Array.isArray(v)) { for (const x of v) { const w = odd(x, depth + 1); if (w) return w; } return ""; }
    for (const k of Object.keys(v)) { if (!/^[\x20-\x7e]*$/.test(k)) return "a key is not in plain letters"; const w = odd(v[k], depth + 1); if (w) return w; }
    return "";
  }
  const HEAD_SCHEMA = "styxx.ledger/log/v1", LINE_SCHEMA = "styxx.ledger/entry/v1";
  function headOdd(h) {
    const k = Array.isArray(h.kinds) ? h.kinds.filter(x => typeof x === "string") : [];
    if (h.schema !== HEAD_SCHEMA) return "the heading is of another schema";
    if (!k.includes("anchor") || !k.includes("started")) return "the heading's kinds lack anchor or started";
    return "";
  }
  const STAMP = /^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(\.\d+)?Z$/;

  /* the chain, worked out again. bad: [{ line, why }], line 0 being the heading. head: the last line's hash. */
  function check(input) {
    const got = textOf(input), text = got.text, rows = rowsOf(text), bad = []; let prev = "", header = "", entries = 0, kinds = [], utc = false;
    if (got.why) bad.push({ line: 0, why: got.why });
    if (text.indexOf("\r") >= 0) bad.push({ line: 0, why: "the bytes hold a carriage return" });
    if (!rows.length && !got.why) bad.push({ line: 0, why: "there is no heading" });
    rows.forEach((row, i) => {
      let e; try { e = JSON.parse(row); } catch (_) { bad.push({ line: i, why: "it cannot be read" }); return; }
      if (!e || typeof e !== "object" || Array.isArray(e)) { bad.push({ line: i, why: "it is not a line of a book" }); return; }
      const w = odd(e, 0); if (w) { bad.push({ line: i, why: w }); return; }
      if (jcs(e) !== row) bad.push({ line: i, why: "its bytes are not in the one form a line may have" });
      if (i === 0) { const h = headOdd(e); if (h) bad.push({ line: 0, why: h }); else { kinds = e.kinds.filter(x => typeof x === "string"); utc = e.anchor_tz === "UTC"; } header = prev = sha256(HEAD_SCHEMA + "\n" + jcs(e)); return; }
      if (sha256(jcs(e, "entry_id")) !== e.entry_id) bad.push({ line: i, why: "its hash is not the hash of its words" });
      if (e.prev !== prev) bad.push({ line: i, why: "it does not name the line before it" });
      if (e.seq !== i) bad.push({ line: i, why: "its number is not its place" });
      if (e.schema !== LINE_SCHEMA) bad.push({ line: i, why: "it is of another schema" });
      if (!kinds.includes(e.kind)) bad.push({ line: i, why: "its kind is not one the heading declares" });
      if (utc && !(typeof e.timestamp === "string" && STAMP.test(e.timestamp) && e.day === e.timestamp.slice(0, 10))) bad.push({ line: i, why: "its day is not its timestamp's day" });
      prev = typeof e.entry_id === "string" ? e.entry_id : ""; entries++;
    });
    return { ok: bad.length === 0, lines: rows.length, entries, header, head: prev, day_checked: utc, bad };
  }

  /* what a page needs of each kind of line. A kind that is not here gives a beat with its sentence and whom it is about. */
  const pick = (e, keys) => { const o = {}; for (const k of keys) if (e[k] !== undefined && e[k] !== null && e[k] !== "") o[k] = e[k]; return o; };
  const SHOWS = {
    started: e => pick(e, ["supply", "rate"]),
    move: e => Object.assign({ from: e.from, to: e.to, units: e.credit, why: e.why }, pick(e, ["contract", "ways"])),
    wake: e => pick(e, ["who", "life", "as", "purse", "stake", "calls", "wake"]),
    take: e => pick(e, ["who", "as", "contract", "customer", "job", "pays", "ways", "order"]),
    crossing: e => Object.assign({ who: e.from }, pick(e, ["order", "job", "attempt", "decision", "paid", "why"])),
    decision: e => pick(e, ["on", "word", "paid"]),
    closed: e => pick(e, ["who", "contract", "customer", "job", "paid", "tries", "why"]),
    sleep: e => pick(e, ["who", "life", "calls", "words"]),
    admit: e => pick(e, ["who", "by", "founder", "stake", "dues"]),
    keep: e => pick(e, ["who", "room", "rewrite"]),
    vouch: e => Object.assign({ who: e.by, for: e.for }, pick(e, ["lost", "made_good", "taken_back", "words_over"])),
    refused: e => pick(e, ["who", "act", "why"]),
    lesson: e => Object.assign({ who: e.by }, pick(e, ["job", "lesson", "bond", "state"])),
    pages: e => pick(e, ["who", "letters", "rent"]),
    borrow: e => pick(e, ["who", "by", "what", "customer", "contract"]),
    propose: e => Object.assign({ who: e.by, was: e.from, becomes: e.to }, pick(e, ["proposal", "key", "costs_the_pool"])),
  };
  const LEFT_OUT = ["order", "terms", "seal"], own = (o, k) => Object.prototype.hasOwnProperty.call(o, k);

  function feed(input) {
    if (!T) throw new Error("feed() needs tell.js");
    const c = check(input), text = textOf(input).text, rows = rowsOf(text), es = rows.slice(1).map((r, i) => { try { return JSON.parse(r); } catch (_) { throw new Error("line " + (i + 1) + " of the book cannot be read"); } });
    const start = es.find(e => e.kind === "started") || {}, left = {}, beats = [], agents = [], customers = [], accounts = [], byOrder = {}, byContract = {}, bySeq = {};
    const seen = (list, v) => { if (typeof v === "string" && v && !list.includes(v)) list.push(v); };
    const customer = name => { let k = customers.find(x => x.name === name); if (!k) { k = { name, id: null, ways: 0, paid_in: 0 }; customers.push(k); } return k; };
    /* paid: files the gate paid for, at once or by a later word at the gate. sent_back: words at the gate that paid nothing. */
    const totals = { lives: 0, contracts: 0, handed_in: 0, paid: 0, sent_back: 0, pool: 0, by_agent: {} };
    const of = who => totals.by_agent[who] || (totals.by_agent[who] = { lives: 0, earned: 0, paid: 0, not_paid: 0 });
    LEFT_OUT.forEach(k => { left[k] = 0; });
    for (const e of es) {
      if (own(left, e.kind)) { left[e.kind]++; continue; }
      const b = Object.assign({ seq: e.seq, kind: e.kind }, own(SHOWS, e.kind) ? SHOWS[e.kind](e) : pick({ who: T.about(e) }, ["who"]));
      if (e.kind === "move") {
        seen(accounts, e.from); seen(accounts, e.to);
        if (e.to === "the pool") totals.pool += e.credit; if (e.from === "the pool") totals.pool -= e.credit;
        if (/^outside\//.test(e.from) && /^the till\//.test(e.to)) { const k = customer(e.to.slice(9)); k.paid_in += e.credit; if (typeof e.ways === "number") k.ways = e.ways; }
        if (e.from === "the gate" && agents.includes(e.to)) of(e.to).earned += e.credit;
        if (e.from === "the gate" && own(byContract, e.contract)) { b.customer = byContract[e.contract].customer; if (byContract[e.contract].name) b.customer_name = byContract[e.contract].name; }
      }
      if (e.kind === "wake") { seen(agents, e.who); of(e.who); }
      if (e.kind === "take") {
        totals.contracts++; byOrder[e.order] = { who: e.who, contract: e.contract, customer: e.customer };
        const by = Array.isArray(e.set_apart) && e.set_apart[0] && e.set_apart[0].by; if (typeof by === "string" && by) { b.customer_name = by; const k = customer(by); if (k.id === null) k.id = e.customer; }
        byContract[e.contract] = { customer: e.customer, name: typeof by === "string" ? by : "" };
      }
      if (e.kind === "crossing") {
        totals.handed_in++; if (e.decision === "pay") totals.paid++;
        const o = byOrder[e.order]; if (o) { b.contract = o.contract; b.customer = o.customer; } bySeq[e.seq] = { who: e.from, contract: o ? o.contract : undefined };
      }
      if (e.kind === "decision") { const h = bySeq[e.on]; if (h) { b.who = h.who; if (h.contract !== undefined) b.contract = h.contract; } if (e.paid > 0) totals.paid++; else totals.sent_back++; }
      if (e.kind === "closed") { const a = of(e.who); if (e.paid > 0) a.paid++; else a.not_paid++; }
      if (e.kind === "sleep") { totals.lives++; of(e.who).lives++; }
      b.line = T.tell(e); beats.push(b);
    }
    return { schema: "quarters.feed/v1", book: { lines: c.lines, entries: c.entries, chain_holds: c.ok, header: c.header, head: c.head, sha256: sha256(text) },
      house: pick(start, ["supply", "rate"]), agents, customers, accounts, left_out: left, totals, beats };
  }

  /* what the agents themselves wrote, where the book holds it whole. [field with the text, field with the writer, what it is] */
  const WROTE = { sleep: ["words", "who", "last words"], keep: ["text", "who", "a note kept for its next life"], lesson: ["text", "by", "a lesson taught"], crossing: ["note", "from", "said with a file at the gate"] };
  function words(input) {
    const c = check(input), rows = rowsOf(textOf(input).text).slice(1), life = {}, list = [];
    for (const r of rows) {
      let e; try { e = JSON.parse(r); } catch (_) { continue; } if (!e || typeof e !== "object") continue;
      if (e.kind === "wake" && typeof e.who === "string") life[e.who] = e.life;
      const w = own(WROTE, e.kind) ? WROTE[e.kind] : null; if (!w) continue;
      const text = e[w[0]], who = e[w[1]]; if (typeof text !== "string" || !text || typeof who !== "string") continue;
      list.push({ seq: e.seq, who, life: own(life, who) ? life[who] : null, kind: w[2], text });
    }
    return { schema: "quarters.words/v1", book: { lines: c.lines, entries: c.entries, chain_holds: c.ok, head: c.head }, kinds: Object.keys(WROTE).map(k => WROTE[k][2]), count: list.length, words: list };
  }
  function writeWords(w) {
    const top = Object.assign({}, w); delete top.words;
    return JSON.stringify(top, null, 1).slice(0, -2) + ",\n \"words\": [\n" + w.words.map(x => JSON.stringify(x)).join(",\n") + "\n ]\n}\n";
  }

  /* the feed as text: the top as indented JSON, then one beat on each line, so that a change shows as the lines it changed */
  function write(f) {
    const top = Object.assign({}, f); delete top.beats;
    return JSON.stringify(top, null, 1).slice(0, -2) + ",\n \"beats\": [\n" + f.beats.map(b => JSON.stringify(b)).join(",\n") + "\n ]\n}\n";
  }

  return { feed, write, words, writeWords, check, sha256, jcs, textOf, LEFT_OUT, KNOWN: Object.keys(SHOWS).sort() };
});
