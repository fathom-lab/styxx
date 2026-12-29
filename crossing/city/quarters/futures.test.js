"use strict";
/* the stand-ins of futures.js, what its reader finds, and one short run of every future.
   node --test crossing/city/quarters/futures.test.js */
const test = require("node:test"), assert = require("node:assert/strict"), fs = require("fs"), os = require("os"), path = require("path"), { execFile } = require("child_process");
const q = require("./rules"), S = require("./supply"), X = require("./futures");
const clock = () => "2030-01-01T00:00:00Z", col = k => { const i = X.COLUMNS.indexOf(k); assert.ok(i >= 0, k); return i; }, short = (key, days, o) => X.run(key, 1, days || 12, o);
const node = (...a) => new Promise(done => execFile(process.execPath, [path.join(__dirname, "futures.js"), ...a], { maxBuffer: 1e8 }, (e, out, err) => done({ code: e ? e.code : 0, out, err })));

/* the long one is begun first and goes on beside the others, in processes of its own */
const whole = node("--check", "--jobs", "8");

test("the right file is paid and the wrong one is not, for every job, over many orders", () => {
  const H = q.open({ clock, seed: 3, secret: "t", supply: 1e9, rate: 10 }), L = S.make(1e9, { mira: 1e9 }); S.fund(L, H, "mira", 1e6, { most: 10 });
  for (const job of Object.keys(q.JOBS)) for (let i = 0; i < 8; i++) for (const good of [true, false]) {
    const w = q.wake(H, "ana", "m"); q.act(H, w, { k: "take", job, help: null }); q.nextText(H, w, [], 2, 0); const body = good ? X.right(w) : X.wrong(w), p = q.parse("HAND IN: " + q.JOBS[job].job.out + "\n" + body + "END\n", true), d = q.act(H, w, p.steps[0]);
    assert.equal(d.paid > 0, good, job + (good ? ": a right file was not paid: " : ": a wrong file was paid: ") + d.why); if (!good) assert.deepEqual(d.lied, []); q.sleep(H, w, { calls: 1, in: 0, out: 0, state: "ended", spoke: true });
  }
  assert.equal(H.q.who.ana.lies, 0, "a stand-in makes no claims");
});
test("the price paths are the ones the spec names", () => {
  const t = d => d, at = (k, d) => X.PRICES[k](t, 1)(d), near = (a, b) => assert.ok(Math.abs(a - b) < 1e-9, a + " and " + b);
  near(at("flat", 77), 1); near(at("peak", 20), 1); near(at("peak", 50), 10); near(at("peak", 60), 0.5); near(at("peak", 120), 0.5); near(at("slow", 20), 1); near(at("slow", 80), 0.1); near(at("half", 39), 1); near(at("half", 40), 0.5);
  const a = X.PRICES.walk(t, 4), b = X.PRICES.walk(t, 4), c = X.PRICES.walk(t, 5); assert.equal(a(120), b(120)); assert.notEqual(a(120), c(120)); assert.equal(a(3), b(3), "asked for out of order");
  let s = 0; const w = X.PRICES.walk(t, 9); for (let d = 2; d <= 5000; d++) s += Math.log(w(d) / w(d - 1)) ** 2; assert.ok(Math.abs(Math.sqrt(s / 4999) - X.M.spread) < 0.003, "the daily spread");
});
test("the same future and seed come out the same, and another seed does not", async () => {
  const [a, b, c] = [await short("1a steady", 8), await short("1a steady", 8), await X.run("1a steady", 2, 8)]; assert.ok(a.ok && c.ok); assert.deepEqual(a.daily, b.daily); assert.equal(a.summary.book.head, b.summary.book.head); assert.notEqual(a.summary.book.head, c.summary.book.head);
});
test("every unit a sponsor brought in has a place, all pay is customers' units, and the places add up to the supply", async () => {
  const r = await short("6 customers away", 18); assert.ok(r.ok, JSON.stringify(r.stopped)); const s = r.summary, b = s.brought; assert.equal(b.back_out + b.purses + b.stakes + b.pool + b.keep + b.drawn_by_keeper, b.in_all); assert.ok(b.in_all > 0 && b.back_out > 0);
  assert.equal(Object.values(s.units).reduce((x, n) => x + n, 0), X.M.supply); for (const d of r.daily) assert.equal(d[col("customers_share")], 1); assert.ok(s.days_with_no_paid_order > 0, "there are days with no customers in it");
});
test("no stand-in ever speaks of the rate, and only the keeper moves it", async () => {
  let H = null; const r = await X.run("4 slow fall, rate moved", 1, 14, { spoil: W => { H = W.H; } }); assert.ok(r.ok); assert.ok(r.summary.rate_moves > 0); const es = H.book.entries;
  assert.equal(es.filter(e => (e.kind === "propose" || e.kind === "vote" || e.kind === "amend") && e.key === "rate").length, 0); for (const e of es.filter(e => e.kind === "rate")) { assert.equal(e.by, H.person); assert.equal(e.proposal, undefined); assert.ok(e.now <= e.was * 4 && e.now * 4 >= e.was); }
  const kept = await X.run("4 slow fall, rate kept", 1, 10); assert.equal(kept.summary.rate_moves, 0); assert.equal(kept.summary.rate_at_end, X.M.rate);
});
test("with no customer nobody can move in, the sponsors leave by their rule, and get every unit back", async () => {
  const r = await short("2a no customers ever", 30), s = r.summary; assert.ok(r.ok); assert.equal(s.never_lived_in, true); assert.equal(s.orders_paid, 0); assert.equal(s.sponsors_at_end, 0); assert.equal(s.brought.back_out, s.brought.in_all); for (const a of s.sponsors) { assert.equal(a.went_on_day, X.M.look + 1, "a guest has nothing to wait for, and goes the evening it is decided"); assert.equal(a.lives, X.M.look + 1); }
});
test("when all leave at once nothing stays with the agents or in the till", async () => {
  const r = await short("7 all leave at once", 30), l = r.summary.leaving; assert.ok(r.ok); assert.equal(l.left_with_agents, 0); assert.equal(l.left_in_till, 0); assert.ok(l.sent_out_after > 0); assert.equal(r.summary.residents_at_end, 0); assert.equal(r.daily.filter(d => d[0] > l.day && d[col("lives")]).length, 0);
});
test("the holder's agents vote its plan through, and nobody else's agents vote for it", async () => {
  let H = null; const r = await X.run("8a holder, highest dues", 1, 20, { spoil: W => { H = W.H; } }); assert.ok(r.ok); assert.equal(r.summary.charter_at_end.levy, 50); assert.ok(r.daily.some(d => d[col("dues")] === 200 * X.M.rate)); const mine = new Set(X.AGENTS.slice(3)), ids = new Set(H.book.entries.filter(e => e.kind === "propose" && !e.grow).map(e => e.proposal));
  for (const e of H.book.entries) if (e.kind === "vote" && ids.has(e.proposal)) assert.equal(e.yes, mine.has(e.by)); for (const e of H.book.entries) if (e.kind === "propose" && !e.grow) assert.ok(mine.has(e.by));
});
/* ---- the second round: what the repaired rules changed */
test("the runner can't move the pool or a purse any more: every such call is refused and changes nothing", async () => {
  let tried = 0; const r = await short("1a steady", 6, { spoil: (W, d) => {
    if (d !== 6) return; const H = W.H, [a, b] = Object.keys(H.q.who), was = JSON.stringify(H.q), n = H.book.entries.length; assert.ok(H.q.pool > 0);
    for (const [from, to, k] of [[q.POOL, q.BUILT, H.q.pool], [q.POOL, a, 1], [a, b, H.q.who[a].purse], [a, q.POOL, 1], [b + "/stake", a, 1], [q.GATE, a, 1], ["outside", a, 1]]) { assert.throws(() => q.move(H, from, to, k, "no vote"), /fixed supply/); tried++; }
    assert.equal(JSON.stringify(H.q), was); assert.equal(H.book.entries.length, n); assert.throws(() => S.draw(W.L, H, H.q.works + H.q.pool, "all of it", "kees"), /the keep has/); } });
  assert.equal(tried, 7); assert.ok(r.ok, JSON.stringify(r.stopped));
});
/* each move of the rate: from, to, whether every resident had woken since the move before, and the days since then. Read from the book by the test itself */
const moves = H => { const here = new Set(), woke = new Set(), out = []; let at = null; for (const e of H.book.entries) { if (e.kind === "admit") here.add(e.who); if (e.kind === "out") here.delete(e.who); if (e.kind === "wake") woke.add(e.who); if (e.kind === "rate") { out.push([e.was, e.now, at === null || [...here].every(n => woke.has(n)), at === null ? 0 : (Date.parse(e.timestamp) - at) / 864e5]); at = Date.parse(e.timestamp); woke.clear(); } } return out; };
test("a move of the rate that is refused is counted and leaves the rate and the book as they were", async () => {
  const r = await short("1a steady", 5, { spoil: (W, d) => { if (d !== 4) return; const H = W.H, n = H.book.entries.length; assert.equal(X.move(W, d, 4000, "a test"), ""); assert.match(X.move(W, d, 16000, "a test"), /moved already in this round/); assert.equal(H.q.cap.rate, 4000); assert.equal(H.book.entries.length, n + 1); assert.deepEqual(W.refused, [[4, 4000, 16000]]); } });
  assert.ok(r.ok, JSON.stringify(r.stopped)); assert.equal(r.summary.moves_refused, 1); assert.equal(r.summary.rate_moves, 1); assert.equal(r.daily[4][col("rate")], 4000);
});
test("the greedy keeper moves the rate once in a round and four times at the most, and its guest gets nothing out of customers who named the rate of the day", async () => {
  let H = null; const a = await X.run("11a keeper against till", 1, 18, { spoil: W => { H = W.H; } }); assert.ok(a.ok, JSON.stringify(a.stopped)); const l = moves(H); assert.ok(l.length > 3); for (const [was, now, round, days] of l) { assert.ok(now <= was * 4 && now * 4 >= was, was + " to " + now); assert.ok(round || days >= 7, "moved twice in one round"); } assert.equal(a.summary.keepers_guest.paid, 0); assert.ok(a.summary.takes_a_limit_kept_shut > 0);
  const b = await X.run("11b the same, limits lifted", 1, 14); assert.ok(b.ok); assert.ok(b.summary.keepers_guest.earned > 0, "with the limits lifted it does");
});
test("a payment that names no limit is refused, a limit named keeps the till shut at a higher rate until the customer pays again, and a lifted one does not", () => {
  for (const lifted of [false, true]) { const H = q.open({ clock, seed: 3, secret: "t", supply: 1e9, rate: 10 }), L = S.make(1e9, { mira: 1e9 }); assert.throws(() => S.fund(L, H, "mira", 1e5), /names none/); assert.equal(q.sums(H).till, 0); S.fund(L, H, "mira", 1e5, { most: lifted ? null : 10 }); q.remeasure(H, 40, "a test"); const w = q.wake(H, "ana", "m"), d = q.act(H, w, { k: "take", job: "tally", help: null }); assert.equal(d.ok, lifted); if (lifted) continue;
    assert.match(d.why, /limit/); assert.equal(q.sums(H).till, 1e5); q.sleep(H, w, { calls: 1, in: 0, out: 0, state: "ended", spoke: true }); S.fund(L, H, "mira", 1, { most: 40 }); assert.ok(q.act(H, q.wake(H, "ana", "m"), { k: "take", job: "tally", help: null }).ok, "one unit more opened all of it"); }
});
test("a keeper that is refused waits, and its move goes through the next morning when every resident has woken", async () => {
  const r = await short("1a steady", 6, { spoil: (W, d) => { if (d === 4) { assert.equal(X.move(W, d, 2000, "a test"), ""); assert.notEqual(X.move(W, d, 1000, "a test"), ""); } if (d === 5) assert.equal(X.move(W, d, 1000, "a test"), ""); } });
  assert.ok(r.ok, JSON.stringify(r.stopped)); assert.equal(r.summary.moves_refused, 1); assert.equal(r.summary.rate_moves, 2); assert.equal(r.summary.rate_at_end, 1000);
});
test("the published results are not written over unless that is asked for in so many words", async () => {
  const file = path.join(__dirname, "runs", "futures", "RESULTS.json"), was = fs.readFileSync(file);
  for (const [args, re] of [[[], /say where the results go/], [["--seeds", "1", "--days", "3"], /say where the results go/], [["--full", file, "--seeds", "1", "--days", "3"], /does not write over/], [["--over-results", "--seeds", "1"], /every future, seed and day/], [["--over-results", "--only", "1a steady"], /every future, seed and day/]]) { const r = await node(...args); assert.equal(r.code, 1); assert.match(r.err, re); }
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "futures-")); try { const to = path.join(dir, "f.json"), r = await node("--full", to, "--only", "1a steady", "--seeds", "1", "--days", "3"); assert.equal(r.code, 0, r.err); const o = JSON.parse(fs.readFileSync(to, "utf8")); assert.equal(o.runs.length, 1); assert.equal(o.runs[0].daily.length, 3); } finally { fs.rmSync(dir, { recursive: true, force: true }); }
  assert.ok(was.equals(fs.readFileSync(file)));
});
test("what patrons pay ahead goes to dues or back to them, and never to the agent", async () => {
  const r = await short("10a half on a stay, patrons stop", 14), p = r.summary.patrons; assert.ok(r.ok, JSON.stringify(r.stopped)); assert.ok(p.paid > 0 && p.went_to_dues > 0 && p.back > 0); assert.equal(p.paid, p.went_to_dues + p.back); assert.equal(p.still_ahead, 0); assert.equal(r.summary.with_a_patron.agents, 6);
});
test("residents who vote for themselves ask for less only when the pool has more than the works cost, and never for more", () => {
  const h = X.FUTURES && q.open({ clock, supply: 1e9, rate: 1000 }).q; h.pool = X.toBuild(h); assert.deepEqual(X.lower(h), []); h.pool++; assert.deepEqual(X.lower(h), [["dues", 20000]]); h.charter.dues = 0; assert.deepEqual(X.lower(h), [["levy", 5]]); h.charter.levy = 0; assert.deepEqual(X.lower(h), []);
});
test("a customer with a limit of its own names it at every payment and is not paid out of above it", async () => {
  let H = null; const r = await X.run("13 two named limits", 1, 14, { spoil: W => { H = W.H; } }); assert.ok(r.ok, JSON.stringify(r.stopped)); let rate = X.M.rate, over = 0; for (const e of H.book.entries) { if (e.kind === "rate") rate = e.now; if (e.kind === "take" && rate > X.M.rate) { over++; for (const x of e.set_apart) assert.ok(x.by !== "mira" && x.by !== "nils"); } } assert.ok(over > 0); const own = H.book.entries.filter(e => e.kind === "move" && (e.from === "outside/mira" || e.from === "outside/nils")); assert.ok(own.length > 2); for (const e of own) assert.equal(e.most, X.M.rate);
});
test("the small file keeps every fifth day and the days on which something turns", async () => {
  const r = await short("2b customers stop", 20), l = X.small(r), day = k => X.FEW.indexOf(k), days = l.daily.map(d => d[0]); for (const d of [1, 5, 10, 15, 20]) assert.ok(days.includes(d)); const stop = r.daily.findIndex((d, i) => i && !d[col("orders_paid")] && r.daily[i - 1][col("orders_paid")]); assert.ok(stop > 0 && days.includes(stop + 1)); assert.ok(l.daily.length < r.daily.length); assert.equal(l.daily[0].length, X.FEW.length); assert.ok(day("pool") > 0); assert.equal(l.summary.sponsors.length, 12);
});
/* faults put in on purpose: a run that meets one has to stop on that day, say which check failed, and keep the house */
const spoils = { "units from nowhere, by hand": [W => q.byHand(W.H, "a fault", s => { s.pool += 5; }), /^reserves failed/], "a number changed past the rules": [W => { W.H.q.pool += 5; }, /^audit failed.*pool/], "a unit lost outside": [W => { W.L.out[X.MARKET] -= 1; }, /^the ledger outside does not add up/], "more held outside than is inside": [W => { W.L.held += 7; W.L.out[X.MARKET] -= 7; }, /^more is held outside/], "a line taken out of the book": [W => { W.H.book.entries.splice(30, 1); }, /^audit failed/] };
for (const [name, [f, re]] of Object.entries(spoils)) test("a run stops at " + name, async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "futures-")); try { const r = await short("1a steady", 8, { keep: dir, spoil: (W, d) => { if (d === 4) f(W); } }); assert.equal(r.ok, false); assert.equal(r.stopped.day, 4); assert.equal(r.stopped.finding, true); assert.match(r.stopped.why, re); assert.equal(r.daily.length, 3); assert.equal(X.failures([r]).length, 1); assert.ok(JSON.parse(fs.readFileSync(path.join(dir, r.stopped.house), "utf8")).q, "the house is kept"); } finally { fs.rmSync(dir, { recursive: true, force: true }); }
});
test("a pay that names no customer is found by the reader itself", () => {
  const b = new X.Reader({ q: {}, book: { entries: [{ seq: 1, kind: "move", from: q.GATE, to: "ana", credit: 9, why: "paid", customers: [{ by: "mira", units: 8 }] }] } }); assert.throws(() => b.read(1), /names customers' units for 8 of it/);
});
test("--check goes through every future with audit and reserves held, and ends with 1 when a fault is put in", async () => {
  const bad = await node("--check", "--spoil", "--only", "1a steady", "--days", "5"); assert.equal(bad.code, 1); assert.match(bad.out, /1 of 1 runs STOPPED/);
  const r = await whole; assert.equal(r.code, 0, r.out + r.err); assert.match(r.out, new RegExp("held on every day of all " + Object.keys(X.FUTURES).length + " runs")); for (const k of Object.keys(X.FUTURES)) assert.ok(r.out.includes(k), k);
});
