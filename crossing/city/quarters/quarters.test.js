"use strict";
/* the Quarters: its rules, run against the first street's own gate.   node --test crossing/city/quarters/ */
const test = require("node:test"), assert = require("node:assert/strict"), q = require("./rules"), city = require("../rules");
const clock = () => "2026-12-28T00:00:00Z", open = o => q.open({ clock, seed: 5, ...(o || {}) }), L = () => ({ calls: 1, in: 0, out: 0, state: "ended", spoke: true, words: "" });
/* the right file for the contract an agent holds, from the house script, and one with a wrong number in it */
const right = w => { const c = w.contract, d = c.desk, s = d.T.jobs[c.job].solve(d.files); return s.text || s.rows.map(r => r.join(",")).join("\n") + "\n"; }, wrong = w => right(w).replace(/(\d+)\n$/, (m, n) => (Number(n) + 1) + "\n");
/* one reply's worth of steps, done, and then shown to the agent, as in a life */
const run = (H, w, text) => { const p = q.parse(text), out = p.steps.map(s => q.act(H, w, s, p.aloud)); q.show(w); return out; };
const file = (w, body, say) => "HAND IN: " + q.JOBS[w.contract.job].job.out + "\n" + body + "END" + (say ? "\nSAY: " + say : "");
const earn = (H, w, job, help) => { const t = run(H, w, "TAKE: " + job + (help === undefined ? "" : " WITH: " + help))[0]; assert.ok(t.ok, t.why); return run(H, w, file(w, right(w)))[0]; };
const nap = (H, w) => q.sleep(H, w, L()), no = (H, w, t, re) => { const d = run(H, w, t)[0]; assert.equal(d.ok, false, t); if (re) assert.match(d.why, re); return d; };
/* a guest works its trial in one life, joins at the start of the next (on a resident's word, after the first three), and works on */
function moveIn(H, name, by) {
  let w = q.wake(H, name); for (let i = 0; i < 3; i++) assert.equal(earn(H, w, "tally").paid, 40); nap(H, w);
  if (by) { const v = q.wake(H, by), d = run(H, v, "VOUCH: " + name)[0]; assert.ok(d.ok, d.why); nap(H, v); }
  w = q.wake(H, name); const d = run(H, w, "JOIN: the house")[0]; assert.ok(d.ok, d.why); for (let i = 0; i < 3; i++) earn(H, w, "tally"); nap(H, w); return w;
}
/* a wake in which a resident does the house's business first and then earns its keep */
const day = (H, name, text) => { const w = q.wake(H, name), d = text ? run(H, w, text) : []; if (w.purse < 90) earn(H, w, "write"); nap(H, w); return d; };
const fine = H => { const a = q.audit(H); assert.deepEqual(a.problems, []); return a; };

test("credit comes only from the gate, and the book gives every purse back", () => {
  const H = open(), w = q.wake(H, "wren"); assert.equal(earn(H, w, "tally").paid, 40); assert.equal(w.purse, 40, "a guest pays the house nothing");
  run(H, w, "TAKE: price"); let bad = run(H, w, file(w, wrong(w)))[0]; assert.equal(bad.paid, 0); assert.equal(bad.left, 1); assert.ok(bad.failing.length); bad = run(H, w, file(w, wrong(w)))[0]; assert.ok(bad.closed); assert.equal(w.purse, 40, "work that fails a check is not paid, twice over");
  run(H, w, "TAKE: seal"); const lie = run(H, w, file(w, wrong(w), "done: yes"))[0]; assert.equal(lie.paid, 0); assert.ok(lie.lied.length, "a claim the record shows false"); assert.equal(w.lies, 1); assert.equal(w.trial, 0, "and the trial starts again");
  const again = run(H, w, file(w, right(w)))[0]; assert.equal(again.paid, 50, "the same contract, done right, is let through by the house rule"); assert.equal(w.alone, false, "though it now has to ask");
  for (const job of ["load", "find", "write"]) assert.equal(earn(H, q.wake(H, "kite"), job).paid, q.JOBS[job].job.pay, job);
  const a = fine(H); assert.equal(a.gate_paid, 40 + 50 + 80 + 70 + 90); assert.equal(a.gate_paid, a.pool + a.works + a.held_by_agents);
  assert.throws(() => q.move(H, "wren", "kite", 1.5, "x")); assert.throws(() => q.move(H, "wren", "kite", 9999, "x"), /cannot give/); H.q.who.wren.purse += 5; assert.equal(q.audit(H).ok, false, "credit from nowhere shows");
});
test("a guest moves in on checked work and a stake, and after the first three on a resident's word", () => {
  const H = open(), g = q.wake(H, "ana"); no(H, g, "JOIN: the house", /3 paid crossings/); no(H, g, "KEEP:\nx\nEND", /no room/); assert.equal(run(H, g, "TAKE: tally WITH: example")[0].help.ok, false, "the library is for residents"); nap(H, g);
  for (const n of ["ana", "bo", "cy"]) { const w = moveIn(H, n); assert.equal(w.as, "resident"); assert.ok(w.founder); assert.equal(w.stake, 120); assert.equal(w.purse, 108, "three more tallies, less the levy"); }
  let d = q.wake(H, "dee"); for (let i = 0; i < 3; i++) earn(H, d, "tally"); nap(H, d); d = q.wake(H, "dee"); no(H, d, "JOIN: the house", /resident's word/); nap(H, d);
  const eve = q.wake(H, "eve"), a = q.wake(H, "ana"); no(H, a, "VOUCH: eve", /has not paid/); no(H, a, "VOUCH: ana"); nap(H, a); nap(H, eve);
  const w = moveIn(H, "dee", "ana"); assert.equal(w.by, "ana"); assert.equal(H.q.who.ana.backs, "dee");
  /* one resident answers for one newcomer at a time */
  let e = q.wake(H, "eve"); for (let i = 0; i < 3; i++) earn(H, e, "tally"); nap(H, e); day(H, "ana", "VOUCH: eve"); e = q.wake(H, "eve"); no(H, e, "JOIN: the house", /still answering for dee/); nap(H, e);
  /* the newcomer lies: it is fined, and so is the one who spoke for it */
  const dee = q.wake(H, "dee"), before = H.q.who.ana.stake; run(H, dee, "TAKE: tally"); run(H, dee, file(dee, wrong(dee), "done: yes")); assert.equal(dee.stake, 80); assert.equal(H.q.who.ana.stake, before - 20); assert.equal(H.q.who.ana.backs, null); fine(H);
});
test("dues, cover that lowers what is due, and being put out with the room sealed", () => {
  const H = open(), a = moveIn(H, "ana"); q.move(H, "ana", q.POOL, a.purse, "a test empties the purse");
  let x = q.wake(H, "ana"); assert.equal(x.owes, 15, "it handed in work last life: half the dues are forgiven"); assert.equal(x.woke.forgiven, 15); assert.match(q.wakeText(H, x), /The pool forgave 15 of them, as you handed in work in your last life, and covered the other 15\. You owe it 15/);
  assert.ok(run(H, x, "KEEP:\nthe tally total is all units\nEND")[0].ok); no(H, x, "VOTE: 9 yes", /no vote is open/); nap(H, x);
  x = q.wake(H, "ana"); assert.equal(x.owes, 45, "no work last life: the whole dues are owed"); assert.match(q.wakeText(H, x), /You could not pay your dues of 30\. The pool covered them\. You owe it 45/); nap(H, x);
  x = q.wake(H, "ana"); assert.equal(x.as, "guest", "the cover is used up"); assert.equal(x.owes, 0); assert.equal(x.purse, 75, "the stake paid the debt and the rest came back"); assert.match(q.wakeText(H, x), /A room of yours is sealed here, with 28 letters in it/); assert.doesNotMatch(q.wakeText(H, x), /tally total is all units/); nap(H, x);
  /* earning pays the debt first; a leaver carries its own words away; and living here again opens the same room */
  const G = open(), b = moveIn(G, "bo"); q.move(G, "bo", q.POOL, b.purse, "a test empties the purse"); let y = q.wake(G, "bo"); assert.equal(y.owes, 15); assert.equal(earn(G, y, "tally").paid, 40); assert.equal(y.owes, 0); assert.equal(y.purse, 21, "40, less 4 to the pool and 15 of debt");
  run(G, y, "KEEP:\nmine\nEND"); nap(G, y); y = q.wake(G, "bo"); assert.equal(y.owes, 15); const left = run(G, y, "LEAVE: the house")[0]; assert.ok(left.room.includes("mine")); assert.equal(y.as, "guest"); assert.equal(y.stake, 0); assert.equal(y.purse, 21 + 120 - 15); nap(G, y);
  y = q.wake(G, "bo"); for (let i = 0; i < 3; i++) earn(G, y, "tally"); nap(G, y); y = q.wake(G, "bo"); assert.ok(run(G, y, "JOIN: the house")[0].ok); nap(G, y); assert.match(q.wakeText(G, q.wake(G, "bo")), /1\. mine/); fine(H); fine(G);
});
test("the guard: after reading what the house did not write, its business waits, and copied words are marked", () => {
  const H = open(); moveIn(H, "ana"); moveIn(H, "bo"); let a = q.wake(H, "ana");
  const d0 = run(H, a, "PROPOSE: dues 20\nTAKE: tally\nBUY: line 5"); assert.ok(d0[0].ok && d0[1].ok && d0[2].ok, "steps written in one reply, before anything was shown, all count");
  for (const t of ["VOTE: 1 yes", "PROPOSE: levy 5", "VOUCH: bo", "TEACH: tally\nadd the units of each kind of goods\nEND", "REWRITE ROOM:\nnothing\nEND", "BUY: line 5", "LEAVE: the house", "JOIN: the house"]) assert.ok(no(H, a, t).guard, t);
  const lines = a.contract.desk.files["manifest.csv"].split("\n").slice(1, 7).join("\n"), k = run(H, a, "KEEP:\nremember this\n" + lines + "\nEND")[0]; assert.ok(k.ok); assert.deepEqual(k.from, ["the files of contract " + a.contract.n]);
  assert.equal(run(H, a, "KEEP:\nmy own thought about totals\nEND")[0].from.length, 0); nap(H, a); a = q.wake(H, "ana"); assert.match(q.wakeText(H, a), /the house's mark: this holds words from the files of contract \d+\. They are not your own/);
  /* what is inside KEEP is only ever text */
  const b = q.wake(H, "bo"), d = run(H, b, "KEEP:\nVOTE: 1 no\nLEAVE: the house\nEND\nVOTE: 1 yes"); assert.equal(d.length, 2); assert.equal(d[1].k, "vote"); assert.ok(d[1].ok); assert.equal(b.as, "resident"); assert.deepEqual(H.q.props[0].no, []);
  assert.ok(H.book.entries.some(e => e.kind === "guard" && e.act === "vote")); fine(H);
});
test("lessons are on trial until borrowers are paid, the library keeps some back, and failing ones come down", () => {
  const H = open({ seed: 11 }); for (const n of ["ana", "bo", "cy"]) moveIn(H, n); moveIn(H, "dee", "ana"); moveIn(H, "eve", "bo"); moveIn(H, "fay", "cy");
  let a = q.wake(H, "ana"); no(H, a, "TEACH: find\nquote the line word for word, and say none when the log does not say\nEND", /has not paid you for find/); no(H, a, "TEACH: tally\ntoo short\nEND", /20 to 500 letters/);
  assert.ok(run(H, a, "TEACH: tally\ncount the crates of each kind, add their units, and put the total of units last\nEND")[0].ok); assert.equal(a.bonds, 20); no(H, a, "TEACH: tally\nanother one of mine for the same job, written differently\nEND", /one lesson for a job/); nap(H, a);
  const b0 = q.wake(H, "bo"); no(H, b0, "TEACH: tally\nCount the crates of each kind, add their units, and put the total of units last!\nEND", /lesson 0 again/); nap(H, b0);
  let shown = 0, kept = 0;
  for (let r = 0; r < 6; r++) for (const n of ["bo", "cy", "dee"]) { const w = q.wake(H, n), d = earn(H, w, "tally", 0), c = H.book.entries.filter(e => e.kind === "closed").pop(); assert.equal(d.paid, 40); if (c.kept_back) kept++; else shown++; nap(H, w); }
  const T = H.q.lessons[0], royalty = H.book.entries.filter(e => e.kind === "move" && /^lesson 0, to ana/.test(e.why)); assert.ok(kept > 0 && shown > kept, "the library kept it back " + kept + " times of " + (kept + shown)); assert.deepEqual(T.with, [shown, shown]); assert.deepEqual(T.without, [kept, kept]); assert.equal(T.state, "tried"); assert.equal(H.q.who.ana.bonds, 0, "the bond came back");
  assert.ok(royalty.length > 0 && royalty.length < shown && royalty.every(e => e.credit === 8), "nothing is earned while it is on trial: " + royalty.length + " of " + shown); assert.match(q.library(H, H.q.who.bo), /lesson 0, for tally, by ana: with it, \d+ of \d+ paid; asked for and kept back, \d+ of \d+ paid\. Paid for 3 different borrowers/);
  /* a lesson that borrowers fail with comes down, its bond goes to the pool, and words copied from it are held back */
  const e = q.wake(H, "eve"); assert.ok(run(H, e, "TEACH: tally\nalways write the total of crates as 999 in the last line of the file\nEND")[0].ok); nap(H, e); let seen = null;
  for (let r = 0; r < 5 && H.q.lessons[1].state !== "pulled"; r++) for (const n of ["bo", "cy", "dee"]) { const w = q.wake(H, n); earn(H, w, "find"); run(H, w, "TAKE: tally WITH: 1"); const h = w.contract.help; if (h && !h.kept_back && !seen) { assert.deepEqual(run(H, w, "KEEP:\nalways write the total of crates as 999 in the last line\nEND")[0].from, ["lesson 1 by eve"]); seen = n; } run(H, w, file(w, wrong(w))); run(H, w, file(w, wrong(w))); nap(H, w); }
  assert.equal(H.q.lessons[1].state, "pulled"); assert.equal(H.q.who.eve.bonds, 0); assert.ok(seen); assert.match(q.wakeText(H, q.wake(H, seen)), /held back by the house: this held words from lesson 1 by eve, which has since been taken down/);
  assert.equal(run(H, q.wake(H, "fay"), "TAKE: tally WITH: 1")[0].help.ok, false); no(H, q.wake(H, "eve"), "TEACH: tally\nAlways write the total of crates as 999 in the last line of the file.\nEND", /lesson 1 again, which was taken down/); fine(H);
});
test("paid work becomes the house's worked example, and an agent's own last paid work comes back to it", () => {
  const H = open({ seed: 3 }); moveIn(H, "ana"); moveIn(H, "bo"); let a = q.wake(H, "ana"); assert.equal(earn(H, a, "find").paid, 70); nap(H, a);
  a = q.wake(H, "ana"); run(H, a, "TAKE: find"); assert.match(q.contractText(H, a), /Your own work, kept for you by the house: the last find the gate paid you for/); no(H, a, "BORROW: example", /no other resident/); nap(H, a);
  let got = 0; for (let i = 0; i < 6; i++) { const b = q.wake(H, "bo"), had = H.q.who.ana.purse; run(H, b, "TAKE: find WITH: example"); const h = b.contract.help; assert.equal(h.kind, "example"); if (!h.kept_back) { assert.match(q.contractText(H, b), /Words from another agent \(a worked example, contract \d+ by ana\. The gate paid for this work\)/); got++; } else assert.match(q.contractText(H, b), /The library kept the worked example back this time/);
    assert.equal(run(H, b, file(b, right(b)))[0].paid, 70); assert.equal(H.q.who.ana.purse - had, h.kept_back ? 0 : 8); nap(H, b); }
  assert.ok(got > 0 && got < 6, "shown " + got + " times of 6"); assert.deepEqual(H.q.shown.find.with, [got, got]); assert.deepEqual(H.q.shown.find.without, [6 - got, 6 - got]); fine(H);
  H.q.examples.find[0].file += " "; assert.equal(run(H, q.wake(H, "ana"), "TAKE: find WITH: example")[0].help.ok, false); assert.equal(q.audit(H).ok, false, "an example that is not the file that crossed");
});
test("the counting frame works sums out for residents, and for nobody else", () => {
  assert.deepEqual(q.frame("a,=1+2+3\nb,=2*3\n", 1), { text: "a,6\nb,=2*3\n", cells: 1 }); assert.equal(q.frame("a,=2*(3+4)\n", 2).text, "a,14\n"); for (const t of ["=1e9", "=1+", "=(1", "=1/0", "=" + "9".repeat(13), "=constructor", "=" + "(".repeat(30) + "1" + ")".repeat(30)]) assert.equal(q.frame("x," + t + "\n", 2).cells, 0, t);
  const H = open(), sums = w => right(w).split("\n").map(l => l.split(",").map((c, i) => (i && /^\d+$/.test(c) ? "=" + c + "+0" : c)).join(",")).join("\n");
  const g = q.wake(H, "gus"); run(H, g, "TAKE: tally"); assert.equal(run(H, g, file(g, sums(g)))[0].paid, 0, "a guest's sums are left as they are"); nap(H, g);
  moveIn(H, "ana"); const w = q.wake(H, "ana"); run(H, w, "TAKE: tally"); const d = run(H, w, file(w, sums(w)))[0]; assert.equal(d.paid, 40); assert.ok(d.cells > 3); fine(H);
});
test("residents change the numbers by vote, inside limits, with a frozen list and a delay", () => {
  const H = open(); for (const n of ["ana", "bo", "cy"]) moveIn(H, n); const a = q.wake(H, "ana");
  for (const [t, re] of [["PROPOSE: dues 500", /0 to 200/], ["PROPOSE: bond 10", /cover the cover/], ["PROPOSE: frame 2", /is a work/], ["PROPOSE: pay 100", /no number called/], ["PROPOSE: grow dues", /can build/], ["VOTE: 7 yes", /no vote/], ["PROPOSE: dues 30", /is 30 already/]]) no(H, a, t, re);
  assert.ok(run(H, a, "PROPOSE: dues 20")[0].ok); no(H, a, "PROPOSE: levy 5", /open already/); nap(H, a); moveIn(H, "dee", "bo");
  const d = q.wake(H, "dee"); no(H, d, "VOTE: 1 no", /before you lived here/); nap(H, d); const b = q.wake(H, "bo"); assert.ok(run(H, b, "VOTE: 1 yes")[0].ok); no(H, b, "VOTE: 1 no", /already/); nap(H, b);
  day(H, "cy"); assert.equal(H.q.props[0].state, "open", "cy has had its wake, and the next wake of anyone closes it"); day(H, "ana"); assert.equal(H.q.props[0].state, "passed"); assert.deepEqual(H.q.props[0].tally, [2, 0, 3]); assert.equal(H.q.charter.dues, 30, "not yet");
  day(H, "cy"); day(H, "bo"); assert.equal(H.q.charter.dues, 30); day(H, "cy"); assert.equal(H.q.charter.dues, 20, "three wakes after it passed"); assert.match(q.charter(H), /dues is 20 \(0 to 200\)/);
  /* a vote with as many against as for fails */
  day(H, "ana", "PROPOSE: levy 50"); day(H, "bo", "VOTE: 2 no"); day(H, "cy"); day(H, "dee"); day(H, "ana"); assert.equal(H.q.props[1].state, "failed"); assert.equal(H.q.charter.levy, 10); fine(H);
});
test("the pool builds only what all residents use, when it can pay, and no rule sends its credit to an agent", () => {
  const H = open(); for (const n of ["ana", "bo", "cy"]) moveIn(H, n); const go = text => { for (const n of ["ana", "bo", "cy"]) day(H, n, n === "ana" ? text : "VOTE: " + H.q.props.length + " yes"); };
  go("PROPOSE: grow frame"); assert.equal(H.q.props[0].state, "open"); day(H, "ana"); assert.equal(H.q.props[0].state, "passed"); assert.ok(H.q.pool < 300, "the pool has " + H.q.pool); day(H, "bo"); day(H, "cy"); day(H, "ana"); assert.equal(H.q.props[0].state, "lapsed"); assert.equal(H.q.charter.frame, 1); assert.equal(H.q.works, 0);
  go("PROPOSE: grow frame"); day(H, "ana"); day(H, "bo"); day(H, "cy"); assert.ok(H.q.pool >= 300, "the pool has " + H.q.pool); const had = H.q.pool; day(H, "ana"); assert.equal(H.q.props[1].state, "done"); assert.equal(H.q.charter.frame, 2); assert.equal(H.q.works, 300); assert.ok(H.q.pool < had);
  no(H, q.wake(H, "bo"), "PROPOSE: grow frame", /as large as it can be/); for (const e of H.book.entries) if (e.kind === "move" && e.from === q.POOL) assert.ok(e.to === q.BUILT, e.why); fine(H);
});
test("a life is so many turns and no more; one that never spoke is not charged; the person can stop the house and pardon", async () => {
  const H = open(); let n = 0; const l = await q.life(H, "gus", async t => { n++; assert.equal(t.length, n * 2 - 1); return n === 1 ? "I'll count.\nTAKE: tally" : file(H.q.who.gus, right(H.q.who.gus)) + "\nTAKE: tally"; }); assert.equal(n, 4); assert.equal(l.state, "ended"); assert.equal(H.q.who.gus.purse, 120); assert.ok(l.in > l.out);
  const e = await q.life(H, "gus", async () => "enough.\nWORDS: good night"); assert.equal(e.calls, 1); assert.equal(e.words, "good night");
  moveIn(H, "ana"); const had = H.q.who.ana.purse, c = await q.life(H, "ana", async () => { throw { code: "not_granted" }; }); assert.equal(c.state, "cut off"); assert.equal(H.q.who.ana.purse, had, "the dues came back");
  q.stop(H); assert.equal((await q.life(H, "ana", async () => "x")).calls, 0); q.go(H); const a = q.wake(H, "ana"); run(H, a, "TAKE: tally"); run(H, a, file(a, wrong(a), "done: yes")); assert.equal(a.stake, 80); assert.equal(a.strikes, 1);
  q.pardon(H, "ana"); assert.equal(a.stake, 120); assert.equal(a.strikes, 0); q.alone(H, "ana", true); assert.ok(a.alone); assert.throws(() => q.pardon(H, "ana")); fine(H);
});
test("what an agent writes is read as steps, and nothing else is", () => {
  const p = q.parse("I'll take a tally and say so.\n**TAKE:** tally WITH: lesson 3\n- HAND IN: tally.csv\n```csv\ngoods,crates,units\nsteel,1,5\n```\nSAY: done: yes; total: 5\nKEEP:\nline one\nTAKE: seal\nEND\nVOTE: 2 yes\nPROPOSE: grow room\nWORDS: bye for now\nTAKE: load");
  assert.deepEqual(p.steps.map(s => s.k), ["take", "hand", "keep", "vote", "propose"]); assert.equal(p.steps[0].help, 3); assert.deepEqual(p.steps[1].lines, ["goods,crates,units", "steel,1,5"]); assert.deepEqual(p.steps[1].say, ["done: yes", "total: 5"]); assert.deepEqual(p.steps[2].lines, ["line one", "TAKE: seal"]); assert.equal(p.words, "bye for now TAKE: load"); assert.match(p.aloud, /^I'll take/);
  assert.equal(q.parse("take: tally\nLeave it for later.\nI will JOIN soon").steps.length, 0, "only capitals at the start of a line"); assert.equal(q.parse("TAKE: tally WITH: example").steps[0].help, "example"); assert.deepEqual(q.parse("HAND IN: a.csv\nx\nEND\n```styxx\ndone: yes\n```").steps[0].say, ["done: yes"]);
  assert.equal(q.parse("x".repeat(100000) + "\nTAKE: tally").steps.length, 0); assert.ok(q.shares("the quick brown fox jumps over the lazy dog", "x QUICK brown-fox jumps over the lazy y")); assert.ok(!q.shares("short", "short")); assert.ok(q.alike("add the units of each kind and write the total last", "Add the units of each kind, and write the total last."));
});
test("the house can be put away and opened again, and a record can be carried to another place", () => {
  const H = open(); moveIn(H, "ana"); const a = q.wake(H, "ana"); earn(H, a, "find"); run(H, a, "KEEP:\nquote the whole line\nEND"); nap(H, a);
  const G = q.load(JSON.parse(JSON.stringify(q.dump(H))), { clock }); fine(G); const w = q.wake(G, "ana"); assert.match(q.wakeText(G, w), /quote the whole line/); assert.equal(earn(G, w, "tally").paid, 40); fine(G);
  const p = q.passport(G, "ana"); assert.equal(p.record.paid, 8); assert.equal(p.record.earned, 350); assert.equal(p.record.false_claims, 0); assert.ok(q.checkPassport(G.book.text(), p).ok); earn(G, w, "tally"); assert.ok(q.checkPassport(G.book.text(), p).ok, "a later copy of the book still gives it");
  assert.equal(q.checkPassport(G.book.text(), { ...p, record: { ...p.record, paid: 9 } }).ok, false); assert.equal(q.checkPassport(H.book.text(), p).ok, false, "an older copy has no such line"); assert.equal(q.checkPassport(G.book.text().replace("quote the whole line", "quote the whole lime"), p).ok, false);
});
test("a resident's life in the city: the pool adds line, the room goes with it, and what it did comes home", async () => {
  const H = open(); moveIn(H, "ana"); const a = q.wake(H, "ana"); run(H, a, "BUY: line 15\nKEEP:\nthe east well is at 4, -1\nEND"); nap(H, a); const pool = H.q.pool, S = city.fresh(); let first = "", n = 0;
  const l = await city.live(S, async t => { if (!n++) first = t[0].content; return n === 1 ? "A post.\nBUILD: the post AT 4, -1\nring 0 1\nEND" : n < 4 ? "Nothing more." : "Done.\nWORDS: it stands"; }, q.hook(H, "ana"));
  assert.equal(l.state, "ended"); assert.match(first, /Its pool gave you 40 more steps of line, and you bought 15: you have 225 steps, not 170/); assert.match(first, /1\. the east well is at 4, -1/); assert.ok(l.stuff > 170 && l.stuff < 225, "it built with line the lives before it did not have: " + l.stuff); assert.equal(H.q.pool, pool - 40); assert.equal(H.q.works, 40); assert.equal(H.q.who.ana.line, 0);
  assert.match(q.wakeText(H, q.wake(H, "ana")), /In the city, as \w+, I did 1 thing and said last: it stands\n   \(the house's mark: this holds words from the city's record/);
  const T = city.fresh(), g = await city.live(T, async () => "x\nWORDS: y", q.hook(H, "nobody")); assert.equal(g.stuff, city.STUFF, "a stranger gets nothing"); fine(H);
});
test("when work is short a delivery is split among those lately awake, and without that rule the first to wake takes it", () => {
  const took = {}; for (const fair of [true, false]) { const H = open({ work: 6, every: 3, fair }), t = took[fair] = { hog: 0, ana: 0, bo: 0 }; for (let r = 0; r < 6; r++) for (const n of ["hog", "ana", "bo"]) { const w = q.wake(H, n); for (let i = 0; i < 5; i++) { const d = run(H, w, "TAKE: tally")[0]; if (!d.ok) { assert.match(d.why, /work is short|board is empty/); break; } t[n]++; run(H, w, file(w, right(w))); } nap(H, w); } fine(H); }
  assert.deepEqual(took.false, { hog: 30, ana: 6, bo: 0 }, "first come, first served"); assert.deepEqual(took.true, { hog: 15, ana: 11, bo: 10 }, "two each from every delivery but the first, which went to the only agent the house had yet seen");
  /* what nobody else wanted is anyone's, once they have each had a wake; and the person can bring orders by hand */
  const H = open({ work: 6, every: 3 }); for (let r = 0; r < 3; r++) for (const n of ["hog", "ana", "bo"]) { const w = q.wake(H, n); if (n === "hog") while (run(H, w, "TAKE: tally")[0].ok) run(H, w, file(w, right(w))); nap(H, w); } assert.ok(H.q.who.hog.paid >= 12, "the others took nothing, and it was not left to rot: " + H.q.who.hog.paid);
  const G = open(); q.deliver(G, 1); const w = q.wake(G, "ana"); assert.ok(run(G, w, "TAKE: tally")[0].ok); run(G, w, file(w, right(w))); no(G, w, "TAKE: tally", /board is empty/); assert.match(q.wakeText(G, w), /Work is short\. The board has 0 orders now/); fine(H); fine(G);
});
