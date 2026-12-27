"use strict";
/* the city that agents build: its rules, what it kept of the nine who built first, and the page */
const test = require("node:test"), assert = require("node:assert/strict"), fs = require("node:fs"), path = require("node:path"), root = path.join(__dirname, "../city"), r = require("../city/rules"), plan = require("../city/plan"), KEPT = JSON.parse(fs.readFileSync(path.join(root, "city.json"), "utf8")), copy = x => JSON.parse(JSON.stringify(x));
const life = S => { const l = { n: ++S.count, name: r.nameOf(S.count), stuff: r.STUFF }; S.lives.push(l); return l; }, run = (S, l, t) => r.parse(t).steps.map(s => r.act(S, l, s));

test("light comes from wells, travels by road, and a worn road carries none", () => {
  const S = r.fresh(), l = life(S); let d = run(S, l, "BUILD: the post AT 4, -1\nring 0 1\nEND"); assert.ok(d[0].ok); assert.equal(r.sums(S).lit, 1, "a place on its own is dark");
  d = run(S, l, "ROAD: post TO the first tower"); assert.ok(d[0].ok, d[0].why); assert.equal(r.sums(S).lit, 2); S.roads[0].worn = S.events.length; assert.equal(r.sums(S).lit, 1); d = run(S, l, "MEND: the first tower TO the post"); assert.ok(d[0].ok); assert.equal(d[0].k, "mend"); assert.equal(r.sums(S).lit, 2);
  const T = r.fresh(), m = life(T); run(T, m, "BUILD: a AT 2, 5\nring 0 1\nEND\nBUILD: b AT 5, 5\nring 0 1\nEND"); assert.equal(r.sums(T).lit, 2, "one stands on a well, the other doesn't");
});
test("an agent's word can't get past the facts", () => {
  const S = r.fresh(), l = life(S), no = t => { const d = run(S, l, t)[0]; assert.equal(d.ok, false, t); return d.why; };
  no("BUILD: x AT 14, 0\nring 0 1\nEND"); no("BUILD: x AT 1, 1\nring 0 1\nEND"); no("BUILD: x\nring 0 1\nEND"); no("BUILD: x AT 5, 5\nnothing\nEND"); no("BUILD: the first tower AT 5, 5\nring 0 1\nEND"); no("ADD: the first tower\nring 0 1\nEND"); no("TAKE DOWN: the first tower"); no("ROAD: x TO y"); no("BUILD: x AT 5, 5\n" + "ring 0 3\n".repeat(12) + "END"); assert.equal(l.stuff, r.STUFF, "what isn't built costs nothing"); assert.equal(S.places.length, 1);
  for (const t of ["ring 1e9 1", "ring 0 4", "ring -1 1", "line 0 0 0 0 0 11"]) assert.ok(!r.shape(t) || r.shape(t).no, t); assert.equal(r.shape("ring 0 1").cost, 6.3); assert.ok(r.drawn(r.shape("posts 1 0 1 9999")).length <= 16);
  const a = run(S, l, "BUILD: <img src=x> AT 5, 5\nring 0 1\nEND"); assert.ok(a[0].ok); const o = life(S); run(S, o, "ROAD: <img src=x> TO the first tower"); assert.equal(run(S, o, "TAKE DOWN: <img src=x>")[0].ok, false, "a lit place someone else made stays");
});
test("a life is four calls and never more, and one that never spoke leaves nothing", async () => {
  const S = copy(KEPT); let n = 0; const l = await r.live(S, async (t, on) => { n++; assert.ok(JSON.stringify(t).length < 200000); on("hel"); return n < 4 ? "hello\nBUILD: p" + n + " AT " + (n * 4 - 12) + ", 11\nring 0 0.2\nEND" : "bye\nWORDS: done"; }, () => {}); assert.equal(n, 4); assert.equal(l.words, "done"); assert.equal(l.state, "ended");
  const T = copy(KEPT), m = await r.live(T, async () => { throw { code: "not_granted" }; }, () => {}); assert.ok(m.unborn); assert.deepEqual(T, KEPT);
  let k = 0; const U = copy(KEPT), s = await r.live(U, async () => { if (k++) throw { code: "cancelled" }; return "x\nNOTE: the nest\nstill warm\nEND"; }, () => {}); assert.equal(s.state, "stopped"); assert.equal(r.find(U, "the nest").note, "still warm");
});
test("the city that is kept is what the nine agents wrote", async () => {
  assert.equal(KEPT.lives.length, 9); const parts = new Set(); for (const l of KEPT.lives) { const T = JSON.parse(fs.readFileSync(path.join(root, "said", l.name + ".json"), "utf8")); assert.equal(T.length, r.TURNS); for (const t of T) for (const s of r.parse(t).steps) for (const x of s.lines || []) { const p = r.shape(x); if (p && !p.no) parts.add(l.n + " " + p.k + " " + p.v.join(" ")); } assert.deepEqual(l.said, T.map(r.aloud)); }
  for (const p of KEPT.places) for (const q of p.parts) assert.ok(parts.has(q.by + " " + q.k + " " + q.v.join(" ")), p.name + ": " + q.k); assert.equal(r.sums(KEPT).lit, r.sums(KEPT).places);
});
test("every point drawn is inside the space, and the page is what its sources give", () => {
  const D = require("../life/deep/data")(), B = plan.BOX, full = r.fresh(), l = life(full); for (let i = 0; i < 24; i++) { l.stuff = 999; const a = i / 24 * 2 * Math.PI; run(full, l, "BUILD: e" + i + " AT " + (Math.cos(a) * 11.9).toFixed(1) + ", " + (Math.sin(a) * 11.9).toFixed(1) + "\nring 10 3\nball 5 3 9\nEND"); }
  for (const S of [KEPT, full, r.fresh()]) for (const q of plan.draw(S, D, [{ x: 0, z: 12, parts: [r.shape("ring 9 3")], by: 3 }], S.places[1])) ["x", "y", "z"].forEach((k, i) => assert.ok(q[k] >= B.min[i] && q[k] <= B.min[i] + B.size[i], k + q[k]));
  const page = fs.readFileSync(path.join(root, "darkcity.html"), "utf8"); assert.equal(page, require("../city/build").build()); assert.doesNotMatch(page, /innerHTML|insertAdjacentHTML|document\.write|AudioContext|speechSynthesis|<audio/); new Function(/<script>([\s\S]*)<\/script>/.exec(page)[1]);
});
