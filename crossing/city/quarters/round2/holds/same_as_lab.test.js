/* HOLDS: minds.js on minds.json against telepathy_vocab.py, all 5,175 words, 288 shared. lab_answers_288.json is from ../score.py:
   "lab" = the lab's receiver on the lab's full tables, "labWithPageChanges" = the same on the page's tables, with folds i % 8 and
   0.003 of the mean added to the diagonal */
const test = require("node:test"), assert = require("node:assert"), fs = require("node:fs"), path = require("node:path");
const CITY = process.env.CITY_DIR || path.join(__dirname, "..", "..", ".."), L = require("./lab_answers_288.json");
test("the page's receiver answers as the lab's does", () => {
  const mind = new Function(fs.readFileSync(path.join(CITY, "worlds", "minds.js"), "utf8") + "; return mind;")(); mind.open(JSON.parse(fs.readFileSync(path.join(CITY, "worlds", "minds.json"), "utf8")));
  const g = mind.learn(288); let r; while (!(r = g.next()).done); const a = L.lab.map((_, w) => mind.hear(r.value, mind.sends(w, 288))), same = l => a.filter((y, w) => y === l[w]).length, right = a.filter((y, w) => y === w).length;
  assert.strictEqual(a.length, 5175); assert.ok(right >= 4950, "right " + right); assert.ok(same(L.lab) >= 5020, "same answer as the lab's " + same(L.lab)); assert.ok(same(L.labWithPageChanges) >= 5170, "same answer with the page's two changes " + same(L.labWithPageChanges));
});
