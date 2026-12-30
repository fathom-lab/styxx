/* HOLDS: the receiver answers from the distances alone. Sender's table gone, another word's distances, places mixed up */
const test = require("node:test"), assert = require("node:assert"), fs = require("node:fs"), path = require("node:path");
const CITY = process.env.CITY_DIR || path.join(__dirname, "..", "..", ".."), src = fs.readFileSync(path.join(CITY, "worlds", "minds.js"), "utf8"), txt = fs.readFileSync(path.join(CITY, "worlds", "minds.json"), "utf8");
const fresh = () => { const mind = new Function(src + "; return mind;")(); return { mind, D: mind.open(JSON.parse(txt)) }; }, learn = (m, k) => { const g = m.learn(k); let r; while (!(r = g.next()).done); return r.value; };
const some = [...Array(5175).keys()].filter(w => w % 9 === 0);
for (const k of [16, 96, 288]) test("with " + k + " shared words the answers are the same when the sender's table of the words sent is gone before learning", () => {
  const a = fresh(), R = learn(a.mind, k), before = some.map(w => a.mind.hear(R, a.mind.sends(w, k)));
  const b = fresh(), sent = some.map(w => Float32Array.from(b.mind.sends(w, k))); b.D.minds[0].T.fill(NaN); const Q = learn(b.mind, k);
  assert.deepStrictEqual(sent.map(s => b.mind.hear(Q, s)), before);
  /* told to look at another word than the page would show, it names what the distances say */
  assert.deepStrictEqual(some.map((_, i) => b.mind.hear(Q, sent[(i + 50) % sent.length])), some.map((_, i) => before[(i + 50) % sent.length]));
  if (k > 16) { let ok = 0; sent.forEach((s, i) => { if (b.mind.hear(Q, s.slice().reverse()) === some[i]) ok++; }); assert.ok(ok <= 5, "backwards it still names " + ok); }
});
test("hear reads the k distances and nothing else of what it is handed", () => {
  const { mind } = fresh(), R = learn(mind, 96), seen = new Set(); mind.hear(R, new Proxy(Float32Array.from(mind.sends(1234, 96)), { get(o, p) { seen.add(String(p)); return o[p]; } }));
  assert.deepStrictEqual([...seen].sort((a, b) => a - b), [...Array(96).keys()].map(String));
});
