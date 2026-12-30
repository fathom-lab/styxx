const test = require("node:test"), assert = require("node:assert"), fs = require("node:fs"), path = require("node:path");
const CITY = process.env.CITY_DIR || path.join(__dirname, "..", "..", ".."), at = f => fs.readFileSync(path.join(CITY, "worlds", f), "utf8");
const DATA = JSON.parse(at("minds.json"));
/* the page's own telepathy view: its two pieces of line.js (what is said, and "one mind to another") run as they stand, with
   the screen replaced by a list of the letters drawn */
function view(items = [], data = DATA) {
  const src = at("line.js").split("\r\n").join("\n"), cut = (a, b) => { const i = src.indexOf(a), j = src.indexOf(b, i + 1); assert.ok(i >= 0 && j > i, "line.js has changed shape: " + a.slice(0, 40)); return src.slice(i, j); };
  const plain = /PLAIN = (new Set\(.*?\.split\(" "\)\))/.exec(src), help = /^const NUM = .*$/m.exec(src), bare = /bare = (w => .*?, ""\))/.exec(src); assert.ok(plain && help && bare, "line.js has changed shape");
  const body = "const TYPE = JSON.parse(TYPED);\n" + at("minds.js") + "\n" + help[0] + "\nconst bare = " + bare[1] + ", PLAIN = " + plain[1] + ", chars = t => [...t], el = {}, $ = i => el[i] || (el[i] = { value: '', textContent: i === 'minds' ? MINDS : '', classList: { toggle() {} }, blur() {}, focus() {} });\n" +
    "let head = '', say = '', buttons = [], drawnNow = []; const tell = (h, t) => { head = h; say = t; }, but = (t, f) => ({ t, f }), ways = (...l) => { buttons = l.filter(Boolean); }, letter = (A, p, size, X, q, Y, s, ink) => { drawnNow.push({ c: q, size, ink }); for (let i = 0; i < 16; i++) A.push(0); }, runOf = A => { for (let i = 0; i < 16; i++) A.push(0); return 0; };\n" +
    "const gl = new Proxy({}, { get: () => () => 0 }), eye = { e: [0, 0, 74], l: [0, 0, 0] }, drag = {}, W = 1200, H = 800, tall = false, LIVE = '', lineV = 0, lineB = 0, END = 1, pen = 1; let mode = 'whole', life = 0, since = 0, follow = null, more = null, nightTo = 0, wrote = null, choosing = false, asking = false, going = false, shown = '', open = 1; const finish = () => {}, back = () => {}, again = () => { shown = ''; words(); };\n" +
    cut("function words() {", "\n}\n") + "\n}\n" + cut("const STEPS = [", "\n// ----") +
    "\nreturn { mind, STEPS, heardAt, sayings, toTwo, ownWords, sendOwn, el, two: () => two, text: () => [head, say, el.note ? el.note.textContent : ''].join(' | '), frame: dt => { drawnNow = []; strands(dt); return drawnNow; } };";
  return new Function("items", "TYPED", "MINDS", body)(items, at("type.json"), JSON.stringify(data));
}
const toStep = (v, n) => { for (let i = 0; i < 20000 && v.two().step < n; i++) v.frame(0.1); assert.strictEqual(v.two().step, n); };
const typed = t => { const v = view(); v.toTwo({ who: "x", t: "", w: ["whale"] }); v.ownWords(); v.el.text.value = t; v.sendOwn(); return v; };

/* HOLDS: what a person sees on the receiver's side is what hear gave, never before it was worked out */
const heardSide = v => v.frame(0).filter(l => l.size === 1.12).map(l => l.c).join("");
test("nothing is shown as heard until the working-out for that step is done", () => {
  const v = view(); v.toTwo({ who: "x", t: "", w: ["tower", "whale", "game"] }); let calls = 0; const hear = v.mind.hear; v.mind.hear = (...a) => { calls++; return hear(...a); };
  for (let i = 0; i < 3000 && v.two().step < 6; i++) { const s = v.two().step; v.frame(0.1); if (v.two().step < 0) { assert.ok(v.two().said.every(h => h === null)); assert.strictEqual(calls, 0); } else if (v.two().step !== s) assert.ok(v.heardAt.has(v.STEPS[v.two().step])); }
  assert.strictEqual(v.two().step, 6); assert.ok(calls >= 21);
});
test("the words shown are the ones hear names, right or wrong, and hear is handed only the distances", () => {
  const v = view(); v.toTwo({ who: "x", t: "", w: ["tower", "whale", "game"] }); const other = v.mind.find("music"), handed = []; v.mind.hear = (...a) => { handed.push(a); return other; };
  toStep(v, 6); v.frame(1); assert.deepStrictEqual(v.two().said.map(h => h.y), [other, other, other]); const s = heardSide(v); assert.strictEqual(s.split("music").length - 1, 3, s); assert.match(v.text(), /heard 0 of 3/);
  for (const a of handed) { assert.strictEqual(a.length, 2); assert.ok(a[1] instanceof Float32Array && a[1].length === a[0].k); }
});
