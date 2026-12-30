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

/* FAULT: nothing in the view says that Gemma picks from a list, or how long the list is. The study's RESULT, section 6, says the
   result does not license an open vocabulary, and without the length nobody can tell what luck would give */
test("somewhere in the view a person is told how many words the answer is picked from", () => {
  const v = view(); let all = ""; v.toTwo({ who: "x", t: "", w: ["tower", "whale"] }); all += v.text(); for (let s = 0; s < 7; s++) { toStep(v, s); all += v.text(); } for (let i = 0; i < 100; i++) { v.frame(0.05); all += v.text(); } v.ownWords(); all += v.text(); assert.match(all, /5,?175|5,?000|five thousand/i);
});
