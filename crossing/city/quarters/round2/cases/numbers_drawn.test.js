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

/* FAULT: the numbers drawn as crossing are always the first 40 distances. With 16 or 32 shared words the receiver is handed only 16
   or 32. Here distances 17 to 40 of one word are changed: with 16 shared words the picture should not change */
test("with 16 shared words, no distance is drawn that the receiver isn't given", () => {
  const draw = data => { const v = view([], data); v.toTwo({ who: "x", t: "", w: ["tower"] }); for (let i = 0; i < 20000 && !v.heardAt.has(288); i++) v.frame(0); let s = ""; for (let i = 0; i < 300 && v.two().step < 1; i++) { const l = v.frame(0.05).filter(q => q.size === 0.5).map(q => q.c).join(""); if (v.two().step === 0) s += l + "\n"; } assert.ok(s.length > 200); return s; };
  const w = DATA.words.indexOf("tower") - DATA.shared, q = DATA.minds[0], i = w * DATA.shared, to = q.to.slice(0, i + 16) + "A".repeat(24) + q.to.slice(i + 40), other = { ...DATA, minds: [{ ...q, to }, DATA.minds[1]] };
  assert.ok(draw(other) === draw(DATA), "distances 17 to 40 are drawn while 16 are sent");
});
