/* GUARDS: the numbers seen crossing are distances the receiver is really given: each is one of the first K of the word on its way (the old
   round 2 case of the same name: it failed at a82c3bba and passes in the new view) */
const test = require("node:test"), assert = require("node:assert"), fs = require("node:fs"), path = require("node:path");
const CITY = process.env.CITY_DIR || path.join(__dirname, "..", "..", "..", ".."), at = f => fs.readFileSync(path.join(CITY, "worlds", f), "utf8");
const DATA = JSON.parse(at("minds.json")), TYPE = JSON.parse(at("type.json")), GLYPH = [...TYPE.abc], STEPS = [16, 32, 64, 96, 144, 192, 288];
const saved = () => require(path.join(CITY, "worlds", "seq.js")).seq(require(path.join(CITY, "home.js")).unpack(JSON.parse(fs.readFileSync(path.join(CITY, "city.json"), "utf8"))));
/* a small city: each entry is [who, day, words, number of the agent]. A sleep closes it, since the page has another caption for the very end */
const small = (...l) => ({ day: 1, places: [], up: [], line: l.map(([who, day, t, by = 100]) => ({ k: "said", by, who, day, w: t.split(" ").map(w => [w, 0]) })).concat({ k: "sleep", by: 100, who: "Someone", day: l[l.length - 1][1] }) });
/* the whole page as build.js puts it together, run in node. Only the browser is stood in for: what the page hands to the screen
   for the line under the line is kept, letter by letter, and put back into words (each word or number is one run of letters that share one direction) */
function page(city, data = DATA) {
  const html = require(path.join(CITY, "worlds", "build.js")).build(JSON.stringify(city), "line", "", JSON.stringify(data)), code = html.split("<script>\n")[1].split("</script>")[0], minds = html.split('id="minds">')[1].split("</script>")[0];
  let bound = null, sent = null; const el = {}, node = () => ({ textContent: "", value: "", style: { setProperty() {} }, dataset: {}, clientWidth: 1200, clientHeight: 800, classList: { toggle() {} }, focus() {}, blur() {}, setAttribute() {}, append() {}, kids: [], replaceChildren(...k) { this.kids = k; } });
  const gl = new Proxy({}, { get: (_, k) => k === "bindBuffer" ? (t, b) => { bound = b; } : k === "bufferData" ? (t, d) => { if (d instanceof Float32Array) sent = [bound, d]; } : k === "getShaderParameter" || k === "getProgramParameter" ? () => true : /^[A-Z_0-9]+$/.test(String(k)) ? 1 : () => ({}) });
  const document = { hidden: false, documentElement: node(), createElement: node, getElementById: i => i === "coin" ? null : i === "minds" ? { textContent: minds } : el[i] || (el[i] = Object.assign(node(), i === "sky" ? { getContext: () => gl } : {})) };
  const p = new Function("window", "document", "matchMedia", "requestAnimationFrame", "addEventListener", "location", "devicePixelRatio", "navigator", code +
    "\nreturn { mind, heardAt, INKS, DAY, items: () => items, score, shareOf, known2, spotAt, words, followGold, under, along1, prepare: () => { while (heardAt.size < STEPS.length) under(0.05); }, stand: s => { mode = 'ride'; pen = END; at = s; going = false; hold1 = 0; night = nightTo = 0; }, now: () => at, twoB: () => twoB };")({}, document, () => ({ matches: false }), () => 0, () => {}, { hash: "", origin: "", pathname: "" }, 1, {});
  p.text = () => el.head.textContent + " | " + el.say.textContent; p.press = t => { const b = el.ways.kids.find(b => b.textContent === t); assert.ok(b, "no button called " + t); b.onclick({ currentTarget: b }); };
  /* one frame of the line under the line: [{ t, size, ink, l }], ink is the number of the ink, l how strongly it is drawn */
  p.frame = (dt = 0.05) => { sent = null; p.under(dt); const o = []; if (!sent || sent[0] !== p.twoB()) return o; const A = sent[1]; let key = ""; for (let i = 0; i < A.length; i += 16) { const k = [...A.slice(i + 3, i + 7), ...A.slice(i + 8, i + 11), A[i + 12], A[i + 15]].join(); if (k !== key) o.push({ t: "", size: A[i + 3], ink: Math.floor(A[i + 12]), l: A[i + 15], p: [A[i], A[i + 1], A[i + 2]] }); key = k; o[o.length - 1].t += GLYPH[A[i + 7]]; } return o; };
  /* stand still at one place until everything there is worked out and fully lit, then look */
  p.look = s => { p.stand(s); for (let i = 0; i < 90; i++) p.frame(); p.words(); return p.frame(); };
  p.prepared = () => { const it = p.items().find(x => x.k !== "said"); p.stand((it.s0 + it.s1) / 2); p.prepare(); return p; };
  return p;
}
/* what stands under the line at a place: words heard or shared, and the dots, without numbers on their way and without gifts */
const under = l => l.filter(q => !/^\.+$/.test(q.t) && !/^\d\.\d\d$/.test(q.t) && q.ink !== 11), dots = l => l.filter(q => /^\.+$/.test(q.t));
const ownMind = () => { const mind = new Function(at("minds.js") + "; return mind;")(); mind.open(JSON.parse(at("minds.json"))); const R = new Map(); return { mind, hears: (w, k) => { if (!R.has(k)) { const g = mind.learn(k); let r; while (!(r = g.next()).done); R.set(k, r.value); } return mind.hear(R.get(k), mind.sends(w, k)); } }; };
/* the word as the page looks it up, worked out here on its own: small letters, nothing but letters and digits at either end */
const plain = t => t.toLowerCase().replace(/[\u2018\u2019]/g, "'").replace(/^[^\p{L}\p{N}]+|[^\p{L}\p{N}]+$/gu, ""), stage = day => STEPS[Math.min(6, Math.floor((day || 0) / 4))], near = (a, b) => Math.abs(a - b) < 1e-4;
const said = p => p.items().filter(x => x.k === "said"), score = p => { const m = /(\d+) of (\d+) words? right/.exec(p.text()); return m ? [+m[1], +m[2]] : null; };
/* a place near s where no word is just coming in, just done or just going out, so that rounding can't decide what is seen */
const steady = (p, it, s) => { let now = Math.min(s, it.s1 - 0.001); while (p.known2(it).some(u => [0.11, 1.1, 10].some(e => Math.abs(now - u.s - e) < 0.03))) now -= 0.013; return now; };

const crossing = (p, it) => { const o = []; for (let i = 0; i < 90; i++) { p.stand(it.s0); p.frame(); } for (let s = it.s0; s < it.s1; s += 0.05) { p.stand(s); o.push(...p.frame().filter(q => /^\d\.\d\d$/.test(q.t)).map(q => q.t)); } return o; };
for (const day of [0, 5, 24]) test("on day " + day + " every number drawn is one of the distances sent", () => {
  const p = page(small(["Someone", day, "tower"])).prepared(), it = said(p)[0], k = stage(day), sent = new Set([...p.mind.sends(p.mind.find("tower"), k)].map(v => v.toFixed(2))), l = crossing(p, it); assert.ok(l.length > 40); assert.deepStrictEqual(l.filter(t => !sent.has(t)), []); assert.strictEqual(new Set(l).size > 2, true);
});
test("with 16 shared words the picture does not change when the distances after the 16th do", () => {
  const w = DATA.words.indexOf("tower") - DATA.shared, q = DATA.minds[0], i = w * DATA.shared, other = to => ({ ...DATA, minds: [{ ...q, to }, DATA.minds[1]] }), draw = d => { const p = page(small(["Someone", 0, "tower"]), d).prepared(); return crossing(p, said(p)[0]).join(); };
  const now = draw(DATA); assert.strictEqual(draw(other(q.to.slice(0, i + 16) + "A".repeat(272) + q.to.slice(i + 288))), now); assert.notStrictEqual(draw(other(q.to.slice(0, i) + "A".repeat(16) + q.to.slice(i + 16))), now);
});
