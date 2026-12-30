/* GUARDS: what is seen to arrive adds up to what was given. On the saved city the page says 222 was given: 172 to the shared fund (84 of it for the long letter, see cases/letter_pay_called_a_gift), 40 seen to
   arrive over a later stretch of the one it was for, and 10 for Noon, who has said nothing since (it is drawn going inwards, like the fund's) */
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

const gold = l => l.filter(q => q.ink === 11);
test("every gift leaves with its own number, and arrives once, with its number and its giver's name, over the next words of the right one", () => {
  const p = page(saved()).prepared(), gave = p.items().filter(x => x.k === "paid" && x.to), sum = l => l.reduce((a, x) => a + x.amt, 0); let come = 0, wait = 0, fund = 0; const labels = new Map(); p.followGold(); const told = +/gave ([\d,]+) more away/.exec(p.text())[1].replace(/,/g, "");
  for (const it of said(p)) for (let s = it.s0; s < Math.min(it.s1, it.s0 + 14); s += 1) gold(p.look(s)).forEach(q => { if (!labels.has(it.n)) labels.set(it.n, new Set()); labels.get(it.n).add(q.t); });
  for (const x of gave) { const left = new Set(); for (let s = x.s0; s < x.s1; s += 0.1) { p.stand(s); gold(p.frame()).forEach(q => left.add(q.t)); } assert.deepStrictEqual([...left], [String(x.amt)]); if (x.to === "the fund they share") { fund += x.amt; continue; }
    const next = said(p).find(q => q.n > x.n && q.who === x.to), label = x.amt + "from" + x.who; if (!next) { wait += x.amt; continue; } assert.ok(labels.get(next.n) && labels.get(next.n).delete(label), label + " is not over " + x.to + "'s next words"); come += x.amt; }
  assert.deepStrictEqual([...labels.values()].flatMap(s => [...s]), [], "arrivals that nobody gave"); assert.strictEqual(sum(gave), told); assert.strictEqual(come + wait + fund, told); assert.deepStrictEqual([come, wait, fund], [40, 10, 172]);
});
