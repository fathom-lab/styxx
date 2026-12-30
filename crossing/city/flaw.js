"use strict";
/* Work for when the city has tools that do its old work.

   Two who lived a day here called the jobs dull: sums that a tool on the shelf does by itself, and words to look up. So once
   there is a tool for a kind of job, half of those give way to this one. Something in a tool from the shelf has been changed,
   one small thing, and it still gets its examples right. What does it have to be given to go wrong? Code can check any answer,
   by giving the same thing to both. There is no one right answer, no tool does it all, and there is more of it to do with
   every tool that anybody makes. */
const T = require("./tool"), W = require("./shop"), { rng } = require("../lib/chance"), SEED = 60029, STEPS = 20000, LONGEST = 460, PROBES = 12;
/* the small changes. Never inside a text, where they'd change nothing or be seen at once */
const SWAPS = [[/<=/g, "<"], [/>=/g, ">"], [/(?<![<=>])<(?![<=])/g, "<="], [/(?<![=<>-])>(?![>=])/g, ">="], [/\s*\+\s*1\b(?!\d|\.)/g, ""], [/\s*-\s*1\b(?!\d|\.)/g, ""], [/&&/g, "||"], [/\|\|/g, "&&"], [/Math\.floor/g, "Math.round"], [/Math\.ceil/g, "Math.floor"], [/Math\.round/g, "Math.floor"], [/Math\.max/g, "Math.min"], [/Math\.min/g, "Math.max"], [/\b([2-9]|[1-9]\d{1,3})\b(?!\.)/g, m => String(+m + 1)], [/\b([1-9]|[1-9]\d{1,3})\b(?!\.)/g, m => String(+m - 1)], [/\b0\b(?!\.)/g, "1"], [/ \+ /g, " - "], [/ - /g, " + "], [/===/g, "!=="]];
function changes(src) { const inside = new Set(); let q = ""; for (let i = 0; i < src.length; i++) { const c = src[i]; if (q) { inside.add(i); if (c === "\\") inside.add(++i); else if (c === q) q = ""; } else if (c === '"' || c === "'" || c === "`") { q = c; inside.add(i); } } const out = []; for (const [re, to] of SWAPS) for (const m of src.matchAll(re)) if (!inside.has(m.index)) out.push([m.index, m[0].length, typeof to === "string" ? to : to(m[0])]); return out; }
const go = (ast, a) => { try { const v = T.machine({}, { steps: STEPS }).call(ast, structuredClone(a)); return { v }; } catch (e) { if (!(e instanceof T.Bad) && !(e instanceof RangeError)) throw e; return { why: e.message || "it goes too deep" }; } };
const differ = (a, b) => a.why === undefined && a.v !== undefined && a.v !== null && a.v === a.v && (b.why !== undefined || !T.same(a.v, b.v));
const casesOf = (S, t, r) => { const o = !t.own && W.order(t.name); return o ? W.cases(o, r, PROBES + 3) : t.cases || []; };
/* only a tool that stands by itself. `need` leaves out a tool that is named in one and was never needed for its pay, so what the
   code names is what counts. On the first night with the residents moved in, one of those stopped the whole city */
const fit = S => { const K = W.known(S); return W.shop(S).tools.filter(t => !t.own && t.src.length <= LONGEST && !K[t.name].uses.length && !t.args.some(a => /=>/.test(a)) && (W.order(t.name) || (t.cases || []).length >= 6)); };
function make(S, id) {
  const r = rng(SEED + id * 37), l = fit(S); if (!l.length) return null;
  for (let k = 0, left = 60; k < 6 && left > 0; k++) {
    const t = r.pick(l), C = casesOf(S, t, r), was = T.read(t.src, {}, t.name), can = changes(was.src), right = C.map(c => go(was.ast, c[0]));
    for (let i = 0; i < 16 && can.length && left-- > 0; i++) {
      const [at, n, to] = can.splice(r.int(0, can.length - 1), 1)[0], src = was.src.slice(0, at) + to + was.src.slice(at + n); let q; try { q = T.read(src, {}, t.name); } catch (e) { if (!(e instanceof T.Bad)) throw e; continue; }
      const wrong = i => differ(right[i], go(q.ast, C[i][0])); if (wrong(0) || wrong(1) || wrong(2)) continue; const bad = C.map((c, i) => i > 2 && wrong(i)), n1 = bad.filter(Boolean).length; if (!n1 || n1 * 2 > C.length - 3) continue;
const j = { tool: t.name, args: t.args, src, was: was.src, shown: C.slice(0, 3).map(c => [c[0], c[1]]) }, at1 = bad.findIndex((x, i) => x && like(j, C[i][0])); if (at1 < 0) continue; return { ...j, truth: C[at1][0] };
    }
  }
  return null;
}
/* the same kind of thing as in the examples. Handing in nothing, or a text where a number goes, breaks any tool and finds nothing out */
const nums = v => (typeof v === "number" ? [v] : Array.isArray(v) ? v.flatMap(nums) : []), kinds = v => (Array.isArray(v) ? [...new Set(v.flatMap(x => [...kinds(x)].map(k => "[" + k)))].concat(v.length ? [] : ["["]) : [v === null ? "null" : typeof v]);
function like(j, a) { if (!Array.isArray(a) || a.length !== j.shown[0][0].length) return false; return a.every((v, i) => { const E = j.shown.map(c => c[0][i]), K = new Set(E.flatMap(kinds)), N = E.flatMap(nums), n = nums(v); return kinds(v).every(k => K.has(k) || (k.endsWith("[") && [...K].some(q => q.startsWith(k)))) && n.every(x => Number.isFinite(x) && (Number.isInteger(x) || !N.every(Number.isInteger)) && (x >= 0 || N.some(y => y < 0)) && Math.abs(x) <= 1e9); }); }
const put = (j, a) => j.tool + "(" + a.map(x => JSON.stringify(x)).join(", ") + ")";
const say = (S, j) => "Somebody changed one small thing in " + j.tool + ". LOOK: " + j.tool + " shows it as it should be. Now it reads:\n   " + j.src.split("\n").join("\n   ") + "\n   It still gets these right: " + j.shown.map(c => put(j, c[0]) + " is " + T.show(c[1], 120)).join("; ") + ". Give it something of the same kind that it gets wrong.";
function judge(j, t) {
  const m = /given\s*:\s*([^\n]*)/i.exec(t), none = { right: 0, wrong: 0, each: [14, 8, 9], tell: "" }; if (!m) return none; const s = m[1].trim().replace(/^`|`\.?$/g, ""), a = s.indexOf("("), z = s.lastIndexOf(")"); let v; try { v = T.sum("[" + (a > 0 && s.slice(0, a).trim() === j.tool && z > a ? s.slice(a + 1, z) : s) + "]", {}, 1500).v; } catch (e) { if (!(e instanceof T.Bad) && !(e instanceof RangeError)) throw e; return none; }
  if (!like(j, v)) return none; const x = go(T.read(j.was, {}, j.tool).ast, v), y = go(T.read(j.src, {}, j.tool).ast, v), ok = differ(x, y), show = q => (q.why === undefined ? T.show(q.v, 80) : "nothing, because " + q.why);
  return { right: ok ? 1 : 0, wrong: ok ? 0 : 1, each: [14, 8, 9], tell: ok ? "right. It gives " + show(y) + " and should give " + show(x) : "wrong. It gives " + show(y) + ", as it should. On " + put(j, j.truth) + " it goes wrong" };
}
module.exports = { like, make, say, judge, changes, fit, how: "given: the tool with what goes in, like in the examples", most: 14 };
