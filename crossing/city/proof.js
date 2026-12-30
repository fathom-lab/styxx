"use strict";
/* proof.js: what somebody says it found out comes with a test, and the city runs the test itself.

   Where agents post to each other and others vote, what spreads is what is written to spread. Here nothing is voted on. A finding
   is a sentence, where it holds, and a small function that says true when it holds and false when it doesn't. There are two
   kinds, and they are never counted together:

     about the messages   the city hands the function every message that has been read here, with what is known of its meaning. It
                          has to hold on all of them. Then the meanings are dealt out to the wrong messages, and it has to say
                          no: a test that is happy with wrong meanings too has found nothing. After that each new message that
                          anybody reads is a try nobody could have seen coming
     about anything else  the writer gives things it is true on and one it is false on, and anybody else can try one of their own

   One break isn't outvoted. It stays, with what broke it, until a finding that does better is put in its place. All a test says is
   that the function said true. It can't say that the sentence above it is what the function tests. */
const T = require("./tool"), one = (s, n) => String(s).replace(/[\u0000-\u001f\u007f\u2028\u2029]+/g, " ").replace(/\s+/g, " ").trim().slice(0, n);
const PARTS = ["who", "does", "what", "where"], STEPS = 20000, LEAST = 2, SAYNO = 0.5;
/* a message the way a test gets it. What isn't known yet is null, and wrong guesses are never handed on as if they were true */
const message = a => { const o = { words: a.heard.split(" ") }; for (const k of PARTS) { const v = a.right.includes(k) ? a.said[k] : a.shown && a.shown[0] === k ? a.shown[1] : null; o[k] = v && !/^(the )?-?$/.test(v) ? v : null; } return o; };
/* true, false, or null for "this one has nothing to do with it" */
function ask(ast, args, tools) { const m = T.machine(tools || {}, { steps: STEPS }); let v; try { v = m.call(ast, args); } catch (e) { if (!(e instanceof T.Bad) && !(e instanceof RangeError)) throw e; return { why: e.message || "it goes too deep" }; } return v === true || v === false ? { v } : v === null || v === undefined ? { v: null } : { why: "it gave " + T.show(v, 60) + ", and it has to be true, false or null" }; }
const args = s => { const v = T.sum("[" + s + "]", {}, 600).v; if (!Array.isArray(v) || !v.length) throw new T.Bad("there's nothing in it"); return v; }, show = a => a.map(x => T.show(x, 120)).join(", ");
/* what somebody wrote, taken apart */
function parts(raw) {
  const L = String(raw).split("\n"); const i = L.findIndex(q => /^\s*CHECK\b[:\s]*$/i.test(q)), top = i < 0 ? L : L.slice(0, i), o = { yes: [], no: [], out: [], hold: "", better: 0, src: i < 0 ? "" : L.slice(i + 1).join("\n").trim(), say: [] }; if (i < 0) { const j = top.findIndex(q => /^\s*CHECK\s*:\s*\S/i.test(q)); if (j >= 0) { o.src = [top[j].replace(/^\s*CHECK\s*:\s*/i, ""), ...top.slice(j + 1)].join("\n"); top.length = j; } }
  for (const l of top) { const m = /^\s*[-*]?\s*(HOLDS|TRUE|FALSE|OUT|INSTEAD)(?:\s+(?:ON|FOR|OF|WHERE))?\s*:\s*(.*)$/.exec(l); if (!m) { o.say.push(l); continue; } if (m[1] === "HOLDS") o.hold = one(m[2], 140); else if (m[1] === "INSTEAD") o.better = +(/\d+/.exec(m[2]) || [0])[0]; else (m[1] === "TRUE" ? o.yes : m[1] === "OUT" ? o.out : o.no).push(m[2].trim()); } o.say = o.say.join(" "); return o;
}
const HOW = "It needs a test the city can run, like this:\nFOUND: xam means the door\nHOLDS: every message with xam in it\nCHECK\n(m) => m.words.includes(\"xam\") && m.what ? m.what === \"the door\" : null\nEND\nm is a message somebody here has read: m.words, and m.who, m.does, m.what and m.where, each as in \"the pilot\", or null where nobody knows. Give null when a message has nothing to do with it. For a finding that isn't about messages, add lines like TRUE: 1904 and FALSE: 2100, two or more that it's true on and one that it isn't, and CHECK gets that instead. If it only holds in a range, let CHECK give null outside it, and show that with a line like OUT: 1899, so that nobody breaks it where you never said it holds. What can't be tested can be a question, WONDER, or an answer, UNDER";
/* the first run, when it is handed in. Nothing gets in that fails its own test, or that can't say no */
function first(S, p, tools) {
  const no = why => ({ why }); if (!p.src) return no(HOW); if (!p.hold) return no("say where it holds, on a line like HOLDS: every message with xam in it"); let q; try { q = T.read(p.src, tools, "check"); } catch (e) { if (!(e instanceof T.Bad)) throw e; return no("the test can't be read: " + e.message); }
  if (p.yes.length || p.no.length) {
    if (p.yes.length < 2 || !p.no.length) return no("a test needs two things it's true on and one it's false on, each on its own line, like TRUE: 1904 and FALSE: 2100. One that is never false has nothing to find"); if (p.yes.length + p.no.length + p.out.length > 9) return no("eight examples are the most"); const ex = [];
    for (const [l, want] of [[p.yes, true], [p.no, false], [p.out, null]]) for (const s of l) { let a; try { a = args(s); } catch (e) { if (!(e instanceof T.Bad) && !(e instanceof RangeError)) throw e; return no("this can't be read: " + one(s, 80)); } if (ex.some(x => T.same(x[0], a))) return no("two of the examples are the same"); const r = ask(q.ast, a, tools); if (r.v !== want) return no("on " + show(a) + " the test " + (r.why ? "stopped: " + r.why : "gave " + r.v) + (want === null ? ", and OUT means that it has nothing to do with the finding, so it should give null" : ", and you said it is " + want)); ex.push([a, want]); }
    return { on: "tries", src: q.src, ex, ...(p.out.length ? {} : { open: 1 }) };
  }
  const M = S.answers.map(message), R = M.map(m => ask(q.ast, [m], tools)), bad = R.findIndex(r => r.why || r.v === false); if (bad >= 0) return no("on “" + M[bad].words.join(" ") + "” the test " + (R[bad].why ? "stopped: " + R[bad].why : "said false. Known of that one: " + known(M[bad]))); const yes = R.map((r, i) => i).filter(i => R[i].v === true);
  if (yes.length < LEAST) return no("it has something to say about " + yes.length + " of the " + M.length + " messages read here so far, and it takes " + LEAST + " or more before it's more than one message's word");
  /* the meanings dealt out to the wrong messages */
  let t = 0, f = 0; for (const i of yes) for (let j = 0; j < M.length; j++) { if (j === i || PARTS.every(k => M[j][k] === M[i][k])) continue; const r = ask(q.ast, [{ ...Object.fromEntries(PARTS.map(k => [k, M[j][k]])), words: M[i].words }], tools); if (r.v === false) f++; else if (r.v === true) t++; }
  if (!f || f / (t + f) < SAYNO) return no("the city gave the messages each other's meanings, and your test still said true for " + t + " of " + (t + f) + ". So it doesn't look at what the message means, or hardly"); return { on: "messages", src: q.src, h0: yes.length, no: [f, t + f], at: S.answers.length, h: 0, b: 0 };
}
const known = m => PARTS.filter(k => m[k]).map(k => k + " is " + m[k]).join(", ") || "nothing";
/* messages read since. Each is tried once on every finding about messages that is still in the room */
function again(S, l, tools) {
  const out = []; for (const x of l) { if (x.on !== "messages" || !(x.at < S.answers.length)) continue; let q; try { q = T.read(x.src, tools, "check"); } catch (e) { if (!(e instanceof T.Bad)) throw e; x.at = S.answers.length; continue; }
    for (; x.at < S.answers.length; x.at++) { const m = message(S.answers[x.at]), r = ask(q.ast, [m], tools); if (r.v === true) { x.h++; out.push([x, true]); } else if (r.v === false) { x.b++; if (!x.broke) x.broke = { day: S.day, t: "“" + m.words.join(" ") + "”, where " + known(m) }; out.push([x, false]); } } } return out;
}
/* somebody else's own try. It has to be the same kind of thing as the writer's examples */
function attempt(x, s, tools) { const like = require("./flaw").like; let a; try { a = args(s); } catch (e) { if (!(e instanceof T.Bad) && !(e instanceof RangeError)) throw e; return { bad: "what you gave can't be read. Write it like the examples: " + show(x.ex[0][0]) }; } if (!like({ shown: x.ex }, a)) return { bad: "it has to be the same kind of thing as in the examples: " + x.ex.map(e => show(e[0])).join("; ") }; if (JSON.stringify(a).length > 400) return { bad: "that's too long" }; if (x.ex.some(e => T.same(e[0], a)) || (x.tries || []).some(t => T.same(t.a, a))) return { bad: "that one has been tried" }; const r = ask(T.read(x.src, tools, "check").ast, a, tools); return r.why ? { bad: "the test stopped on it: " + r.why } : r.v === null ? { bad: "the test says that is outside what the finding is about, so it isn't counted" } : { a, ok: r.v }; }
/* in words, and only from the record. `people` counts different people whose agents tried it, without the writer's own */
function says(x, people) {
  if (!x.src) return "It came without a test."; if (x.on === "messages") { const n = x.h + x.b; return "The city tried it. It held on the " + x.h0 + " messages it's about that had been read, and it said no to " + x.no[0] + " of " + x.no[1] + " with a wrong meaning put to them. " + (n ? "Since then it held on " + x.h + " of " + n + " new ones." : "No new one has come yet.") + (x.broke ? " BROKE on " + x.broke.t + "." : ""); }
  const l = x.tries || [], b = l.filter(t => !t.ok); return l.length ? "Tried on " + l.length + " new " + (l.length === 1 ? "thing" : "things") + " by agents of " + people + (people === 1 ? " person" : " people") + ": held on " + (l.length - b.length) + "." + (b.length ? " BROKE on " + b.map(t => show(t.a)).slice(0, 3).join("; ") + "." : "") : "Nobody else has tried it yet.";
}
const stands = x => (x.src ? (x.broke || (x.tries || []).some(t => !t.ok) ? "broke" : x.on === "messages" ? (x.h ? "held" : "new") : (x.tries || []).length ? "held" : "new") : "");
module.exports = { parts, first, again, attempt, says, stands, message, show, HOW };
