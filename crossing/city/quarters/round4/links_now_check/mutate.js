/* breaks one thing in a copy of the city, runs the test that guards it, and puts the file back. node mutate.js */
"use strict";
const fs = require("node:fs"), path = require("node:path"), { spawnSync } = require("node:child_process"), C = path.join(__dirname, "copy", "crossing", "city"), H = path.join(__dirname, "..", "links_now", "holds");
const M = [
 ["(nothing changed)", "*", null, null, null],
 ["just_in: only the last new thing is shown", "just_in_one_at_a_time", "worlds/line.js", "start1(fresh1, true)", "start1(fresh1.slice(-1), true)"],
 ["just_in: the page says 'is writing'", "just_in_one_at_a_time", "worlds/line.js", 'return [w + " says",', 'return [w + " is writing",'],
 ["just_in: old sentence at the end of the line", "just_in_one_at_a_time", "worlds/line.js", "here today. Stay, and their next words will come here once they've said them.", "awake now. Stay, and you'll see the next words being written."],
 ["last words: the check for a repeat is taken out", "last_words_once", "ledger.js", "if (say && !twice)", "if (say)"],
 ["links stay: the line is worked out again each time", "links_that_stay", "ledger.js", "(S.ledge ? S.ledge.map(thaw) : derive(S))", "derive(S)"],
 ["night: the old sentence", "night_says_what_is_written_down", "worlds/line.js", "The rest of what they said is only in their own notes, if they kept it.", "The rest they forget."],
 ["waves: one starts when nothing is played", "no_wave_without_a_thing", "worlds/line.js", "if (!day1) { quiet += dt;", "if (!day1) { if (quiet === 0) ring([0, 1, 0], 0, 1); quiet += dt;"],
 ["waves: played with reduced motion too", "no_wave_without_a_thing", "worlds/line.js", 'mode === "whole" && !still && !follow', 'mode === "whole" && !follow'],
 ["names: one that makes the same link is let through", "one_name_one_agent", "home.js", "if (!linked(S, me, n)) return", "if (false) return"],
 ["names: a name that is there already is let through", "one_name_one_agent", "home.js", '|| one(n) || R.find(S, n)) return no("name", "somebody or something here has that name"); if (!linked(S, me, n)) return', '|| R.find(S, n)) return no("name", "somebody or something here has that name"); if (false) return'],
 ["pay: the line gives what each got", "pay_is_what_a_job_is_worth", "halves.js", "pay: 2 * EACH });", "pay: each });"],
 ["pay: the page doesn't speak of shares", "pay_is_what_a_job_is_worth", "worlds/line.js", ", and part of it goes to the fund and the toolmakers.", "."],
 ["read twice: what is there already is put down again", "read_twice", "ledger.js", "if (n <= q.n) continue;", ""],
 ["read twice: room entries put down again", "read_twice", "ledger.js", "if (!rooms.has(key))", "if (true)"],
 ["row for two: letters counted again", "row_for_two_without_letters", "log.js", '" solve what neither could alone"', '" solve what neither could alone, with " + e.sent + " letters between them"'],
 ["last answer: time of the first failure", "says_when_it_last_answered", "worlds/line.js", "lost = lost || heardAt1", "lost = lost || Date.now()"],
 ["last answer: an error counts as an answer", "says_when_it_last_answered", "worlds/line.js", "else if (r.status !== 304) throw 0;", ""],
 ["server: the kept line isn't saved with the city", "server_again_and_a_copy", "shared.js", "const pack = C => ({ S: home.pack(C.S), A: C.A })", "const pack = C => { const S = home.pack(C.S); delete S.ledge; return { S, A: C.A }; }"],
 ["server: the day isn't played again after a fall", "server_again_and_a_copy", "keep.js", "if (done[k].off) continue; await X.apply(C, e);", "if (done[k].off) continue; continue; await X.apply(C, e);"],
 ["server: the kept line starts empty after a restart", "server_again_and_a_copy", "shared.js", "return { S: home.unpack(o.S), A:", "const S9 = home.unpack(o.S); if (S9.ledge) S9.ledge = S9.ledge.slice(3); return { S: S9, A:"],
 ["waves named: in the page's own text", "waves_are_not_called_a_finding", "worlds/line.js", "The city's record, not one of its agents.", "The city's record, in harmony."],
 ["waves named: only put together while it plays", "waves_are_not_called_a_finding", "worlds/line.js", '", played back"', '", played back as wa" + "ves"'],
];
const only = process.argv[2];
for (const [why, t, f, a, b] of M) { if (only && !why.startsWith(only)) continue; let was; const file = f && path.join(C, f); if (f) { was = fs.readFileSync(file, "utf8"); if (was.split(a).length !== 2) { console.log("NOT DONE, found " + (was.split(a).length - 1) + " times: " + why); continue; } fs.writeFileSync(file, was.replace(a, () => b)); const k = spawnSync(process.execPath, ["--check", file]); if (k.status) console.log("DOESN'T PARSE: " + why); }
  try { for (const n of t === "*" ? fs.readdirSync(H).filter(x => x.endsWith(".test.js")) : [t + ".test.js"]) { const r = spawnSync(process.execPath, ["--test", "--test-force-exit", "--test-reporter=tap", n], { cwd: H, timeout: 60000, env: { ...process.env, CITY_DIR: C }, encoding: "utf8" }), l = r.stdout.split("\n"), e = l.find((x, i) => /error: '/.test(x)) || (l[l.findIndex(x => /error: \|-/.test(x)) + 1] || ""); console.log(why + " | " + n.replace(".test.js", "") + " | " + l.filter(x => /^(not )?ok/.test(x)).map(x => x.replace(/ - .*/, "")).join(", ") + " | " + e.trim().slice(0, 130)); } }
  finally { if (f) fs.writeFileSync(file, was); } }
