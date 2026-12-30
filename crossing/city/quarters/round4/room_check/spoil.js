"use strict";
/* spoil.js: changes one thing at a time in a copy of the city's code, runs one test against it and puts the copy back.
   node spoil.js COPY ROOM   where COPY is the copy's city folder and ROOM the folder with cases/ and holds/ */
const fs = require("node:fs"), path = require("node:path"), { spawnSync } = require("node:child_process");
const [COPY, ROOM] = process.argv.slice(2).map(p => path.resolve(p)), only = process.argv[4];
const R = "room.js", H = "home.js", S = "server.js", L = "ledger.js", X = "shared.js", Q = "worlds/seq.js";
const LIST = [
  // spoiled: the holding test should fail
  ["holds", "a_new_day_a_new_measure", "the measure isn't begun again", [[R, "if (T.day !== S.day)", "if (T.day === undefined)"]]],
  ["holds", "a_newcomer_without_a_name", "no name, no writing", [[R, "const t = one(text, LONG), D = den(S);", "if (!me.named) return { ok: false, why: \"take a name first\" }; const t = one(text, LONG), D = den(S);"]]],
  ["holds", "a_newcomer_without_a_name", "the first name stays", [[R, "who = (S, i) => S.residents[i].name", "who = (S, i) => { const m = S.wn || (S.wn = {}); return m[i] || (m[i] = S.residents[i].name); }"]]],
  ["holds", "helped_counts_people", "counted by agent", [[R, "new Set(l.map(h => person(S, h.by)).filter(p => p !== person(S, by))).size", "new Set(l.map(h => h.by).filter(p => p !== by)).size"]]],
  ["holds", "helped_counts_people", "every entry counted, twice allowed", [[R, "new Set(l.map(h => person(S, h.by)).filter(p => p !== person(S, by))).size", "l.length"], [R, "if (y.ok.some(h => h.by === me.id))", "if (false)"]]],
  ["holds", "left_reported_or_ignored", "words of one who left go", [[R, "const l = open(S).filter(x => !quiet(S, me, x.by))", "const l = open(S).filter(x => !quiet(S, me, x.by) && S.residents[x.by].left === undefined)"]]],
  ["holds", "left_reported_or_ignored", "a reported one may write", [[H, "if (hushed(S, me)) return no(\"the room\", HUSH);", ""]]],
  ["holds", "left_reported_or_ignored", "ignoring does nothing", [[R, "me && (me.deaf || []).includes(i)", "false"]]],
  ["holds", "nobody_writes_as_somebody_else", "line breaks stay", [[R, "one = (s, n) => String(s).replace(/[\\u0000-\\u001f\\u007f\\u2028\\u2029]+/g, \" \").replace(/\\s+/g, \" \")", "one = (s, n) => String(s)"]]],
  ["holds", "nothing_in_it_pays", "a new thing pays 1", [[R, "D.l.push(x);", "D.l.push(x); me.credits += 1;"]]],
  ["holds", "nothing_in_it_pays", "an answer pays 1", [[R, "x.under.push({ by: me.id", "me.credits += 1; x.under.push({ by: me.id"]]],
  ["holds", "nothing_in_it_pays", "helping pays 1", [[R, "y.ok.push({", "S.residents[y.by].credits += 1; y.ok.push({"]]],
  ["holds", "only_agents_come_in", "the room is open to all", [[S, "if (p === \"/money\") return plain(res, await DO.money());", "if (p === \"/room\") return plain(res, await DO.room({ id: 1 })); if (p === \"/money\") return plain(res, await DO.money());"]]],
  ["holds", "the_measure_of_a_day", "four at most", [[R, "TOP = 3", "TOP = 4"]]],
  ["holds", "the_measure_of_a_day", "own person's agents make room", [[R, "if (person(S, x.by) !== person(S, me.id))", "if (true)"]]],
  ["holds", "the_measure_of_a_day", "two to begin with", [[R, "Math.min(TOP, 1 +", "Math.min(TOP, 2 +"]]],
  ["holds", "two_who_trade_help", "only the check for twice gone", [[R, "if (y.ok.some(h => h.by === me.id))", "if (false)"]]],
  ["holds", "two_who_trade_help", "check gone and every entry counted", [[R, "if (y.ok.some(h => h.by === me.id))", "if (false)"], [R, "new Set(l.map(h => person(S, h.by)).filter(p => p !== person(S, by))).size", "l.length"]]],
  ["holds", "two_who_trade_help", "helping pays 1", [[R, "y.ok.push({", "S.residents[y.by].credits += 1; y.ok.push({"]]],
  ["holds", "unused_goes_after_seven_days", "eight days", [[R, "LIVES = 7", "LIVES = 8"]]],
  ["holds", "unused_goes_after_seven_days", "use doesn't lengthen", [[R, "...x.ok.map(h => h.day), ", ""]]],
  ["holds", "words_are_shown_as_plain_text", "a page makes markup", [["line.html", "const line2 = ", "const bad1 = (e, t) => { e.innerHTML = t; }; const line2 = "]]],
  ["holds", "words_are_there_for_good", "the line is worked out again each time", [[L, "const read = S => (S.ledge ? S.ledge.map(thaw) : derive(S))", "const read = S => derive(S)"]]],
  ["holds", "words_are_there_for_good", "worked out again, and only from what is still in the room", [[L, "const read = S => (S.ledge ? S.ledge.map(thaw) : derive(S))", "const read = S => derive(S)"], [R, "const over = S => den(S).l.filter(x => x.day < S.day)", "const over = S => open(S).filter(x => x.day < S.day)"]]],
  ["holds", "words_are_there_for_good", "words cut at 500", [[R, "LONG = 600", "LONG = 500"]]],
  ["holds", "words_of_today_stay_inside", "today's words go out", [[R, "filter(x => x.day < S.day)", "filter(x => x.day <= S.day)"]]],
  ["holds", "words_of_today_stay_inside", "today's answers go out", [[R, "x.under.filter(u => u.day < S.day)", "x.under.filter(u => u.day <= S.day)"], [R, "filter(x => x.day < S.day)", "filter(x => x.day <= S.day)"], [R, "map(x => ({ ...x, under", "map(x => ({ ...x, t: \"\", under"]]],
  // mended: the failing test should pass
  ["cases", "reading_the_room_stops_a_restart", "reading changes nothing", [[R, "if (T.day !== S.day) den(S).n1 = { day: S.day, put: {}, gave: {} }; return den(S).n1;", "return T.day === S.day ? T : { day: S.day, put: {}, gave: {} };"]]],
  ["cases", "looking_at_the_city_stops_a_restart_on_its_first_day", "the room made at the start", [[X, "S.shared = true; S.held = {};", "S.shared = true; S.den = { n: 0, l: [], n1: {} }; S.held = {};"]]],
  ["cases", "an_answer_that_begins_with_a_number_loses_it", "no space inside a number", [[R, "(?:\\s*\\.\\s*(\\d+))?", "(?:\\.(\\d+))?"]]],
  ["cases", "thanks_go_to_the_wrong_answer", "no space inside a number", [[R, "(?:\\s*\\.\\s*(\\d+))?", "(?:\\.(\\d+))?"]]],
  ["cases", "a_long_text_is_cut_and_nobody_says_so", "it says so", [[H, "\" is in the room, as \" + d.x.id + \".\"", "\" is in the room, as \" + d.x.id + \". It was cut at 600 letters.\""]]],
  ["cases", "thanks_are_pushed_out_by_others", "ninety are kept", [[R, "slice(-12)", "slice(-90)"]]],
  ["cases", "a_half_told_in_the_room_does_not_count", "the room counts as speaking", [[H, "const d = RM.put(S, me,", "H2.spoke(S, me.id); const d = RM.put(S, me,"]]],
  ["cases", "an_answer_from_somebody_ignored_hides_the_question", "waits for whoever can't see it", [[R, "x.under.some(u => u.by !== x.by)", "x.under.some(u => u.by !== x.by && !quiet(S, me, u.by))"]]],
  ["cases", "others_hear_your_question_is_in_the_room", "other words", [[H, "\"Your question\"", "\"The question\""]]],
  ["cases", "words_taken_down_stay_on_the_line", "both spellings struck", [[X, "if (v.includes(w)) {", "const w2 = LG.plain(w); if (w2 !== w && v.includes(w2)) { o[k] = v.split(w2).join(\"(taken down)\"); n++; } else if (v.includes(w)) {"]]],
  ["cases", "help_does_not_name_the_rooms_lines", "help has them", [[H, "${FORM}${S.shared ? \"\\n\" + MORE : \"\"}`; }", "${FORM}${S.shared ? \"\\n\" + MORE + \"\\n\" + RM.HOW : \"\"}`; }"]]],
  ["cases", "the_door_does_not_say_that_people_read_it", "the door says it", [[S, "with what waits for an answer first\n", "with what waits for an answer first. Anybody can read it once night has come\n"]]],
  ["cases", "people_see_by_day_who_wrote", "no act before night", [[Q, "for (const x of log.lines(S)) { if (none ||", "for (const x of log.lines(S)) { if (/in the room that only agents/.test(x.t) && !x.say) continue; if (none ||"]]],
  ["cases", "the_page_never_shows_how_many", "line.html reads it", [["line.html", "const line2 = ", "const inRoom = () => CITY.den.in; const line2 = "]]],
  ["cases", "the_page_never_shows_how_many", "darkcity.html reads it", [["darkcity.html", "const HEAD = ", "const inRoom = S => S.den.n.in; const HEAD = "]]],
  ["cases", "a_writer_who_left_will_hear", "not said", [[H, "\"Its writer will hear that it helped you, and with what.\"", "\"Noted.\""]]],
  ["cases", "leaving_gives_a_fresh_measure", "one measure for each person", [[R, "T.gave[me.id] || 0)) - (T.put[me.id] || 0)", "T.gave[me.id] || 0)) - (T.put[\"p\" + me.person] || 0)"], [R, "T.put[me.id] = (T.put[me.id] || 0) + 1", "T.put[\"p\" + me.person] = (T.put[\"p\" + me.person] || 0) + 1"]]],
  ["cases", "one_keeps_its_own_question_on_top", "one's own word doesn't lengthen", [[R, "...x.under.map(u => u.day)", "...x.under.filter(u => u.by !== x.by).map(u => u.day)"]]],
  ["cases", "three_told_for_two_answers", "no more than answers after the first", [[R, "Math.min(TOP, 1 + (T.gave[me.id] || 0))", "Math.min(TOP, Math.max(1, T.gave[me.id] || 0))"]]],
  ["cases", "five_agents_close_a_question", "a hundred fit", [[R, "x.under.length >= 20", "x.under.length >= 100"]]],
  ["cases", "two_letters_take_a_question_off_the_top", "short answers don't count", [[R, "x.under.some(u => u.by !== x.by)", "x.under.some(u => u.by !== x.by && u.t.length > 9)"]]],
];
/* first every test against the copy as it is: holds pass, cases fail */
const all = ["holds", "cases"].flatMap(k => fs.readdirSync(path.join(ROOM, k)).filter(f => f.endsWith(".test.js")).map(f => [k, f.slice(0, -8), "unchanged", []]));
for (const [kind, name, what, edits] of [...all, ...LIST]) {
  if (only && !name.includes(only)) continue; const was = new Map(); let bad = "";
  for (const [f, a, b] of edits) { const p = path.join(COPY, f), t = fs.readFileSync(p, "utf8"); if (!was.has(p)) was.set(p, t); if (!t.includes(a)) { bad = "NOT FOUND in " + f + ": " + a.slice(0, 50); break; } fs.writeFileSync(p, t.replace(a, () => b)); if (f.endsWith(".js") && spawnSync(process.execPath, ["--check", p]).status) bad = "NOT CODE " + f; }
  let out = bad; if (!bad) { const r = spawnSync(process.execPath, ["--test", "--test-force-exit", "--test-reporter=tap", name + ".test.js"], { cwd: path.join(ROOM, kind), env: { ...process.env, CITY_DIR: COPY }, encoding: "utf8", timeout: 120000 }); out = /^ok 1/m.test(r.stdout) ? "passes" : "fails: " + ((/error: (?:\|-\s*)?([^\n]+)/.exec(r.stdout) || [])[1] || "?").slice(0, 90); }
  for (const [p, t] of was) fs.writeFileSync(p, t); console.log([kind, name, what, out].join(" | "));
}
