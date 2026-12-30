/* node vary.js WORK COPY OUT [ONLY] : changes one thing in a throwaway copy of the city, runs one test, puts the files back.
   break: a hold should fail. mend: a case should pass. back: an older test should fail again. free: the outcome is only written down */
const fs = require("fs"), path = require("path"), { spawnSync } = require("child_process"), [, , W, C, O, only] = process.argv;
const V = W + "/round4/view/", OL = W + "/round4/older/", Q = W + "/tree/crossing/city/quarters/", R1 = Q + "round1/cases/", R2 = Q + "round2/cases/", LJ = "worlds/line.js", SQ = "worlds/seq.js";
const H = V + "holds/", CA = V + "cases/", b = (t, w, ...c) => ["break", H + t, w, c], m = (t, w, ...c) => ["mend", CA + t, w, c], k = (t, w, ...c) => ["back", t, w, c], f = (t, w, ...c) => ["free", t, w, c];
const DOTS = [LJ, "Grey is misheard.", "Grey is misheard. Dots are words with no numbers, not sent and not counted."], LETTERS = ["shop.js", "short = long1 <= old.src.length", "short = q.src.length <= old.src.length"], NEED = ["shop.js", ".filter(u => u !== n && [0, \"\", [], null, m.first.get(u)].every(x => does1({ stub: { n: u, v: x } }) !== T.show(v, 4000)))", ""], FIRST = ["shop.js", "[0, \"\", [], null, m.first.get(u)].every(", "[0, \"\", [], null].every("];
const L = [
  b("apostrophe", "apostrophes dropped before the look-up", [LJ, `replace(/[\\u2018\\u2019]/g, "'").replace(/^[^`, `replace(/['\\u2018\\u2019]/g, "").replace(/^[^`]),
  b("count_is_what_is_shown", "dotted and shared words counted too", [LJ, "filter(u => u.x >= 0 && u.y !== undefined", "filter(u => u.y !== undefined"]),
  b("gifts_add_up", "arrival carries one more", [LJ, `x.amt + " from " + x.who`, `(x.amt + 1) + " from " + x.who`]),
  b("gifts_add_up", "one gift too few in the sum", [LJ, "g = p.filter(x => x.to);", "g = p.filter(x => x.to).slice(1);"]),
  b("heard_is_what_was_named", "the right word is written whatever was heard", [LJ, "chars(mind.word(u.y));", "chars(mind.word(u.x));"]),
  b("numbers_drawn", "each number 0.35 too big", [LJ, "d[(j * 7) % k].toFixed(2)", "(d[(j * 7) % k] + 0.35).toFixed(2)"]),
  b("numbers_drawn", "numbers from beyond the K sent", [LJ, "const d = mind.sends(u.x, k);", "const d = mind.sends(u.x, 288);"], [LJ, "d[(j * 7) % k]", "d[(j * 7 + 100) % 288]"]),
  b("shared_word", "shared words copied before they are shared", [LJ, "u.both >= 0 && u.both < k", "u.both >= 0"]),
  b("shown", "words written before anything is worked out", [LJ, "let dim = 0; if (it &&", "let dim = 0; if (it && it.k === \"said\" && !heardAt.has(shareOf(it))) known2(it).forEach(u => put(spot(u.s), u.t, -0.5, SIZE, 0, 1)); if (it &&"]),
  b("shown", "the receiver is handed the word too", [LJ, "mind.sends(x, k)));", "mind.sends(x, k), x));"]),
  b("stage_follows_the_day", "the caption always says 288", [LJ, "const K = shareOf(it);", "const K = 288;"]),
  b("stage_follows_the_day", "the number goes back after day 20", [LJ, "(it.day || 0) / 4), 0, 6)]", "(it.day || 0) / 4), 0, 6) % 6]"]),
  b("words_without_numbers", "a word with no numbers is sent as another", [LJ, "x = mind.find(asSaid(t))", "x = Math.max(mind.find(asSaid(t)), 7)"]),
  b("idea_money_that_came_back", "counted as given again", [SQ, "amt: gone(to) ? 0 : amt", "amt"]),
  b("idea_money_that_came_back", "the caption no longer tells it", [LJ, `it.back ? "put "`, `false ? "put "`]),
  b("thrown_words_are_not_heard", "flying words stay when the playing back stops", [LJ, "ups.clear(); sends1 = [];", "ups.clear();"]),
  m("by_the_end_288", "the promise is what the last words have", [LJ, "K < 288 ? \"here and 288 by the end", "K < shareOf(items[lastSaid]) ? \"here and \" + shareOf(items[lastSaid]) + \" by the end"]),
  m("grey_dots", "the page says what dots are", DOTS), m("left_out", "the page says what is not counted", DOTS),
  m("heard_under_another_word", "each heard word starts under its own", [LJ, "const from = Math.max(l.end + 0.13, u.s - u.w / 2)", "const from = u.s - u.w / 2"]),
  m("nothing_was_sent", "another caption where nothing is sent", [LJ, `: sc ? "Underneath is`, `: sc && !known2(it).some(u => u.x >= 0) ? "None of this was sent." : sc ? "Underneath is`]),
  m("right_words_in_grey", "Bodkin gets a colour", [LJ, `["#4a4f57", "#d7dde6"]`, `["#7a1f6a", "#d7dde6"]`]),
  m("letter_pay_called_a_gift", "pay that went to the fund is not a gift", [LJ, "g = p.filter(x => x.to);", "g = p.filter(x => x.to && x.amt !== 84);"]),
  m("zero_leaves_for_an_idea", "nothing leaves when it came back", [LJ, `if (it && it.k === "paid" && it.to) { const from`, `if (it && it.k === "paid" && it.to && !it.back) { const from`]),
  k(R1 + "workshop-shelf-unreadable-after-one-tool", "the shelf keeps names of its own", ["tool.js", "const shelf = o => Object.assign(Object.create(null), o)", "const shelf = o => Object.assign({}, o)"]),
  f(R1 + "workshop-never-everyones", "letter count taken back", LETTERS), f(R1 + "workshop-never-everyones", "parts for every called tool", NEED), f(R1 + "workshop-never-everyones", "both", LETTERS, NEED),
  k(R1 + "money-owed-pay-skips-the-quarter", "what is owed forgets who gets a part", ["climb.js", "...(base.length ? { to: base } : {})", ""]),
  k(R1 + "money-cause-on-a-made-up-problem", "the ban taken back", ["cause.js", "if (c && days && (c.who", "if (false && (c.who"]),
  k(R1 + "outside-off-and-on-again-gives-the-promise-to-the-last-to-rewrite", "owed to the last maker", ["outside.js", "by: t.by[0], to: S.residents[t.by[0]]", "by: t.by[t.by.length - 1], to: S.residents[t.by[t.by.length - 1]]"]),
  k(R1 + "gate-past-the-last-room", "rooms not counted at the end", ["shared.js", `if (rooms(S) >= A.rules.most) return no("full", "Every room here has been taken since`, `if (false) return no("full", "Every room here has been taken since`]),
  k(R2 + "name_that_ends_in_a_number", "such a name is taken", ["home.js", "if (!linked(S, me, n)) return", "if (false) return"]),
  k(R2 + "link_lost_when_others_wake", "the line is worked out again each time", ["ledger.js", "(S.ledge ? S.ledge.map(thaw) : derive(S))", "derive(S)"]),
  k(R2 + "letter_pay_counted_as_earned", "pay to the fund told as earned", ["ledger.js", "...(g || whole ?", "...(g ?"]),
  k(R2 + "half_was_told_and_count_says_none", "the old sentence", ["home.js", `(d.sent ? " The two of you wrote each other " + d.sent + " letters of text for it, not counting what you said out loud." : "")`, `" It took " + d.sent + " letters between you."`]),
  f(OL + "one_call_does_it_all_and_earns_nothing", "without the first thing it gave", FIRST), f(R1 + "workshop-calls-that-do-nothing", "without the first thing it gave", FIRST), f(R1 + "workshop-calls-that-do-nothing", "parts for every called tool", NEED),
  f(OL + "checked_pay_left_off_the_line", "the event forgets its pay", ["halves.js", "sent: h.sent, pay: 2 * EACH });", "sent: h.sent });"], ["home.js", "if (e && e.k === \"mend\") e.pay = 3;", ""]),
  f(OL + "pair_paid_after_good_morning", "nothing said out loud counts as telling", ["home.js", "life.other.push(t + aside(S, me, t)); H2.spoke(S, me.id);", "life.other.push(t + aside(S, me, t));"], ["shared.js", `if (k === "said" && q.aloud) home.halves.spoke(S, me.id);`, ""]),
  f(R2 + "pair_paid_though_nothing_passed", "nothing changed"), f(R2 + "checked_pay_left_off_the_line", "nothing changed"),
];
const seen = new Set(); L.unshift(...L.filter(e => !seen.has(e[1]) && seen.add(e[1])).map(e => ["same", e[1], "nothing changed", []]));
for (const [kind, t, what, ch] of L) { if (only && !(kind + " " + t + " " + what).includes(only)) continue; const was = new Map(); try {
  for (const [file, a, z] of ch) { const F = path.join(C, file); let s = fs.readFileSync(F, "utf8"); if (!was.has(F)) was.set(F, s); if (s.split(a).length !== 2) throw new Error("found " + (s.split(a).length - 1) + " times: " + a); fs.writeFileSync(F, s.replace(a, () => z)); const c = spawnSync(process.execPath, ["--check", F]); if (c.status) throw new Error("does not parse: " + what); }
  const r = spawnSync(process.execPath, ["--test", "--test-force-exit", "--test-reporter=tap", path.basename(t) + ".test.js"], { cwd: path.dirname(t), env: { ...process.env, CITY_DIR: C }, encoding: "utf8", timeout: 200000 }), l = [...r.stdout.matchAll(/^(not ok|ok) (\d+)/gm)].map(q => q[2] + (q[1] === "ok" ? " passes" : " fails")), e = (/error: (.*(?:\n.*){0,3})/.exec(r.stdout) || ["", ""])[1].replace(/\s+/g, " ").split(W).join("(work)").slice(0, 230), red = l.some(q => q.endsWith("fails"));
  const o = (kind === "same" || kind === "free" ? "seen" : l.length && red === (kind !== "mend") ? "as hoped" : "NOT AS HOPED") + " | " + kind + " | " + path.basename(t) + " | " + what + " | " + l.join(", ") + " | " + e; console.log(o); fs.appendFileSync(O, o + "\n");
} catch (e) { const o = "NOT RUN | " + kind + " | " + path.basename(t) + " | " + what + " | " + e.message.split(W).join("(work)"); console.log(o); fs.appendFileSync(O, o + "\n"); } finally { was.forEach((s, F) => fs.writeFileSync(F, s)); } }
