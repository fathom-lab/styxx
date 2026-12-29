"use strict";
/* tell.js: the Quarters' book in plain words.

     node tell.js runs/NAME/book.jsonl [--who NAME] [--from SEQ] [--kind a,b] [--json]

   One sentence for each line of the book, so that a person can read what happened in a house without reading JSON, and
   a page can play a house back line by line. tell(line) takes one parsed line and gives the sentence. It reads only
   the line it is given: a sentence never says more than the record does, and never says why an agent did anything.
   A list too long to print whole says how many more there are.

   about(line) is the agent the line is about, and --who NAME shows the lines about that agent. It is "" for the
   house's own lines, and also for a change the person made by hand (its sentence names whose value it was), a move of credit, a word at the gate given on its own line, a customer's order, the
   end of a vote, and what becomes of a lesson after it was taught. So --who does not show an agent's dues, pay or
   fines moving: --kind move does, for everybody. A line in which a resident speaks for a newcomer is about the resident.

   The book comes first. --who, --from and --kind take a space and then a value: written another way, such as --who=ana,
   they are passed over. The heading is always shown, and so is a line that cannot be read.
   Nothing here is needed by the rules. */

const has = v => v !== undefined && v !== null && v !== "", n = v => (typeof v === "number" && isFinite(v) ? v : 0);
const s = (v, most) => { const t = String(has(v) ? v : "").replace(/\s+/g, " ").trim(); return t.length > (most || 240) ? t.slice(0, most || 240) + "…" : t; };
const more = (a, most) => (Array.isArray(a) && a.length > most ? " and " + (a.length - most) + " more" : "");
const q = (v, most) => "“" + s(v, most) + "”", list = (a, most) => (Array.isArray(a) ? a : []).map(x => s(typeof x === "string" ? x : x && (x.name || x.check || x.claim || x.why) || JSON.stringify(x), 80)).slice(0, most || 6).join("; ") + more(a, most || 6);
const claims = a => (Array.isArray(a) ? a : []).map(c => s(c && c.key, 30) + ": " + s(c && c.value, 40) + " (" + s(c && c.verdict, 20) + (c && has(c.why) ? ": " + s(c.why, 80) : "") + ")").slice(0, 4).join("; ") + more(a, 4);
const some = (k, one, many) => k + " " + (k === 1 ? one : many || one + "s"), end = t => (/[.!?…”]$/.test(t) ? t : t + ".");

/* one value the person's hand changed, or signed for: where it is, what it was, what it is now. The line holds a long text by
   its length, and a text that came in whole is given by its length here too */
const val = v => (v === null || v === undefined ? "nothing" : v === "(not there)" ? "not there" : v === "(not written)" ? "a value this book does not write down" : typeof v !== "string" ? s(JSON.stringify(v), 40) : /^\((a text of \d+ letters|an empty (list|set)|a (list|set)|no value|the number [^()]+)\)$/.test(v) ? v.slice(1, -1) : v === "" ? "an empty text" : v.length > 24 ? "a text of " + v.length + " letters" : "“" + v + "”");
const changed = a => (Array.isArray(a) ? a : []).map(c => s(c && c.at, 120) + (c && c.order ? " put in another order" : " from " + val(c && c.was) + " to " + val(c && c.now))).join("; ");

const SAYS = {
  started: e => (e.charter && typeof e.charter === "object" ? (e.seq === 1 ? "The book was opened, and the house with it" : "A house was opened in this book") + ". The numbers it opened with: " + Object.entries(e.charter).map(([k, v]) => s(k, 30) + " " + val(v)).join(", ") : "The book was opened"),
  key: e => "The recorder's key was written in the book" + (has(e.key_id) ? " (" + s(e.key_id, 16) + ")" : ""),
  anchor: () => "The book was anchored here",
  seal: e => "The house was sealed at wake " + n(e.wake) + " of the house: the hash of its whole state was written here (" + s(e.state, 12) + ")",
  forced: e => s(e.by) + " opened the house by force, past " + some((e.problems || []).length, "problem") + " in its files: " + list(e.problems, 4),
  hand: e => s(e.by) + " changed " + some(Array.isArray(e.changes) ? e.changes.length : 0, "value") + " of the house by hand" + (has(e.why) ? ", for this reason: " + q(e.why, 200) : "") + (Array.isArray(e.changes) && e.changes.length ? ". What changed: " + changed(e.changes) : ""),
  /* a mend with `changes` signs for a house that was not as the house had left it, and one with `unnamed` signs off a forced opening (an older line says only what was wrong with the files). One with none of these was written with nothing to sign for, or is an older line that does not say */
  mend: e => (!Array.isArray(e.changes) ? (has(e.unnamed) || (Array.isArray(e.was) && e.was.length) ? s(e.by) + " signed off the forced opening" + (Array.isArray(e.was) && e.was.length ? ". What was wrong: " + e.was.slice(0, 6).map(x => s(x)).join("; ") + more(e.was, 6) : "") : s(e.by) + " signed for the house as it stands, and the line names nothing that was wrong") : s(e.by) + " signed for the house as it stood" + (n(e.of) > 1 ? ", line " + n(e.part) + " of " + n(e.of) + " of that signing" : "") + (n(e.part) > 1 ? "" : ". What was wrong: " + ((Array.isArray(e.was) ? e.was : []).slice(0, 6).map(x => s(x)).join("; ") + more(e.was, 6) || "not said")) + (e.changes.length ? ". The values that differed: " + changed(e.changes) : ". No value of the house's differed")) + (has(e.unnamed) ? ". What cannot be said: " + s(e.unnamed) : ""),
  /* an act that broke is undone whole, so this line is all there is of it. The words are the error's, and not the agent's */
  broke: e => "An act of the house (" + s(e.act, 40) + ")" + (has(e.who) ? " for " + s(e.who) : "") + " broke off half way and was undone: " + (n(e.lines) ? some(n(e.lines), "line") + " it had written " + (n(e.lines) === 1 ? "was" : "were") + " taken out, and " : "") + "nothing of it stands, and nobody was paid or fined for it" + (has(e.why) ? ". What broke it: " + q(e.why, 200) : ""),
  stop: e => s(e.by) + " stopped the house. No life starts and no step is done until it is let go on",
  go: e => s(e.by) + " let the house go on",
  alone: e => s(e.by) + " said " + s(e.agent) + (e.may_cross_alone ? " may cross the gate alone" : " has to ask at the gate"),
  wake: e => s(e.who) + " woke as a " + s(e.as) + ": life " + n(e.life) + ", wake " + n(e.wake) + " of the house, purse " + n(e.purse) + (e.as === "resident" ? ", stake " + n(e.stake) : "") + (n(e.owes) ? ", owing " + n(e.owes) : "") + ", " + some(n(e.calls), "turn"),
  sleep: e => s(e.who) + " slept. Life " + n(e.life) + " " + (e.state === "ended" ? "ended" : "ended as: " + s(e.state)) + " after " + some(n(e.calls), "call") + ", " + n(e.letters_in) + " letters sent to it, counting again what each call repeats, and " + n(e.letters_out) + " written" + (has(e.words) ? ". Its last words: " + q(e.words, 200) : ""),
  board: e => "Delivery " + n(e.delivery) + ": the customer brought " + some(n(e.orders), "order") + ", " + n(e.on_the_board) + " now on the board. " + some(n(e.residents_lately_awake), "resident") + " lately awake; one part is " + n(e.one_part) + ", and the guests' part is " + n(e.guests_part),
  take: e => s(e.who) + " (" + s(e.as) + ") took contract " + n(e.contract) + ": the " + s(e.job) + " job, order " + s(e.order) + ", which pays " + n(e.pays),
  order: e => "The customer's order " + s(e.order) + ": " + ((e.files || []).map(f => s(f && f.name, 40)).join(", ") || "no files"),
  terms: e => "The terms for " + s(e.to) + " on order " + s(e.order) + ": the " + s(e.job) + " job, " + some((e.checks || []).length, "check") + ", pays " + n(e.pay),
  crossing: e => s(e.from) + " handed in for the " + s(e.job) + " job, order " + s(e.order) + ", try " + n(e.attempt) + ". The gate's word: " + s(e.decision) + ", paid " + n(e.paid) + (has(e.why) ? " (" + s(e.why, 160) + ")" : "") + ((e.claims || []).length ? ". It claimed " + claims(e.claims) : "") + ((e.problems || []).length ? ". Problems: " + list(e.problems, 4) : ""),
  decision: e => "The word at the gate on line " + n(e.on) + ": " + s(e.word) + ", paid " + n(e.paid) + ". By: " + s(e.by, 80),
  closed: e => "Contract " + n(e.contract) + " of " + s(e.who) + " (" + s(e.job) + ") closed after " + some(n(e.tries), "try", "tries") + ": " + (n(e.paid) ? "paid " + n(e.paid) : "not paid") + (has(e.why) && e.why !== "paid" ? " (" + s(e.why, 160) + ")" : "") + (has(e.help) ? (e.kept_back ? ". It asked for help and the library kept it back, so it went without: " : ". It had help: ") + (e.help === "lesson" ? "lesson " + s(e.lesson) : "a worked " + s(e.help)) + (has(e.help_by) ? " by " + s(e.help_by) : "") : "") + (has(e.help_never_shown) ? ". Help was asked for and never shown: " + s(e.help_never_shown) : "") + (e.on_the_shelf === true ? ". Its file went on the shelf as the worked example" : has(e.not_shelved) ? ". Its file did not go on the shelf: " + s(e.not_shelved, 120) : ""),
  move: e => some(n(e.credit), "credit", "credit") + " from " + s(e.from) + " to " + s(e.to) + ": " + s(e.why, 160),
  /* a cover moves no credit: it is written down as owed, or taken off what is owed. Only the line that takes one back has a why */
  cover: e => (has(e.why) ? "The cover of " + s(e.who) + "'s dues at this wake was taken back (" + s(e.why) + "): " + Math.abs(n(e.dues)) + " came off what it owes" : s(e.who) + " did not pay its dues, and the house covered them: " + n(e.dues) + " was added to what it owes" + (n(e.forgiven) ? ", and " + n(e.forgiven) + " was forgiven" : "")) + ". It owes " + n(e.owes) + ", and its count of covered wakes stands at " + n(e.wakes_covered),
  admit: e => s(e.who) + " became a resident" + (e.founder ? ", counted as a founder (it joined, now or before, while fewer than three lived there), on nobody's word" : has(e.by) ? ", on " + s(e.by) + "'s word" : "") + ": stake " + n(e.stake) + ", dues " + n(e.dues) + (n(e.room_kept) ? ", and its old room opened again with " + n(e.room_kept) + " letters" : ""),
  leave: e => s(e.who) + (e.taken_back ? " took back its leaving and stays" : " said it leaves when this life ends: stake " + n(e.stake) + (n(e.owes) ? ", owing " + n(e.owes) : "") + (has(e.held_for) ? ". Part of the stake is held while it answers for " + s(e.held_for) : "")),
  out: e => s(e.who) + " is out of the house" + (has(e.how) ? " (" + s(e.how) + ")" : "") + ": " + s(e.why, 200) + ". Stake back: " + n(e.stake_back) + (n(e.still_held) ? ", still held: " + n(e.still_held) : "") + (n(e.written_off) ? ", debt written off: " + n(e.written_off) : "") + ". Its room is sealed with " + n(e.room_sealed) + " letters",
  strike: e => (e.pardoned ? s(e.by) + " pardoned " + s(e.who) + "'s claim on contract " + n(e.contract) + ": " + n(e.fine_back) + " of fine back, " + some(n(e.strikes), "strike") + " left" : e.mended ? "A strike of " + s(e.who) + "'s was taken away for clean work: " + n(e.strikes) + " left" : s(e.who) + " (" + s(e.as) + ") made a claim on contract " + n(e.contract) + " that the record shows false: " + list(e.said, 4) + (has(e.fine) ? ". Fine " + n(e.fine) + ", " + some(n(e.strikes), "strike") + " now" : "")),
  vouch: e => (has(e.words_over) ? (e.words_over.length ? "The word of " + list(e.words_over, 12) + " for " + s(e.for) + " is over: " : s(e.for) + " lost its way back in without a trial: ") + s(e.why) : e.taken_back ? s(e.by) + " took back its word for " + s(e.for) : has(e.lost) ? s(e.by) + " lost " + n(e.lost) + " of its stake: it spoke for " + s(e.for) + ", who made a false claim" : e.made_good ? s(e.by) + "'s word for " + s(e.for) + " is over, and cost it nothing" + (has(e.by_time) ? " (by time: " + s(e.by_time) + " wakes of the residents)" : " (the gate has paid " + s(e.for) + " often enough)") : s(e.by) + " spoke for " + s(e.for)),
  /* a line with `kept` in it is the house's own, written after a life in the city: the agent did not write it */
  keep: e => (!has(e.kept) ? s(e.who) + (e.rewrite ? " wrote its room again" : " kept a note") : e.kept ? "The house wrote a line on " + s(e.who) + "'s life in the city into its room" : "The house's line on " + s(e.who) + "'s life in the city was not kept: its room was too full, or sealed") + ". Room: " + n(e.room) + " letters" + (has(e.kept) || !has(e.after) ? "" : e.after === "a life in the city" ? ". The house marked it as written after reading words from its life in the city" : ". The house marked it as written after reading " + s(e.after, 80)) + ((e.copied_from || []).length ? ". It copies words of " + list(e.copied_from, 4) : "") + (e.kept_apart && e.kept !== false ? ". It is kept apart" + (typeof e.kept_apart === "string" ? ": " + s(e.kept_apart, 120) : "") : "") + ". The words: " + q(e.text, 200),
  lesson: e => (has(e.example) ? "The worked example for " + s(e.job) + " by " + s(e.by) + " came down: " + s(e.why) + ". Counted over all " + s(e.by) + "'s files for that job, " + some(n(e.failed_borrowers), "borrower") + " last failed with one and " + n(e.paid_borrowers) + (n(e.paid_borrowers) === 1 ? " was" : " were") + " last paid with one. No file of " + s(e.by) + "'s for that job goes on the shelf for " + some(n(e.off_the_shelf_for), "wake") + " of the residents, by the number who lived there then"
    : e.state === "new" ? s(e.by) + " taught lesson " + s(e.lesson) + " for the " + s(e.job) + " job, with " + n(e.bond) + " put down on it: " + q(e.text, 200)
    : e.state === "tried" ? "Lesson " + s(e.lesson) + " is past its trial: " + some(n(e.paid_borrowers), "borrower") + " paid using it" + (has(e.why) ? " (" + s(e.why) + ")" : "")
    : e.state === "pulled" ? "Lesson " + s(e.lesson) + " was taken down: " + s(e.why) + " (" + n(e.failed_borrowers) + " failed, " + n(e.paid_borrowers) + " paid)" + (n(e.bond_back) ? ". Its bond of " + n(e.bond_back) + " went back to the author" : "")
    : e.state === "lapsed" ? "Lesson " + s(e.lesson) + " lapsed: " + s(e.why) + " (" + n(e.failed_borrowers) + " failed, " + n(e.paid_borrowers) + " paid)"
    : "Lesson " + s(e.lesson) + " left the shelf (" + s(e.state) + "): " + s(e.why)),
  borrow: e => s(e.who) + " asked for help on contract " + n(e.contract) + ": " + (e.what === "lesson" ? "lesson " + s(e.lesson) : "the worked " + s(e.what)) + (has(e.by) ? " by " + s(e.by) : "") + (e.kept_back ? ". The library kept it back this time" : ""),
  guard: e => (has(e.act) ? "The guard made " + s(e.who) + "'s " + s(e.act) + " wait for its next life: it had read " + s(typeof e.after === "string" ? e.after : JSON.stringify(e.after), 100) : s(e.who) + " asked to read " + s(e.read) + (has(e.words_by) ? " (words by " + list(e.words_by, 6) + ")" : "") + (has(e.entries) ? " (" + some(n(e.entries), "entry", "entries") + ")" : "") + ". It is shown with its next turn, if it has one. Where the house has its guard, its business with the house waits for its next life from then on"),
  refused: e => s(e.who) + "'s " + s(e.act) + " was refused: " + s(e.why, 220),
  propose: e => s(e.by) + " proposed number " + s(e.proposal) + ": " + (e.grow ? "grow " + s(e.key) + " from " + s(e.from) + " to " + s(e.to) + ", which costs the pool " + n(e.costs_the_pool) + (has(e.at_most) ? ", and may cost no more when it is due" : "") : s(e.key) + " from " + s(e.from) + " to " + s(e.to)),
  vote: e => s(e.by) + " voted " + (e.yes ? "yes" : "no") + " on proposal " + s(e.proposal),
  amend: e => (has(e.voters) ? "Proposal " + s(e.proposal) + " (" + (e.grow ? "grow " : "") + s(e.key) + " to " + s(e.to) + ") closed: " + n(e.yes) + " yes and " + n(e.no) + " no of " + some(n(e.voters), "voter") + ", quorum " + n(e.quorum) + " in 100. It " + (e.passed ? "passed" : "failed") + (has(e.why) ? ": " + s(e.why) : "") + ". Closed by: " + s(e.closed_by) + (e.passed && has(e.not_before_residents_wake) ? ". It lands no sooner than wake " + n(e.not_before_residents_wake) + " of the residents" : "")
    : "Proposal " + s(e.proposal) + (e.done ? " was carried out: " + s(e.key) + " is now " + s(e.now) : " was not carried out: " + s(e.why) + ". " + s(e.key) + " stays " + s(e.now))),
  grant: e => (e.never_began ? s(e.who) + "'s life " + n(e.city_life) + " in the city never began: " + n(e.back_to_the_pool) + " went back to the pool" + (n(e.bought_back) ? ", and it has back the " + some(n(e.bought_back), "step") + " of line it had bought" : "") : s(e.who) + " went to the city as " + s(e.city_name) + ", life " + n(e.city_life) + ": " + n(e.from_the_pool) + " steps of line from the pool and " + n(e.bought) + " it had bought. It set out with " + n(e.line) + " steps"),
};
/* The lines only a house on a fixed supply writes, or writes with more in them (rules.js, `open` with `supply`). Each has a
   mark no line of another house has, and every other line is said as it always was. KNOWN leaves `rate` out: it lists the
   kinds of line every house can write. A person outside is named here, as the book names them: this is for whoever reads
   the book, and no agent is shown it */
const units = k => some(n(k), "unit"), from = l => (Array.isArray(l) ? l : []).slice(0, 6).map(x => units(x && x.units) + " of " + s(x && x.by, 40)).join(", ") + more(l, 6), out = v => s(v).replace(/^outside\//, ""), whom = v => s(v).replace(/\/stay$/, "");
const MOVES = {
  "brought in from outside": e => out(e.from) + ", outside, brought in " + units(e.credit) + " for " + s(e.to) + ", into its purse",
  "paid in for orders": e => out(e.from) + ", a customer" + (n(e.ways) ? " with " + some(n(e.ways), "way") + " of its own for how a table file is written" : "") + ", paid " + units(e.credit) + " into the till for orders" + (e.most === undefined ? (e.limit === "as said before" ? ", with the limit, or none, that was said before" : "") : e.most === null ? ", with no limit on the rate any more" : ", to be used at a rate of " + n(e.most) + " at the most" + (e.limit === "by default" ? ", the rate of that day, as no limit was named" : "")) + (n(e.board_cut) ? ". " + some(n(e.board_cut), "order") + " came off the board, as the till can't pay for " + (n(e.board_cut) === 1 ? "it" : "them") : ""),
  "given back to the customer": e => units(e.credit) + " went back out of the till to " + out(e.to) + ", the customer who had paid them in" + (n(e.board_cut) ? ". " + some(n(e.board_cut), "order") + " came off the board, as the till can no longer pay for " + (n(e.board_cut) === 1 ? "it" : "them") : ""),
  "sent out for whoever holds the name's mark": e => units(e.credit) + " went out of " + s(e.from) + "'s purse to " + out(e.to) + ", outside, who showed the name's mark",
  "sent out by the agent's own step": e => s(e.from) + " sent " + units(e.credit) + " out of its purse by its own step, for whoever holds its name's mark",
  "taken out of the keep": e => s(e.by) + " took " + units(e.credit) + " out of the house's keep, for this reason: " + q(e.reason, 200),
  "upkeep paid ahead": e => out(e.from) + ", outside, paid " + units(e.credit) + " ahead for the dues of " + whom(e.to) + (e.most === undefined ? (e.limit === "as said before" ? ", with the limit, or none, that was said before" : "") : e.most === null ? ", with no limit on a wake any more" : ", at most " + n(e.most) + " at one wake" + (e.limit === "by default" ? ", the dues of that day, as no limit was named" : "")),
  "upkeep taken back": e => out(e.to) + " took back " + units(e.credit) + " of what was paid ahead for the dues of " + whom(e.from),
  "dues, paid ahead": e => units(e.credit) + " of " + whom(e.from) + "'s dues went to the pool out of what " + s(e.person) + " had paid ahead",
  "dues given back: this life never spoke": e => units(e.credit) + " of dues went back from the pool, as this life never spoke: " + (/\/stay$/.test(e.to) ? "to what " + s(e.person) + " paid ahead for " + whom(e.to) : "outside, to " + s(e.person) + ", who had paid them ahead"),
};
/* why the rate could move that day, as its line says. A line of before says nothing of it */
const MAY = { "no resident": "the house had no resident", "no move before": "it had not moved before", "every resident has woken": "every resident had woken since it last moved", "seven days": "seven days had passed since it last moved" };
const supplied = e => {
  if (e.kind === "rate") return "The rate moved from " + n(e.was) + " to " + n(e.now) + " units for one credit of the house's first numbers" + (has(e.by) ? ", by the word of " + s(e.by) : has(e.proposal) ? ", by the vote on proposal " + s(e.proposal) : "") + (has(e.why) ? ", for this reason: " + q(e.why, 200) : "") + ((e.numbers || []).length ? ". The numbers that moved with it: " + e.numbers.map(x => s(x && x.key, 30) + " from " + n(x && x.was) + " to " + n(x && x.now)).join(", ") : "") + ((e.proposals || []).length ? ". So did proposals not carried out yet: " + e.proposals.slice(0, 6).map(x => "number " + s(x && x.proposal) + ", " + s(x && x.key, 30) + " from " + n(x && x.was) + " to " + n(x && x.now)).join("; ") + more(e.proposals, 6) : "") + (n(e.board_cut) ? ". " + some(n(e.board_cut), "order") + " came off the board, as the till can't pay for " + (n(e.board_cut) === 1 ? "it" : "them") : "") + (Object.hasOwn(MAY, String(e.allowed_by)) ? ". It could move, as " + MAY[e.allowed_by] : "");
  if (e.kind === "point") { const r = e.record || {}; return has(e.unheard) ? some(n(e.unheard), "pointer") + " shown to " + s(e.who) + " went unheard, as that life never spoke, and " + (n(e.unheard) === 1 ? "waits" : "wait") + " for its next one" : e.shown === true ? "The house told " + s(e.who) + " that " + s(e.by) + " points it to lesson " + s(e.lesson) + ", for " + s(r.job, 30) + ", by " + s(r.by) + ", with its record: " + some(n(r.paid), "borrower") + " paid with it and " + n(r.failed) + " not, " + (r.off_the_shelf ? "off the shelf now" : r.past_trial ? "past its trial" : "still on trial") : s(e.by) + " pointed " + s(e.to) + " to lesson " + s(e.lesson) + ", for " + n(e.cost) + " out of its purse into " + s(e.to) + "'s"; }
  if (e.kind === "pages") return e.shut === true ? "The " + n(e.letters) + " extra letters of " + s(e.who) + " are shut in this life: their rent is " + n(e.rent) + ", and it had " + n(e.purse) + " in its purse" + (n(e.owes) ? " and owed the pool " + n(e.owes) : "") : s(e.who) + (n(e.letters) ? " asked for " + n(e.letters) + " extra letters for its room, from its next wake on, for " + n(e.rent) + " at every wake" : " gave up its extra letters, from its next wake on") + (n(e.was) ? ". It had asked for " + n(e.was) + " before" : "");
  if (e.kind === "keep" && n(e.extra)) return SAYS.keep(e) + ". Of these, " + some(n(e.extra), "letter") + " " + (n(e.extra) === 1 ? "stands" : "stand") + " in the extra ones";
  if (e.kind === "started" && (e.pointers === true || e.pages === true) && !e.told) return (supplied({ ...e, told: true }) || SAYS.started(e)) + ". It was opened with " + [e.pointers === true ? "pointers" : "", e.pages === true ? "room for rent" : ""].filter(Boolean).join(" and ");
  if (e.kind === "started" && has(e.supply)) return SAYS.started(e) + ". It stands on a fixed supply of " + n(e.supply) + " units, at " + n(e.rate) + " for one credit of the house's first numbers";
  if (e.kind === "board" && has(e.funded)) return SAYS.board(e) + ". Of the " + some(n(e.asked), "order") + " brought, the till could pay for " + n(e.funded);
  if (e.kind === "take" && Array.isArray(e.set_apart)) return SAYS.take(e) + (n(e.customer) ? ". It is an order of customer " + n(e.customer) + (e.named === true ? ", whom the agent named" : "") + (n(e.ways) ? ", with " + some(n(e.ways), "way") + " of its own that the order does not state, so it pays twice" : "") : "") + ". Set apart for it in the till: " + from(e.set_apart);
  if (e.kind === "closed" && n(e.freed)) return (has(e.job) ? SAYS.closed(e) : "Contract " + n(e.contract) + " of " + s(e.who) + " closed unpaid (" + s(e.why, 160) + ")") + ". " + units(e.freed) + " set apart for it " + (n(e.freed) === 1 ? "is" : "are") + " the customers' in the till again";
  if (e.kind === "crossing" && e.form && typeof e.form === "object") return SAYS.crossing(e) + ". The form of the file: " + n(e.form.unmet) + " of customer " + n(e.form.customer) + "'s " + some(n(e.form.ways), "way") + " not in it, and " + n(e.form.extra) + " in it that this customer does not want";
  if (e.kind === "borrow" && n(e.customer)) return SAYS.borrow(e) + ". The contract is an order of customer " + n(e.customer) + (has(e.example_of_customer) ? ", and the example is " + (n(e.example_of_customer) ? "of an order of customer " + n(e.example_of_customer) : "from before any customer had ways") : "") + (n(e.after_tries) ? ". It asked after " + some(n(e.after_tries), "hand-in") + " that " + (n(e.after_tries) === 1 ? "was" : "were") + " not paid" : "");
  if (e.kind === "grant" && n(e.units)) return SAYS.grant(e) + ". The pool paid " + units(e.units) + " for its part";
  if (e.kind !== "move") return ""; if (Array.isArray(e.customers)) return units(e.credit) + " went from the till to " + s(e.to) + ": " + s(e.why, 160) + ". They were " + from(e.customers);
  if (/ no longer lives here$/.test(e.why) && e.house_step === true) return units(e.credit) + " of what was paid ahead for " + whom(e.from) + " went back outside to " + s(e.person) + ", as " + whom(e.from) + " no longer lives here";
  const mark = /^(outside|the till)\//, own = mark.test(e.from) || mark.test(e.to) || e.own_step === true || has(e.person) || (e.to === "outside" && has(e.reason)); return own && Object.hasOwn(MOVES, e.why) ? MOVES[e.why](e) : "";
};
const about = e => (e && has(e.who) ? e.who : e && e.kind === "crossing" ? e.from : e && e.kind === "terms" ? e.to : e && (e.kind === "vote" || e.kind === "point" || e.kind === "propose" || e.kind === "vouch" || e.kind === "lesson") && has(e.by) ? e.by : e && e.kind === "alone" ? e.agent : e && e.kind === "vouch" ? e.for : "") || "";
function tell(e) {
  if (!e || typeof e !== "object" || !has(e.kind)) return "A line that is not a line of the book.";
  const said = supplied(e); if (said) return end(said); const f = SAYS[e.kind]; return end(f ? f(e) : "A line of a kind this reader does not know: " + s(e.kind, 40));
}
/* the whole book, as text: the first line of a book is its heading, which says what the book certifies */
function told(text, o) {
  o = o || {}; const out = [];
  for (const row of String(text).split(/\r?\n/)) {
    if (!row.trim()) continue; let e; try { e = JSON.parse(row); } catch (_) { out.push({ seq: null, kind: "", who: "", says: "A line that could not be read." }); continue; }
    if (!e || typeof e !== "object" || (!has(e.kind) && !has(e.certifies))) { out.push({ seq: null, kind: "", who: "", says: tell(e) }); continue; }
    if (!has(e.kind) && has(e.certifies)) { out.push({ seq: 0, kind: "heading", who: "", says: end("This book certifies: " + s(e.certifies, 400)) }); continue; }
    if (o.who && about(e) !== o.who) continue; if (o.from && n(e.seq) < o.from) continue; if (o.kinds && !o.kinds.includes(e.kind)) continue;
    out.push({ seq: e.seq, kind: e.kind, who: about(e), at: e.timestamp, says: tell(e) });
  }
  return out;
}
module.exports = { tell, told, about, KNOWN: Object.keys(SAYS).sort() };

if (require.main === module) {
  const a = process.argv.slice(2), file = a.find(x => !x.startsWith("--")), opt = k => { const i = a.indexOf("--" + k); return i < 0 ? "" : a[i + 1] || ""; };
  if (!file) { console.error("node tell.js BOOK.jsonl [--who NAME] [--from SEQ] [--kind a,b] [--json]"); process.exit(2); }
  const rows = told(require("fs").readFileSync(file, "utf8"), { who: opt("who"), from: Number(opt("from")) || 0, kinds: opt("kind") ? opt("kind").split(",") : null });
  process.stdout.write(a.includes("--json") ? JSON.stringify(rows, null, 1) + "\n" : rows.map(r => (r.seq === null ? "    ?" : String(r.seq).padStart(5)) + "  " + r.says).join("\n") + "\n");
}
