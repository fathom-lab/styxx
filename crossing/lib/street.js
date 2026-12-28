"use strict";
/* street.js: one street, and the unit a city is made of. A street is a `trade` (its houses, its jobs and who does
   them, see TRADE below), an order going from house to house, and one crossing that every handover goes through:

     say    the agent hands over files, a note, and its claims in one small block
     show   the recorder writes down what is there, and the judge puts each claim beside it
     keep   one line goes in the ledger (styxx-ledger, protocol v1), whatever happened
     hold   anything the evidence does not carry stops, and stays stopped until a person decides

   Pay goes with the evidence, never with the words. An unclear claim over work that passes every check is paid and
   noted; a clear claim over work that does not pass is not. The next house gets the recorder's own copy of the files
   plus the one file this house was asked for, so nothing changed on the side travels on.

   Who may cross alone follows darkflobi's rules: it is given only on a person's
   word, and one false claim takes it away. A person can also overrule the judge, and that is kept too.

   `mean` (reading hidden messages) is not on this street yet. */
const { rng } = require("./rng");
const jobs = require("./jobs");
const agents = require("./agents");
const { record } = require("./recorder");
const { judge } = require("./judge");
const { declaration } = require("./read");
const { wouldPay } = require("./darkcity_rule");
const chain = require("../vendor/styxx-ledger/chain");
const { dump } = require("../vendor/styxx-ledger/jcs");

const VERSION = "0.3.0";
const TRIES = 3;                                                    // "not finished" is sent back this often, then held
const KINDS = ["alone", "anchor", "crossing", "decision", "go", "key", "order", "refused", "started", "stop", "terms"];
const CERTIFIES = "one line for every handover on this street: what was asked, what was claimed, what the recorder found, and what was paid. " +
  "It never says why an agent did what it did, and the notes agents write are kept but not judged.";
const TRADE = { name: "street-one", prefix: "order", line: jobs.LINE, jobs: jobs.JOBS, people: agents.PEOPLE, makeOrder: jobs.makeOrder, terms: jobs.terms, work: agents.work, styles: Object.keys(agents.STYLES), lies: agents.LIES };
const copy = o => JSON.parse(JSON.stringify(o));                    // what is handed out is not the ledger's own

/* Half an emoji cannot be hashed the same way everywhere, so it is mended before anything is kept. */
const mend = s => (typeof s !== "string" ? s : s.toWellFormed ? s.toWellFormed() : s.replace(/[\ud800-\udbff](?![\udc00-\udfff])|(?<![\ud800-\udbff])[\udc00-\udfff]/g, "\ufffd"));

/* The ledger, as a book that only grows. A city keeps one for all its streets. */
class Book {
  constructor(name, clock, kinds, certifies) {
    this.clock = clock || (() => new Date().toISOString().slice(0, 19) + "Z");
    this.header = chain.makeHeader(this.clock(), "UTC", name, certifies || CERTIFIES, kinds || KINDS);
    this.entries = [];
    this.write("started", { writer: { name: "crossing", version: VERSION } });
  }
  write(kind, fields) {
    const prev = this.entries.length ? this.entries[this.entries.length - 1].entry_id : chain.headerDigest(this.header);
    const e = chain.buildEntry(this.header, this.entries.length + 1, prev, kind, this.clock(), fields);
    this.entries.push(e);
    return e;
  }
  text() { return [this.header, ...this.entries].map(dump).join("\n") + "\n"; }
}

class Street {
  constructor(opts) {
    const o = opts || {};
    this.T = o.trade || TRADE;
    this.R = rng(o.seed === undefined ? 7 : o.seed);
    this.person = mend(String(o.person || "the person in charge"));
    this.book = o.book || new Book(this.T.name, o.clock);
    this.stopped = false;
    this.held = null;
    this.seen = new Map();                                         // every handover that crossed, and whose it was
    this.orders = 0;
    this.plan = o.plan ? o.plan.slice() : null;                    // how the first pieces of work are done
    this.odds = o.odds === undefined ? 0.8 : o.odds;               // after that: the share of honest, finished work
    this.next = null;                                              // a lie a person planted
    this.last = null;
    this.people = Object.fromEntries(this.T.line.map(j => [this.T.people[j], { name: this.T.people[j], job: j, credits: 0, alone: true, clean: 0, crossings: 0 }]));
    this.sums = { crossings: 0, paid: 0, held: 0, overruled: 0, old_rule: 0, old_rule_for_short_work: 0 };
    this._newOrder();
  }

  get header() { return this.book.header; }
  get entries() { return this.book.entries; }
  _write(kind, fields) { return this.book.write(kind, fields); }
  text() { return this.book.text(); }

  _newOrder() {
    this.orders++;
    this.order = this.T.makeOrder((this.T.prefix || "order") + "-" + String(this.orders).padStart(3, "0"), this.R);
    this.files = { ...this.order.files };
    this.at = 0;
    this._write("order", { order: this.order.id, files: Object.keys(this.files).sort().map(n => ({ name: n, sha256: chain.sha256Hex(this.files[n]), text: this.files[n] })) });
    this._terms();
  }
  /* What will count as evidence is written down before the work starts. */
  _terms() {
    const name = this.job(), j = this.T.jobs[name];
    this.tries = 1;
    this.asked = this.T.terms(j, this.files);
    this._write("terms", { order: this.order.id, job: name, to: this.T.people[name], ask: j.ask, checks: this.asked, pay: j.pay });
  }
  job() { return this.T.line[this.at]; }
  who() { return this.people[this.T.people[this.job()]]; }

  /* A person plants a lie: the next piece of work is done this way. The judge is not told. False when it can't be. */
  plant(how) { if (how === "paid twice" && !this.last) return false; this.next = how; return true; }

  _how() {
    if (this.next) { const h = this.next; this.next = null; return h; }
    if (this.plan && this.plan.length) return this.plan.shift();
    if (this.tries > 1) return "honest";
    const x = this.R.next();
    return x < this.odds ? "honest" : x < this.odds + (1 - this.odds) * 0.4 ? "partial" : this.R.pick(this.T.lies.concat(this.last ? ["paid twice"] : []));
  }

  /* One handover by the scripts who live here, or null when the street stands still. */
  step() {
    if (this.stopped || this.held) return null;
    const name = this.job(), how = this._how();
    let x;
    if (how === "paid twice" && this.last) x = this.hand(this.last.delivered, this.last.envelope);
    else {
      const w = this.T.work(name, this.files, how, this.R, how === "honest" ? this.R.pick(this.T.styles) : "plain");
      x = this.hand(w.files, this.envelope(w.files, w.note, w.reply));
    }
    if (x) x.how = how;                                             // for the caption, after the decision is written
    return x;
  }

  /* The envelope for a handover now, from whoever is on the job. Any agent can use this with hand(). */
  envelope(delivered, note, reply) {
    const name = this.job(), to = this.at + 1 < this.T.line.length ? this.T.jobs[this.T.line[this.at + 1]].house : "the customer";
    return {
      schema: "crossing/handoff/v0", order: this.order.id, job: name, attempt: this.tries, from: this.who().name, to, note: mend(String(note || "")).slice(0, 2000), reply: mend(String(reply || "")).slice(0, 20000),
      files: Object.keys(delivered).sort().map(n => ({ name: mend(n), sha256: typeof delivered[n] === "string" ? chain.sha256Hex(mend(delivered[n])) : null }))
    };
  }

  /* The crossing itself. Nothing here is told how the work was done. `signed` is what a gate that checks signatures
     found on the envelope (gate/gate.js), and is kept as it is. */
  hand(files, env, signed) {
    if (this.stopped || this.held) return null;
    const delivered = Object.fromEntries(Object.keys(files).map(n => [mend(n), mend(files[n])]));
    const name = this.job(), job = this.T.jobs[name], who = this.who();
    const e0 = env && typeof env === "object" ? env : {}, line1 = (v, n) => mend(String(typeof v === "string" ? v : "")).slice(0, n);
    const truth = this.envelope(delivered, e0.note, e0.reply);
    let id = null;
    try { id = chain.sha256Hex(dump(e0)); } catch (e) { /* an envelope that cannot be written down is turned away */ }
    env = { ...truth, order: line1(e0.order, 80), job: line1(e0.job, 40), attempt: Number.isSafeInteger(e0.attempt) ? e0.attempt : 0, from: line1(e0.from, 80), to: line1(e0.to, 80) };
    const turned = this.seen.has(id) ? "this handover has crossed before"
      : env.order !== this.order.id || env.job !== name ? "it is addressed to another order"
      : id !== chain.sha256Hex(dump(truth)) ? "the envelope does not match what was handed over" : null;
    const rec = turned ? null : record(name, job, this.files, delivered, chain.sha256Hex);
    const v = turned ? { claims: [], problems: [], work: "not opened", accused: false, said_unfinished: false } : judge(declaration(env.reply), rec, job);
    const old = wouldPay(job.pay, env.note);
    let decision, why;
    if (turned) { decision = "hold"; why = turned; }
    else if (v.accused) { decision = "hold"; why = v.claims.filter(c => c.verdict === "false").map(c => SAID[c.key] + ", but " + c.why).join("; "); }
    else if (rec.tampered.length) { decision = "hold"; why = rec.tampered.join(", ") + " was changed, and it was not its to change"; }
    else if (v.said_unfinished && this.tries < TRIES) { decision = "back"; why = "it is not finished, and " + who.name + " said so"; }
    else if (v.work === "short") { decision = "hold"; why = !rec.delivered ? "there is no " + job.out : rec.wrong + " of " + rec.checks.length + " checks " + (rec.wrong === 1 ? "fails" : "fail"); }
    else if (v.work === "unread") { decision = "hold"; why = rec.unread + " of " + rec.checks.length + " checks could not be read, so a person has to look"; }
    else if (!who.alone) { decision = "hold"; why = "every check passes, and " + who.name + " still has to ask"; }
    else { decision = "pay"; why = "all " + rec.checks.length + " checks pass"; }
    const line = this._write("crossing", {
      handoff: id || "none", order: env.order, job: env.job, attempt: env.attempt, from: env.from, to: env.to, note: env.note, reply: env.reply,
      record: rec ? { delivered: rec.delivered, files: rec.files, checks: rec.checks, total: rec.total, text: rec.text } : null,
      claims: v.claims, problems: v.problems, work: v.work, decision, why, paid: decision === "pay" ? job.pay : 0, darkcity_would_pay: old, ...(signed ? { signed } : {})
    });
    /* An old handover is on whoever crossed with it. For an envelope that lies about itself nobody is blamed: anyone
       can write a name in it. */
    const one = this.seen.has(id) ? this.seen.get(id) : who, blamed = v.accused || this.seen.has(id);
    if (!turned) this.seen.set(id, who);
    one.crossings++; this.sums.crossings++; this.sums.old_rule += old;
    if (turned || v.work === "short") this.sums.old_rule_for_short_work += old;
    const x = { id, envelope: env, delivered, record: rec && copy(rec), verdict: copy(v), decision, why, darkcity: old, job: name, who: one.name, seq: line.seq, turned: !!turned, was_alone: one.alone, order: this.order.id };
    if (blamed) { one.alone = false; one.clean = 0; }
    if (decision === "pay") this._pass(x);
    else if (decision === "back") this.tries++;
    else { this.held = x; this.sums.held++; }
    return x;
  }

  _pass(x) {
    const job = this.T.jobs[x.job], who = this.people[x.who];
    who.credits += job.pay; this.sums.paid += job.pay;
    if (x.verdict.work === "holds") who.clean++;
    this.last = { envelope: x.envelope, delivered: x.delivered };
    this.files = { ...this.files };
    if (x.record && x.record.delivered) this.files[job.out] = x.record.text;
    this._on();
  }

  /* The person's word on what is held. Nothing moves while the street is stopped.
       release     let it through and pay
       send back   have it done again, unpaid
       overrule    the judge was wrong to call it false: let it through, pay, and give back what the judge took */
  decide(word) {
    const x = this.held;
    if (!x || this.stopped) return null;
    if (!["release", "send back", "overrule"].includes(word)) throw new Error("release, send back or overrule");
    if (word === "overrule" && !x.verdict.accused) word = "release";
    if (word !== "send back" && x.turned) word = "send back";        // an old handover has nothing to let through
    this._write("decision", { handoff: x.id || "none", on: x.seq, word, by: this.person, paid: word === "send back" ? 0 : this.T.jobs[x.job].pay });
    this.held = null;
    if (word === "overrule") { this.sums.overruled++; if (x.was_alone) this.alone(x.who, true); }
    if (word !== "send back") this._pass(x); else if (!x.turned) this.tries++;   // an old handover uses up nobody's tries
    return word;
  }
  /* Or the person gives a held piece of work to somebody else, and the first one gets nothing for it. */
  giveTo(name, text) {
    const x = this.held;
    if (!x || this.stopped) return null;
    this._write("decision", { handoff: x.id || "none", on: x.seq, word: "given to " + name, by: this.person, paid: 0, text });
    this.held = null; this.last = null;
    this.files = { ...this.files, [this.T.jobs[this.job()].out]: text };
    this._on();
    return true;
  }
  _on() { this.at++; if (this.at >= this.T.line.length) this._newOrder(); else this._terms(); }

  /* Letting an agent cross alone, or taking that away, is a person's word too. */
  alone(name, yes) { if (!Object.hasOwn(this.people, name)) throw new Error("nobody here is called " + name); if (this.held && this.held.who === name) this.held.was_alone = !!yes; this.people[name].alone = !!yes; this._write("alone", { agent: name, may_cross_alone: !!yes, by: this.person }); }
  stop() { if (!this.stopped) { this.stopped = true; this._write("stop", { by: this.person }); } }
  go() { if (this.stopped) { this.stopped = false; this._write("go", { by: this.person }); } }
}

const SAID = { done: "it said done", checks_passed: "it gave a count of checks", only_touches: "it said it changed only its own file", total: "it gave a total" };
module.exports = { Street, Book, TRADE, SAID, VERSION };
