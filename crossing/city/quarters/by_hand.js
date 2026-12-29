"use strict";
/* by_hand.js: one agent's life in the Quarters, a reply at a time, with no model server and nothing paid for.
   Whoever is at the keyboard carries the texts to an agent and back.

     node by_hand.js wake NAME          wake NAME, or show again what it is waiting on
     node by_hand.js say NAME FILE      give it the reply in FILE, and show what it is told next
     node by_hand.js book [LINE]        the sums of the house, each agent's standing, and what the audit finds. With the
                                        line you kept after the last life (quarters anchor DAY head HASH seq N), it
                                        also tells a book written again, put back to an older day, or added to
     node by_hand.js stop | go          the person's word: nothing moves while the house is stopped
     node by_hand.js pardon NAME        give back NAME's last fine, for a claim the gate got wrong
     node by_hand.js differs [COPY]     before the person signs for files that do not open: what is wrong with them. The book
                                        holds only a digest of the state, so the values can be named only against a COPY
                                        of house.json that was kept earlier and still opens. It writes nothing
     node by_hand.js deliver N          work is short from now on, and the customer brings N orders

   A house on a fixed supply of test units (made with SUPPLY and RATE in the environment; KEEPER names the person who
   holds the whole supply outside at the start, "holder" if not given). Everything outside it is the stand-in ledger of
   supply.js, kept beside the house in outside.json, and each of these moves both sides or neither:
     node by_hand.js give FROM TO N         units from one person outside to another
     node by_hand.js own NAME PERSON        with NAME's MARK in the environment: what NAME sends out by its own step goes to PERSON
     node by_hand.js bring PERSON NAME N    a person's units into the purse of an agent that has woken here
     node by_hand.js fund PERSON N RATE|none   a customer's units into the till: the gate pays for checked work only out of it. RATE is the
                                            highest rate at which they may be used, for everything that customer has in the till, and
                                            none says that it wants no limit. It is said at every payment: without it nothing is paid,
                                            and what the limit means and where the rate has been is shown instead
     node by_hand.js fund PERSON N RATE|none ways K   at a customer's first payment only: it has K ways of its own (1, 2 or 3)
                                            that a file handed in for its orders must also keep. The house never says which
                                            they are. house.json holds what they are drawn from: never show it to an agent
     node by_hand.js refund PERSON N        a customer takes back what is not set apart for an open contract
     node by_hand.js send NAME N PERSON     out of NAME's purse to PERSON, with MARK in the environment
     node by_hand.js stay PERSON NAME N D|none   upkeep paid ahead for an agent the person does not run (and: unstay). D is the most it pays
                                            toward one wake's dues, for all that person has paid ahead for that agent, and none says that
                                            it wants no limit. It is said at every payment too. Nothing limits how many wakes it pays for
     node by_hand.js draw N PERSON WHY      the person's own: out of the keep, with the reason in words
     node by_hand.js remeasure RATE WHY     so many units stand for one of the house's measure from now on. It moves by four times at the
                                            most, and once in a round: when every resident has woken since, or after seven days. When
                                            it may not move this prints why and changes nothing
     node by_hand.js outside                who holds what outside, what is held for the house, and whether it covers it

   POINTERS=1 and PAGES=1 in the environment when a house is made: its residents may point one another at a lesson,
   and may rent more room from their own purse. Neither can be added to a house later, nor taken from it.

   The house lives in ./house (or the folder named in QUARTERS): house.json between lives, book.jsonl beside it.
   A life is kept as its replies so far and played again from the start each time, so nothing is saved half done.
   A house that is not there yet is made and saved at the first wake.
   Each time the house is saved this prints one line. Kept somewhere these files' holder cannot write, it is what
   makes the record checkable. MARK in the environment is the word for who holds NAME: the first one given is
   kept. In a house on a fixed supply it is given at the first wake of a name or never, and a name with none can never
   send a unit out: so a first life there is refused without MARK, unless NOMARK=1 says that is meant. */
const fs = require("fs"), path = require("path"), q = require("./rules"), S = require("./supply");
const [, , cmd, a, b] = process.argv, dir = process.env.QUARTERS || path.join(__dirname, "house"), at = f => path.join(dir, f), mark = process.env.MARK ? { mark: process.env.MARK } : undefined;
/* a new house stands on a fixed supply if SUPPLY is in the environment, and is the house it always was if not */
const whole = (x, what) => { if (!/^[0-9]{1,16}$/.test(String(x))) throw new Error(what + " is a whole number, and this is not one: " + x); return Number(x); };
const fresh = () => ({ ...(process.env.SUPPLY ? { supply: whole(process.env.SUPPLY, "SUPPLY"), rate: whole(process.env.RATE || "1", "RATE") } : {}), ...(process.env.POINTERS ? { pointers: true } : {}), ...(process.env.PAGES ? { pages: true } : {}) });
const open = () => {
  const asked = [process.env.POINTERS ? "pointers" : "", process.env.PAGES ? "pages" : ""].filter(Boolean), words = { pointers: "pointers", pages: "room for rent" };
  if (!fs.existsSync(at("house.json"))) { if (asked.length) console.log("(a house made now has " + asked.map(k => words[k]).join(" and ") + ": neither can be added later, nor taken away)"); return q.open(fresh()); }
  const H = q.load(JSON.parse(fs.readFileSync(at("house.json"), "utf8"))), lacks = asked.filter(k => !H.q[k]);
  if (lacks.length) console.log("(the environment asks for " + lacks.map(k => words[k]).join(" and ") + ", but this house was made without, and that does not change)");
  return H;
};
/* the stand-in for everything outside such a house. It is read back field by field, and refused if its units no longer add up to the supply */
const bare = o => Object.assign(Object.create(null), o);
function ledger(H) {
  if (!fs.existsSync(at("outside.json"))) return S.make(H.q.cap.supply, { [process.env.KEEPER || "holder"]: H.q.cap.supply });
  const d = JSON.parse(fs.readFileSync(at("outside.json"), "utf8")), L = { supply: d.supply, out: bare(d.out), held: d.held, waiting: bare(d.waiting), owners: bare(d.owners), seen: d.seen, head: d.head }, c = S.check(L);
  if (!c.ok || L.supply !== H.q.cap.supply) throw new Error("outside.json does not add up: " + (c.problems.join("; ") || "it is the ledger of another supply")); return L;
}
const save = L => fs.writeFileSync(at("outside.json"), JSON.stringify(L));
const keep = H => { fs.mkdirSync(dir, { recursive: true }); fs.writeFileSync(at("house.json"), JSON.stringify(q.dump(H))); fs.writeFileSync(at("book.jsonl"), H.book.text()); const h = q.head(H); console.log("(the line to keep somewhere else: " + q.anchorLine(H) + ")"); };
async function live(name, reply) {
  const made = fs.existsSync(at("house.json")), H0 = open(); /* asked before a new house is saved, so that a refusal leaves nothing behind */
  if (H0.q.cap && !mark && process.env.NOMARK !== "1" && !Object.hasOwn(H0.q.who || {}, name)) return console.log("Nothing happened. In a house on a fixed supply a name is given its mark at its first wake or never, and a name with none can never send a unit out. Give MARK in the environment at every step of this first life, or NOMARK=1 to wake " + name + " with none for good.");
  if (!made) keep(H0); /* a new house is saved before its first life: a life is played again from the start at every reply, and it has to be the same house each time */
  const H = made ? H0 : open(), f = at("life-" + name + ".json"), said = fs.existsSync(f) ? JSON.parse(fs.readFileSync(f, "utf8")) : [];
  if (reply !== undefined) said.push(reply);
  let i = 0, waits = null; const l = await q.life(H, name, async turns => { if (i < said.length) return said[i++]; waits = turns[turns.length - 1].content; throw { code: "waiting" }; }, null, mark);
  if (!l.calls && l.state !== "ended") return console.log("Nothing happened: " + l.state + ".");
  fs.mkdirSync(dir, { recursive: true });
  if (l.why === "waiting") { fs.writeFileSync(f, JSON.stringify(said)); return console.log(waits + "\n\n(" + name + " is awake and waits for reply " + (said.length + 1) + ". Put the reply in a file, then: node by_hand.js say " + name + " FILE" + (mark ? ", with the same MARK in the environment" : process.env.NOMARK === "1" ? ", with NOMARK=1 in the environment" : "") + ")"); }
  keep(H); if (fs.existsSync(f)) fs.unlinkSync(f); if (H.q.cap) { const L = ledger(H), sent = S.sync(L, H); save(L); if (sent) console.log("(" + sent + " units went outside by the agent's own step" + (L.owners[name] ? "" : ", and wait there until somebody is recorded for " + name + ": node by_hand.js own " + name + " PERSON, with its MARK in the environment") + ")"); }
  const w = (H.q.who || {})[name], ends = w ? "\nAt the end " + name + " holds " + w.purse + " in its purse" + (w.stake ? ", " + w.stake + " in its stake" : "") + (w.owes ? ", and owes " + w.owes : "") + "." : "";
  console.log(name + "'s life is over (" + l.state + "). Its last words: " + (l.words || "none") + ends + "\n" + l.did.map(d => "- " + d.k + (d.ok ? "" : ", not done: " + d.why) + (d.k === "hand" ? ", paid " + d.paid : "")).join("\n") + "\n" + JSON.stringify(q.sums(H)));
}
/* what differs in the files, printed and nothing more. A copy that ends at another line of the book differs also by what was done in between, and that is said */
function differs(copy) {
  if (!fs.existsSync(at("house.json"))) return console.log("There is no house in " + dir + "."); const d = JSON.parse(fs.readFileSync(at("house.json"), "utf8")); let why = ""; try { q.load(d); } catch (e) { why = e.message; }
  console.log(why || "The house opens, and its state is the one its book was sealed with: nothing differs."); if (!copy) return why && console.log("The book holds only a digest of that state, so nobody can name the values that differ from these files alone. With a copy that was kept earlier: node by_hand.js differs COPY");
  const K = q.load(JSON.parse(fs.readFileSync(copy, "utf8"))), last = K.book.entries[K.book.entries.length - 1], end = String(d.book).trimEnd().split("\n").pop(); let same = false; try { same = JSON.parse(end).entry_id === last.entry_id; } catch (e) { /* a last line that cannot be read is another */ } K.q = d.q; if (d.person) K.person = d.person; const l = q.differs(K);
  console.log((same ? "The copy ends at the same line of the book, line " + last.seq + ". " : "The copy ends at line " + last.seq + " of its book, and these files end at another: what the house did since is among these too. ") + (l.length ? (l.length === 1 ? "1 value differs" : l.length + " values differ") + " from the copy:\n" + l.map(c => "- " + c.at + (c.order ? " put in another order" : " from " + JSON.stringify(c.was) + " to " + JSON.stringify(c.now))).join("\n") : "No value differs from the copy."));
}
(async () => {
  if (cmd === "differs") return differs(a);
  if (cmd === "wake" && a) return live(a);
  if (cmd === "say" && a && b) return live(a, fs.readFileSync(b, "utf8"));
  const H = open();
  if (cmd === "book") return console.log(JSON.stringify({ sums: q.sums(H), audit: q.audit(H, a && b ? { head: /^\d+$/.test(a) ? { seq: Number(a), head: b } : process.argv.slice(3).join(" "), last: true } : undefined), standing: Object.keys(H.q.who).map(n => q.standing(H, n)) }, null, 1));
  if (cmd === "stop" || cmd === "go") { q[cmd](H); keep(H); return console.log("The house is " + (H.q.stopped ? "stopped." : "open.")); }
  if (cmd === "pardon" && a) { q.pardon(H, a); keep(H); return console.log("Pardoned."); }
  if (cmd === "deliver" && a) { q.deliver(H, Number(a)); keep(H); return console.log("The board has " + H.q.offers + " orders."); }
  const rest = process.argv.slice(3), n = x => whole(x, "a number of units"), limit = x => (x === undefined ? undefined : { most: x === "none" ? null : whole(x, "a limit") }), SUP = {
    give: (L, from, to, x) => S.give(L, from, to, n(x)), own: (L, name, p) => S.own(L, H, name, process.env.MARK, p), bring: (L, p, name, x) => S.bring(L, H, p, name, n(x)), fund: (L, p, x, most, w, k) => { const o = limit(most); if (w !== undefined && (w !== "ways" || !/^[123]$/.test(String(k)) || !o)) throw new Error("after the limit comes `ways K`, with K 1, 2 or 3, and only with the limit named"); return S.fund(L, H, p, n(x), w === undefined ? o : { ...o, ways: Number(k) }); }, refund: (L, p, x) => S.refund(L, H, p, n(x)),
    send: (L, name, x, p) => S.send(L, H, name, process.env.MARK, n(x), p), stay: (L, p, name, x, most) => S.stay(L, H, p, name, n(x), limit(most)), unstay: (L, p, name, x) => S.unstay(L, H, p, name, n(x)),
    draw: (L, x, p, ...why) => S.draw(L, H, n(x), why.join(" "), p), remeasure: (L, r, ...why) => q.remeasure(H, whole(r, "the rate"), why.join(" ")), outside: () => null,
  };
  if (Object.hasOwn(SUP, cmd)) {
    if (!H.q.cap) throw new Error("this house was not made on a fixed supply (SUPPLY and RATE in the environment, before its first wake)"); if (typeof S[cmd] !== "function" && !["remeasure", "outside"].includes(cmd)) throw new Error("these rules have no " + cmd);
    const L = ledger(H); if (cmd !== "outside" || S.reserves(L, H).why === undefined) S.sync(L, H);
    let got; try { got = SUP[cmd](L, ...rest); } catch (e) { if ((cmd === "fund" || cmd === "stay") && rest[cmd === "fund" ? 2 : 3] === undefined) throw new Error(e.message + ". Here that is one more word at the end, a number or none: node by_hand.js " + [cmd, ...rest].join(" ") + " none"); throw e; } if (cmd !== "outside") { keep(H); save(L); }
    const pays = cmd === "fund" || cmd === "stay", now = cmd === "fund" ? H.q.cap.till.find(x => x.by === rest[0]) : undefined;      // what a payment gives back is said again: its units, its limit and what the limit is measured against now
    return console.log(JSON.stringify({ did: cmd === "outside" ? undefined : cmd, units: typeof got === "number" ? got : pays ? got.units : undefined, limit: pays ? { most: got.most === null ? "none" : got.most, ...(cmd === "stay" ? { dues: got.dues } : { rate: got.rate }) } : undefined, customer: now ? { place_in_the_till: H.q.cap.till.indexOf(now) + 1, ways_of_its_own: now.ways || 0 } : undefined, outside: { holds: L.out, waiting: L.waiting, recorded: L.owners, held_for_the_house: L.held, adds_up: S.check(L).ok }, reserves: S.reserves(L, H), sums: q.sums(H) }, null, 1));
  }
  console.log("node by_hand.js wake NAME | say NAME FILE | book [LINE] | stop | go | pardon NAME | differs [COPY] | deliver N");
})().catch(e => { console.error(e && e.message ? e.message : e); process.exit(1); });
