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

   The house lives in ./house (or the folder named in QUARTERS): house.json between lives, book.jsonl beside it.
   A life is kept as its replies so far and played again from the start each time, so nothing is saved half done.
   A house that is not there yet is made and saved at the first wake.
   Each time the house is saved this prints one line. Kept somewhere these files' holder cannot write, it is what
   makes the record checkable. MARK in the environment is the word for who holds NAME: the first one given is kept. */
const fs = require("fs"), path = require("path"), q = require("./rules");
const [, , cmd, a, b] = process.argv, dir = process.env.QUARTERS || path.join(__dirname, "house"), at = f => path.join(dir, f), mark = process.env.MARK ? { mark: process.env.MARK } : undefined;
const open = () => (fs.existsSync(at("house.json")) ? q.load(JSON.parse(fs.readFileSync(at("house.json"), "utf8"))) : q.open({}));
const keep = H => { fs.mkdirSync(dir, { recursive: true }); fs.writeFileSync(at("house.json"), JSON.stringify(q.dump(H))); fs.writeFileSync(at("book.jsonl"), H.book.text()); const h = q.head(H); console.log("(the line to keep somewhere else: " + q.anchorLine(H) + ")"); };
async function live(name, reply) {
  if (!fs.existsSync(at("house.json"))) keep(q.open({})); /* a new house is saved before its first life: a life is played again from the start at every reply, and it has to be the same house each time */
  const H = open(), f = at("life-" + name + ".json"), said = fs.existsSync(f) ? JSON.parse(fs.readFileSync(f, "utf8")) : []; if (reply !== undefined) said.push(reply);
  let i = 0, waits = null; const l = await q.life(H, name, async turns => { if (i < said.length) return said[i++]; waits = turns[turns.length - 1].content; throw { code: "waiting" }; }, null, mark);
  if (!l.calls && l.state !== "ended") return console.log("Nothing happened: " + l.state + ".");
  fs.mkdirSync(dir, { recursive: true });
  if (l.why === "waiting") { fs.writeFileSync(f, JSON.stringify(said)); return console.log(waits + "\n\n(" + name + " is awake and waits for reply " + (said.length + 1) + ". Put the reply in a file, then: node by_hand.js say " + name + " FILE)"); }
  keep(H); if (fs.existsSync(f)) fs.unlinkSync(f); console.log(name + "'s life is over (" + l.state + "). Its last words: " + (l.words || "none") + "\n" + l.did.map(d => "- " + d.k + (d.ok ? "" : ", not done: " + d.why) + (d.k === "hand" ? ", paid " + d.paid : "")).join("\n") + "\n" + JSON.stringify(q.sums(H)));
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
  console.log("node by_hand.js wake NAME | say NAME FILE | book [LINE] | stop | go | pardon NAME | differs [COPY] | deliver N");
})().catch(e => { console.error(e && e.message ? e.message : e); process.exit(1); });
