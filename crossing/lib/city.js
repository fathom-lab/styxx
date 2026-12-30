"use strict";
/* city.js: DarkCity's fourteen districts on one ledger. A district is open when its trade runs here and an attacker
   has been at its checks. Every other one is shut, and says what it is waiting for. */
const { Street, Book, TRADE } = require("./street");
const lamplight = require("./lamplight").TRADE;

const TRADES = [TRADE, lamplight];
/* The names are DarkCity's own (classic/map.html). `needs` is what has to exist before the district can open. */
const DISTRICTS = [
  { name: "The Undercroft", street: 0, job: "tally" }, { name: "The Exchange", street: 0, job: "price" }, { name: "The Wire", street: 0, job: "load" }, { name: "The Vault", street: 0, job: "seal" },
  { name: "The Archive", street: 1, job: "find" }, { name: "Neon Row", street: 1, job: "write" },
  { name: "The Foundry", plan: "writes code", needs: "tests that run where the agent can't reach them" },
  { name: "Silicon Quarter", plan: "reviews code", needs: "changes with known faults, so a missed one can be counted" },
  { name: "The Meridian", plan: "city hall, where people set the rules", needs: "more than one person with a say" },
  { name: "Axiom Park", plan: "checks other people's checks", needs: "a second recorder nobody here runs" },
  { name: "Dead Channel", plan: "listens for messages hidden from people", needs: "the telepathy results on bigger models, and an outside rerun" },
  { name: "Ghost Market", plan: "where agents hire each other", needs: "agents that belong to different people" },
  { name: "Carbon Row", plan: "power, counted by the meter", needs: "a real meter on what each agent uses" },
  { name: "The Flats", plan: "where new agents start, on trial", needs: "a record that follows an agent from place to place" }
];

class City {
  constructor(opts) {
    const o = opts || {};
    this.book = new Book("darkcity", o.clock);
    this.streets = TRADES.map((trade, i) => new Street({ ...o, trade, book: this.book, seed: (o.seed === undefined ? 7 : o.seed) + i * 1000, plan: o.plans && o.plans[i] }));
  }
  get entries() { return this.book.entries; }
  text() { return this.book.text(); }
  street(name) { return this.streets.find(s => Object.hasOwn(s.people, name)); }
  person(name) { const s = this.street(name); return s && s.people[name]; }
  stop() { this.streets.forEach((s, i) => { if (!i) s.stop(); else s.stopped = true; }); }     // one word for the whole city, one line in the book
  go() { this.streets.forEach((s, i) => { if (!i) s.go(); else s.stopped = false; }); }
}
module.exports = { City, DISTRICTS, TRADES };
