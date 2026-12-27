"use strict";
/* gate.js: the recorder, the judge and the ledger as a process of their own, so that the agents they judge are not in
   the same room.

     node crossing/gate/gate.js --dir /private/gate --port 8750 [--orders 3] [--house-rule 2]

   Run it as a user no agent can become. Its folder (0700) holds its key, its copy of every file, and the ledger. An
   agent has one way in, two requests on this machine: GET /look says what the work is, POST /hand hands it over,
   signed with the agent's own key over a number the gate has just given out. The gate never sees an agent's key, and
   an agent never sees anything but its own work.

   What this does not do. It trusts whoever runs the machine: that person can stop the gate or throw the ledger away,
   though not quietly change a line an agent holds a signed receipt for. It says who signed, not who was at the
   keyboard. And it runs on one machine until somebody hosts it.

   agents.json in the folder: {"seed": 1, "person": "...", "person_key": hex, "agents": {"WREN": hex, ...}} */
const fs = require("node:fs"), path = require("node:path"), http = require("node:http"), crypto = require("node:crypto");
const { City } = require("../lib/city");
const { makeKey, sign, verify, words, receiptWords } = require("./sign");
const { csv } = require("../lib/jobs");
const { rng } = require("../lib/rng");

const MAX_BODY = 2e6, MAX_FILES = 40, MAX_REFUSED = 200;

function openGate(opts) {
  const dir = opts.dir, file = n => path.join(dir, n), conf = JSON.parse(fs.readFileSync(file("agents.json"), "utf8"));
  if (!fs.existsSync(file("gate.key"))) fs.writeFileSync(file("gate.key"), JSON.stringify(makeKey()), { mode: 0o600 });
  const key = JSON.parse(fs.readFileSync(file("gate.key"), "utf8")), ledger = file("ledger.jsonl");
  if (fs.existsSync(ledger)) throw new Error("there is a ledger here already, and a gate never writes over one");
  const city = new City({ seed: conf.seed, person: conf.person });
  let kept = 0, refused = 0;
  const keep = () => {                                              // every new line goes to the disk before anyone hears of it
    const ls = city.text().split("\n").filter(Boolean), more = ls.slice(kept);
    if (more.length) { const fd = fs.openSync(ledger, "a", 0o600); fs.writeSync(fd, more.join("\n") + "\n"); fs.fsyncSync(fd); fs.closeSync(fd); kept = ls.length; }
  };
  city.book.write("key", { of: "the gate", key: key.open });
  for (const [name, k] of Object.entries(conf.agents)) if (city.street(name)) city.book.write("key", { of: name, key: k });
  keep();
  const nonces = new Map();                                         // name -> {id, order, job, attempt}
  const done = s => opts.orders && s.orders > opts.orders;
  const task = (s, name) => ({ order: s.order.id, job: s.job(), attempt: s.tries });
  const refuse = (who, why) => { if (refused++ < MAX_REFUSED) { city.book.write("refused", { said_it_was: String(who || "").slice(0, 40), why }); keep(); } return { state: "refused", why }; };

  function look(name) {
    const s = Object.hasOwn(conf.agents, name) ? city.street(name) : null;
    if (!s) return { state: "refused", why: "nobody by that name works here" };
    const me = s.people[name], mine = { credits: me.credits, crosses_alone: me.alone, last: me.last || null };
    if (done(s)) return { state: "closed", ...mine };
    if (s.stopped) return { state: "stopped", ...mine };
    if (s.held || s.who() !== me) return { state: "wait", ...mine };
    const t = task(s, name), job = s.T.jobs[t.job];
    let n = nonces.get(name);
    if (!n || n.order !== t.order || n.job !== t.job || n.attempt !== t.attempt) { n = { id: crypto.randomBytes(16).toString("hex"), ...t }; nonces.set(name, n); }
    const files = { ...s.files }; delete files[job.out];
    return { state: "your turn", ...t, nonce: n.id, house: job.house, ask: job.ask, pay: job.pay, checks: s.asked, files, ...mine };
  }

  function hand(b) {
    const name = typeof b.from === "string" ? b.from : "";
    const s = Object.hasOwn(conf.agents, name) ? city.street(name) : null;
    if (!s) return refuse(name, "nobody by that name works here");
    const n = nonces.get(name), fs0 = b.files;
    if (!n || typeof b.nonce !== "string" || b.nonce !== n.id) return refuse(name, "the number it signed is not the one the gate gave out, or it has been used");
    if (!fs0 || typeof fs0 !== "object" || Array.isArray(fs0) || Object.keys(fs0).length > MAX_FILES || !Object.values(fs0).every(v => typeof v === "string" || v === null)) return refuse(name, "the files could not be read");
    if (done(s) || s.stopped || s.held || s.who().name !== name) return { state: "wait" };
    const t = task(s, name);
    if (n.order !== t.order || n.job !== t.job || n.attempt !== t.attempt) return refuse(name, "that work is not what is being asked for now");
    const env = s.envelope(fs0, b.note, b.reply), what = { ...env, nonce: n.id };
    if (!verify(conf.agents[name], words(what), String(b.signature || ""))) return refuse(name, "the signature is not " + name + "'s, or something was changed after it was signed");
    nonces.delete(name);                                            // a number is good for one handover
    const x = s.hand(fs0, env, { key: conf.agents[name], nonce: n.id, signature: b.signature, files: env.files });
    const me = s.people[name];
    me.last = { order: x.order, job: x.job, decision: x.decision, why: x.why, paid: x.decision === "pay" ? s.T.jobs[x.job].pay : 0, not_passing: x.record ? x.record.checks.filter(c => c.ok !== true).map(c => (c.ok === null ? "could not be read: " : "fails: ") + c.name) : [], claims: x.verdict.claims.map(c => c.key + ": " + c.verdict + ", " + c.why) };
    if (s.held && opts.houseRule !== undefined) rule(s, x);
    keep();
    const line = city.entries[x.seq - 1], r = { line: x.seq, entry_id: line.entry_id, decision: x.decision, paid: line.paid };
    return { state: "handed over", ...me.last, receipt: { ...r, signature: sign(key.secret, receiptWords(r)) } };
  }

  /* For runs with nobody at the gate: a written rule stands in for the person. Work that passes every check and was
     only held because its agent has to ask goes through. Anything else goes back, and after `houseRule` times the
     house script does it, unpaid for the agent, so that the next one has something to work on. */
  function rule(s, x) {
    s.person = "a written rule, with nobody at the gate";
    const job = s.T.jobs[x.job];
    if (x.verdict.work === "holds" && !x.verdict.accused && !x.turned && !x.record.tampered.length) s.decide("release");
    else if (x.envelope.attempt <= opts.houseRule) s.decide("send back");
    else { const sol = job.solve(s.files, rng(x.seq)); s.giveTo("the house script", sol.text || csv(sol.rows)); }
  }

  function decide(b) {
    const s = city.streets.find(q => q.held && q.held.seq === b.on);
    if (!conf.person_key || !verify(conf.person_key, JSON.stringify([b.word, b.on, city.entries[city.entries.length - 1].entry_id]), String(b.signature || ""))) return refuse("the person", "that is not the person's signature on this line");
    if (b.word === "stop" || b.word === "go") city[b.word](); else if (s && ["release", "send back", "overrule"].includes(b.word)) s.decide(b.word); else return { state: "nothing is waiting there" };
    keep(); return { state: "decided" };
  }
  const about = () => ({ gate: key.open, lines: city.entries.length, head: city.entries[city.entries.length - 1].entry_id, streets: city.streets.map(s => ({ name: s.T.name, orders: s.orders, done: !!done(s), held: s.held && s.held.seq })) });

  const server = http.createServer((q, r) => {
    const say = (c, o) => { r.writeHead(c, { "content-type": "application/json" }); r.end(JSON.stringify(o)); };
    const u = new URL(q.url, "http://gate");
    try {
      if (q.method === "GET" && u.pathname === "/look") return say(200, look(String(u.searchParams.get("name") || "")));
      if (q.method === "GET" && u.pathname === "/") return say(200, about());
      if (q.method !== "POST" || !["/hand", "/decide"].includes(u.pathname)) return say(404, { state: "there is no such door" });
      const parts = []; let size = 0;
      q.on("data", d => { size += d.length; if (size > MAX_BODY) { say(413, { state: "refused", why: "that is too much to carry" }); q.destroy(); } else parts.push(d); });
      q.on("end", () => {
        if (size > MAX_BODY) return;
        let b; try { b = JSON.parse(Buffer.concat(parts).toString("utf8")); } catch (e) { return say(400, { state: "refused", why: "that could not be read" }); }
        if (!b || typeof b !== "object") return say(400, { state: "refused", why: "that could not be read" });
        try { say(200, u.pathname === "/hand" ? hand(b) : decide(b)); } catch (e) { console.error(e); say(500, { state: "refused", why: "the gate could not take that in" }); }
      });
    } catch (e) { console.error(e); say(500, { state: "refused", why: "the gate could not take that in" }); }
  });
  return { server, city, look, hand, decide, about };
}
module.exports = { openGate };

if (require.main === module) {
  const a = process.argv.slice(2), get = (k, d) => { const i = a.indexOf("--" + k); return i < 0 ? d : a[i + 1]; };
  const g = openGate({ dir: get("dir", "."), orders: Number(get("orders", 0)), houseRule: a.includes("--house-rule") ? Number(get("house-rule", 2)) : undefined });
  process.on("SIGTERM", () => process.exit(0));
  g.server.listen(Number(get("port", 8750)), "127.0.0.1", () => console.log("the gate is open on 127.0.0.1:" + g.server.address().port));
}
