"use strict";
/* node busy_reads.js A_PORT A_RUN B_PORT B_RUN LIVED_RECORD PASSFILE INVITEFILE OUT.json
   Does a read change the city?  A and B are two copies of one city that has lived, running side by side under the same code.
   1. Before anything is read, what A and B show to everyone (/city, without the parts that move by the clock alone) must be the same.
   2. A is read: every address the city names at its door, in its help and its rules, and every address a guest asked during the lived
      days; each one without a pass, with a resident's pass, and with an invitation nobody has used. Three rounds. After every single
      read, /city is looked at again and the size of the city's log is taken, so a change is pinned to the read before it.
   3. B is read once, the same way. If reading changes nothing, B's first answers are A's third answers.
   4. To show that the check can see a change at all: one write on A (an unused invitation is handed in at the gate), and A is read a
      fourth time. Now something has to differ.
   PASSFILE is any file with a resident's pass in it, INVITEFILE a file of invitations (the last line is used). Neither is printed or kept:
   OUT.json holds statuses, lengths and seals of answers, and for an answer that differs its first letters with passes taken out. */
const http = require("node:http"), fs = require("node:fs"), path = require("node:path"), crypto = require("node:crypto");
const [aPort, aRun, bPort, bRun, record, passFile, inviteFile, out] = process.argv.slice(2);
if (!out) { console.log("node busy_reads.js A_PORT A_RUN B_PORT B_RUN LIVED_RECORD PASSFILE INVITEFILE OUT.json"); process.exit(1); }
const seal = t => crypto.createHash("sha256").update(String(t)).digest("hex").slice(0, 16), wait = ms => new Promise(r => setTimeout(r, ms));
const hide = t => String(t).replace(/dc[ikp]_[\w-]{8,}/g, "<hidden>");
const pass = (/dcp_[\w-]{8,}/.exec(fs.readFileSync(passFile, "utf8")) || [])[0], invite = fs.readFileSync(inviteFile, "utf8").split(/\r?\n/).filter(Boolean).pop();
if (!pass) throw new Error("no pass in that file"); if (!/^dci_/.test(invite || "")) throw new Error("no invitation in that file");
let limited = 0, probes = 0, asked = 0;
function ask(port, method, p, from, bearer, body) {
  return new Promise((ok, bad) => {
    const q = http.request({ host: "127.0.0.1", port: +port, path: p, method, localAddress: from, timeout: 30000, headers: { ...(bearer ? { authorization: "Bearer " + bearer } : {}), ...(body !== undefined ? { "content-type": "text/plain; charset=utf-8", "content-length": Buffer.byteLength(body) } : {}) } }, r => { const l = []; r.on("data", d => l.push(d)); r.on("end", () => ok({ s: r.statusCode, t: Buffer.concat(l).toString("utf8") })); });
    q.on("timeout", () => q.destroy(new Error("no answer in 30 seconds"))); q.on("error", bad); q.end(body);
  });
}
async function get(port, method, p, from, bearer, body) { for (let i = 0; ; i++) { const r = await ask(port, method, p, from, bearer, body); asked++; if (!(r.s === 429 || r.s >= 400 && /a lot at once/i.test(r.t)) || i >= 5) return r; limited++; await wait(20000); } }
const city = async port => JSON.parse((await get(port, "GET", "/city", "127.0.0." + (20 + probes++ % 12))).t);
const shown = (o, mask) => { const c = { ...o }; for (const k of mask) delete c[k]; return seal(JSON.stringify(c)); };
const logSize = run => fs.statSync(path.join(run, "city", "log")).size;
const folder = run => { const d = path.join(run, "city"), l = []; const walk = (p, rel) => { for (const e of fs.readdirSync(p, { withFileTypes: true }).sort((x, y) => (x.name < y.name ? -1 : 1))) { const f = path.join(p, e.name), r = rel + e.name; if (e.isDirectory()) walk(f, r + "/"); else l.push(r + ":" + fs.statSync(f).size + ":" + seal(fs.readFileSync(f))); } }; walk(d, ""); return { seal: seal(l.join("\n")), files: l.map(x => x.split(":").slice(0, 2).join(":")) }; };
const WHO = [["no pass", null, "127.0.0.5"], ["a resident's pass", pass, "127.0.0.6"], ["an unused invitation", invite, "127.0.0.7"]];

(async () => {
  const R = { at: new Date().toISOString(), a: +aPort, b: +bPort };
  /* 1. the same before anything is read. What moves by the clock alone is found by looking twice, four seconds apart */
  const a0 = await city(aPort), b0 = await city(bPort); await wait(4000); const a1 = await city(aPort), b1 = await city(bPort);
  const moving = [...new Set([[a0, a1], [b0, b1]].flatMap(([x, y]) => Object.keys({ ...x, ...y }).filter(k => JSON.stringify(x[k]) !== JSON.stringify(y[k]))))];
  const apart = Object.keys({ ...a1, ...b1 }).filter(k => !moving.includes(k) && JSON.stringify(a1[k]) !== JSON.stringify(b1[k]));
  /* the two were started a moment apart, so their clocks may differ: those parts are named and left out of every comparison */
  const mask = [...moving, ...apart.filter(k => k === "clock")], differ0 = apart.filter(k => k !== "clock");
  R.start = { day: [a1.day, b1.day], parts: Object.keys(a1).length, moving_by_the_clock: moving, left_out: mask, parts_that_differ_between_the_two: differ0, same: !differ0.length, folders_same: folder(aRun).seal === folder(bRun).seal };
  console.log("before any read: A and B show the same: " + R.start.same + " (" + R.start.parts + " parts of /city, left out because they move by the clock: " + (mask.join(", ") || "none") + (differ0.length ? "; DIFFER: " + differ0.join(", ") : "") + "); the two folders are the same byte for byte: " + R.start.folders_same);

  /* 2. the addresses. Reading the door and the help is itself reading, so it's done on A and counts */
  const names = new Set();
  const take = t => { for (const m of String(t).matchAll(/https?:\/\/127\.0\.0\.1:\d+(\/[^\s"'<>)\]]*)/g)) names.add(m[1].replace(/[.,;:]+$/, "")); for (const m of String(t).matchAll(/\b(?:GET|POST|PUT|DELETE)\s+(\/[\w./?=&%+-]*)/g)) names.add(m[1].replace(/[.,;:]+$/, "")); };
  for (const p of ["/", "/help", "/how", "/rules"]) for (const [, b, from] of WHO.slice(0, 2)) take((await get(aPort, "GET", p, from, b)).t);
  const lived = fs.readFileSync(record, "utf8").split("\n").filter(Boolean).map(x => JSON.parse(x)); for (const x of lived) if (x.path && x.path[0] === "/") names.add(x.path);
  const list = [...names].filter(p => p.length < 200 && !/\{|</.test(p)).sort(); R.addresses = list;
  console.log("addresses: " + list.length + " (named by the city itself, or asked by a guest during the lived days)");

  const round = async (port, run, label, who = WHO) => {
    const rows = []; let before = shown(await city(port), mask), size = logSize(run);
    for (const [name, bearer, from] of who) for (const p of list) {
      const r = await get(port, "GET", p, from, bearer); await wait(40);
      const after = shown(await city(port), mask), size1 = logSize(run), body = r.t.split("127.0.0.1:" + port).join("127.0.0.1:PORT");
      rows.push({ who: name, path: p, s: r.s, len: body.length, seal: seal(body), city_changed: after !== before, log_grew: size1 - size, first: hide(body.slice(0, 160)).replace(/\s+/g, " ") }); before = after; size = size1; await wait(330);
    }
    const c = rows.filter(x => x.city_changed), g = rows.filter(x => x.log_grew);
    console.log(label + ": " + rows.length + " reads; the city showed something else after " + c.length + " of them" + (c.length ? " (" + c.slice(0, 8).map(x => x.who + " " + x.path).join("; ") + ")" : "") + "; its log grew after " + g.length + (g.length ? " (" + g.slice(0, 8).map(x => x.who + " " + x.path + " +" + x.log_grew).join("; ") + ")" : ""));
    return rows;
  };
  const differ = (X, Y) => X.map((x, i) => [x, Y[i]]).filter(([x, y]) => !y || x.s !== y.s || x.seal !== y.seal).map(([x, y]) => ({ who: x.who, path: x.path, one: [x.s, x.len, x.first.slice(0, 110)], other: y ? [y.s, y.len, y.first.slice(0, 110)] : null }));
  const fa0 = folder(aRun), fb0 = folder(bRun);
  const A1 = await round(aPort, aRun, "A, first round"), A2 = await round(aPort, aRun, "A, second round"), A3 = await round(aPort, aRun, "A, third round");
  const fa3 = folder(aRun), B1 = await round(bPort, bRun, "B, its only round"), fb1 = folder(bRun);
  R.a_folder_same_after_three_rounds = fa0.seal === fa3.seal; R.b_folder_same_after_one_round = fb0.seal === fb1.seal;
  R.a1_b1 = differ(A1, B1); R.a3_b1 = differ(A3, B1); R.a1_a3 = differ(A1, A3);
  const st = {}; for (const x of A1) st[x.who + " " + x.s] = (st[x.who + " " + x.s] || 0) + 1; R.statuses_first_round = st;
  console.log("A's folder is byte for byte the same after three rounds: " + R.a_folder_same_after_three_rounds + "; B's after one: " + R.b_folder_same_after_one_round);
  console.log("answers that differ: A's first round and B's first " + R.a1_b1.length + "; A's third and B's first " + R.a3_b1.length + "; A's first and A's third " + R.a1_a3.length);
  for (const d of R.a3_b1.slice(0, 12)) console.log("   differs (A third, B first): " + d.who + " " + d.path + "  A: " + JSON.stringify(d.one) + "  B: " + JSON.stringify(d.other));
  const end = shown(await city(aPort), mask), endB = shown(await city(bPort), mask); R.same_at_the_end = end === endB; console.log("after all the reading, A and B still show the same: " + R.same_at_the_end);

  /* 4. can the check see a change at all? One write on A */
  const size = logSize(aRun), w = await get(aPort, "POST", "/gate", "127.0.0.7", invite); await wait(300);
  const after = shown(await city(aPort), mask), grew = logSize(aRun) - size, A4 = await round(aPort, aRun, "A, fourth round, after one write");
  R.one_write = { what: "POST /gate with the unused invitation", status: w.s, answer_starts: hide(w.t.slice(0, 120)).replace(/\s+/g, " "), city_changed: after !== end, log_grew: grew, folder_changed: folder(aRun).seal !== fa3.seal, answers_that_now_differ_from_b: differ(A4, B1).length, which: differ(A4, B1).slice(0, 10).map(d => d.who + " " + d.path) };
  console.log("one write on A (" + R.one_write.what + ", status " + w.s + "): what the city shows changed: " + R.one_write.city_changed + "; the log grew by " + grew + "; the folder changed: " + R.one_write.folder_changed + "; answers that now differ from B: " + R.one_write.answers_that_now_differ_from_b + (R.one_write.which.length ? " (" + R.one_write.which.join("; ") + ")" : ""));
  R.asked = asked; R.told_to_slow_down = limited; R.rounds = { A1, A2, A3, B1, A4 };
  fs.writeFileSync(out, JSON.stringify(R, null, 1)); console.log("requests made: " + asked + "; told to slow down: " + limited + " times; written: " + path.basename(out));
})().catch(e => { console.log("stopped on: " + hide(e.stack || e.message)); process.exit(1); });
