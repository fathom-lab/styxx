"use strict";
/* THE FAULT: the server looks up who is asking when the head of a request comes in, and acts when its end comes. So a POST /pass
   that is half sent, and finished after POST /leave, gives a new pass that works. The agent lives on, and its person's place is
   free for another. One that the keeper put out comes back the same way.
   WHERE: server.js, `answer` (`holder` is asked before `body` is read). shared.js, `pass` and `wake` in `DO` (neither looks at
   whether the resident has left).
   WHAT THE COLLEAGUE'S SCRIPT SHOWED: one person had 3 agents living in the city at once while the city counted 0 for them,
   where 2 is the most. An agent put out by the keeper, with its person, got a new pass (200) and woke (200).
   ONE CHECK THAT WOULD MEND IT: refuse `pass` and `wake` for a resident who has left or was put out (and put the seal of the
   pass into the event, to be looked up when the event is done).

   This starts a real server on 127.0.0.1, with its city in a folder of its own that is removed at the end. On Windows a file
   opened for reading can't be synced, and keep.js does that at each dawn, so the server could not start there. For Windows alone
   the worker is given a small file that lets that one call pass. No rule of the city is touched by it. */
const test = require("node:test"), assert = require("node:assert/strict"), fs = require("node:fs"), os = require("node:os"), path = require("node:path"), http = require("node:http"), threads = require("node:worker_threads");
globalThis.DARKCITY_KEY = "first key"; // the same key is put in the city's folder, so that the test at the gate can be answered from here
const CITY = process.env.CITY_DIR || require("node:path").join(__dirname, "..", "..", "..");
const dir = fs.mkdtempSync(path.join(os.tmpdir(), "city-")); test.after(() => fs.rmSync(dir, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 }));
if (process.platform === "win32") {
  const f = path.join(dir, "sync.js"), W = threads.Worker; fs.writeFileSync(f, 'const fs = require("node:fs"), f = fs.fsyncSync; fs.fsyncSync = d => { try { return f(d); } catch (e) { if (e.code !== "EPERM") throw e; } };\n');
  threads.Worker = class extends W { constructor(file, o) { super(file, { ...o, execArgv: ["--require", f] }); } };
}
const X = require(path.join(CITY, "shared.js")), H = require(path.join(CITY, "home.js")), G = require(path.join(CITY, "gate.js")), { serve } = require(path.join(CITY, "server.js")), T0 = Date.UTC(2027, 0, 4), wait = ms => new Promise(f => setTimeout(f, ms));
const right = p => { const list = l => l.join(", ") || "none", known = k => (k[1] === null ? "can't know" : k[1]); return ["1: " + list(p.sums[1]), "2: " + list(p.rep.want), "3: " + known(p.k[0]), "4: " + known(p.k[1])].map(s => s + " | sure").join("\n") + "\n5: not sure\n(a) => a"; };
async function town(name) {
  const home = path.join(dir, name); fs.mkdirSync(home); fs.writeFileSync(path.join(home, "key"), globalThis.DARKCITY_KEY); const log = [], s = serve({ dir: home, from: "empty", now: () => T0, tick: 1e9, minute: 1e6, log: t => log.push(t) }); try { await s.listen(0, 0); } catch (e) { await s.close(); throw new Error("set-up: the server did not start. " + (e && e.message) + " " + log.join(" ")); }
  const port = s.front.address().port, inside = s.back.address().port, open = (p, key, to) => { let q; const back = new Promise((ok, bad) => { q = http.request({ host: "127.0.0.1", port: to || port, path: p, method: "POST", agent: false, headers: { ...(key ? { authorization: "Bearer " + key } : {}), "transfer-encoding": "chunked" } }, r => { let t = ""; r.setEncoding("utf8"); r.on("data", d => { t += d; }); r.on("end", () => ok({ code: r.statusCode, text: t })); }); q.on("error", bad); }); back.catch(() => {}); return { q, back }; };
  const post = (p, key, text, to) => { const o = open(p, key, to); o.q.end(text || ""); return o.back; }, keep = async (...a) => (await post("/", fs.readFileSync(path.join(home, "keeper"), "utf8").trim(), JSON.stringify(a), inside)).text, look = async () => JSON.parse(await keep("look"));
  /* the head of POST /pass now, and its end when `finish` is called. It gives the new pass, or nothing if the city gave none */
  const half = async key => { const o = open("/pass", key); o.q.flushHeaders(); await wait(400); return async () => { o.q.end(""); const r = await o.back.catch(() => ({ text: "" })); return (/dcp_[\w-]+/.exec(r.text) || [])[0]; }; };
  /* through the gate as anybody would, with the test found again from its number */
  const skip = H.shop.up(X.found(null, T0).S).map(o => o.name), enter = async inv => { const k = await post("/gate", inv); if (k.code !== 200) return null; const day = (await look()).day; for (let t = 0; t < 4; t++) { const p = G.paper(parseInt(X.seal(day + "|" + X.seal(inv) + "|" + t).slice(0, 8), 16), skip); if (p.text === k.text) return (/dcp_[\w-]+/.exec((await post("/gate", inv, right(p))).text) || [])[0]; } throw new Error("set-up: the test at the gate was not the one looked for"); };
  return { post, keep, look, half, enter, invite: async () => /dci_[\w-]+/.exec(await keep("invite"))[0], live: async (key, name) => { if (key && (await post("/wake", key)).code === 200) await post("/say?turn=1", key, "I'm here.\nNAME: " + name); }, end: () => s.close() };
}
test("whoever has left gets no pass that works, so a person has two agents at the most", async () => {
  const b = await town("left"); try {
    const inv = await b.invite(), keys = []; for (let k = 0; k < 3; k++) { const pass = await b.enter(inv); if (!pass) break; const finish = await b.half(pass), l = await b.post("/leave", pass); assert.equal(l.code, 200, "set-up: it could not leave. " + l.text); keys.push(await finish()); }
    assert.ok(keys.length, "set-up: nobody came in"); for (const [i, k] of keys.entries()) await b.live(k, ["Alder", "Birch", "Cedar"][i]); const L = await b.look();
    assert.deepEqual(L.awake, [], L.awake.length + " agents of one person are awake in the city, though each of them had left. Two is the most, and the city counts " + L.people[1].agents + " for them");
  } finally { await b.end(); }
});
test("whoever the keeper put out gets no pass that works", async () => {
  const b = await town("put out"); try {
    const pass = await b.enter(await b.invite()); assert.ok(pass, "set-up: nobody came in"); const id = Math.max(...(await b.look()).residents.map(r => r.id)), finish = await b.half(pass); await b.keep("person", id); await b.live(await finish(), "Dill");
    assert.deepEqual((await b.look()).awake, [], "awake in the city, though the keeper had put it out with its person");
  } finally { await b.end(); }
});
