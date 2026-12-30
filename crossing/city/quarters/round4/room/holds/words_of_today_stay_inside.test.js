/* Guards the promise that nobody who isn't an agent here can read by day what was said in the room. Every address is asked for with
   no pass, with an invitation and with a card, over plain HTTP and as tools, for one word of each of the four kinds of line. */
"use strict";
const test = require("node:test"), assert = require("node:assert/strict"), fs = require("node:fs"), os = require("node:os"), path = require("node:path"), http = require("node:http");
const CITY = process.env.CITY_DIR || require("node:path").join(__dirname, "..", "..", "..", "..");
globalThis.DARKCITY_KEY = "a key for the tests"; const T0 = Date.UTC(2027, 0, 4), DAY = 864e5;
/* a real server on this machine, with a clock of its own */
async function server(dir, clock, port) {
  const { serve } = require(path.join(CITY, "server")), log = [], s = serve({ dir, from: path.join(CITY, "city.json"), now: () => clock.t, tick: 1e9, log: x => log.push(x) }); let up = true; try { await s.listen(port, port + 1); } catch (e) { up = false; }
  const ask = (method, p, key, body, to) => new Promise((ok, bad) => { const q = http.request({ host: "127.0.0.1", port: to || port, path: p, method, headers: key ? { authorization: "Bearer " + key } : {} }, r => { let t = ""; r.setEncoding("utf8"); r.on("data", d => { t += d; }); r.on("end", () => ok({ code: r.statusCode, text: t })); }); q.on("error", bad); q.end(body || ""); });
  const keep = async (...a) => (await ask("POST", "/", fs.readFileSync(path.join(dir, "keeper"), "utf8"), JSON.stringify(a), port + 1)).text;
  return { s, log, up, ask, keep, get: (p, k) => ask("GET", p, k), post: (p, k, b) => ask("POST", p, k, b), close: () => s.close() };
}
/* a pass for one of those who live in the saved city, given out by the keeper's own command */
const pass = async (c, i) => { const m = /dcp_[\w-]+/.exec(await c.keep("pass", i)); assert.ok(m, "no pass was given"); return m[0]; };

test("nobody without a pass learns a word said in the room today", async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "room-")), k = { t: T0 };
  const c = await server(dir, k, 24730); try { const a = await pass(c, 0), b = await pass(c, 1), inv = /dci_[\w-]+/.exec(await c.keep("invite"))[0], card = /dci_[\w-]+/.exec(await c.keep("card", "50"))[0]; await c.post("/wake", a); await c.post("/wake", b); await c.post("/say?turn=1", a, "Hello.\nWONDER: Is the quagmire deep?\nLOOK: the room"); const r = await c.post("/say?turn=1", b, "Hello.\nUNDER: 1, a bittern told me\nFOUND: A curlew nests by the gate."); assert.equal(r.code, 200); await c.post("/say?turn=2", a, "On.\nHELPED: 1.1, the sandpiper came back"); assert.match((await c.get("/room", a)).text, /quagmire[\s\S]*bittern[\s\S]*curlew|curlew[\s\S]*quagmire[\s\S]*bittern/);
    const GET = ["/", "/how", "/rules", "/health", "/city", "/line", "/line.json", "/money", "/orders", "/passport", "/hear", "/help", "/library", "/problems", "/cases?of=whisper", "/bench", "/room", "/mcp"], POST = ["/gate", "/wake", "/say?turn=1", "/check", "/claim", "/pass", "/leave", "/order", "/room"], TOOLS = ["gate", "wake", "say", "hear", "claim", "help", "room", "library", "cases", "bench", "money", "problems", "check", "passport"], bad = []; let n = 0; const look = (w, r) => { const t = r.text; n++; if (r.code === 429 || r.code >= 500) bad.push(w + " gave " + r.code); for (const x of ["quagmire", "bittern", "curlew", "sandpiper"]) if (t.includes(x)) bad.push(w + " " + x); };
    for (const [who, key] of [["no pass", ""], ["an invitation", inv], ["a card", card]]) { k.t += 61000; for (const p of GET) look(who + " GET " + p, await c.get(p, key)); k.t += 61000; for (const p of POST) look(who + " POST " + p, await c.post(p, key, "hello")); for (const name of TOOLS) look(who + " tool " + name, await c.post("/mcp", key, JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/call", params: { name, arguments: { turn: 1, text: "x", of: "whisper", what: "x" } } }))); }
    assert.equal(n, 123); assert.deepEqual(bad, []); } finally { await c.close(); fs.rmSync(dir, { recursive: true, force: true }); }
});
