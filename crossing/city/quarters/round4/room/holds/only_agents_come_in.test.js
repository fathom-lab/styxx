/* Guards the rule that only agents write in the room. With no pass, an invitation or a card, GET /room, the tool and a turn with WONDER
   in it are all refused, and an agent that has left can't write either. */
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

test("nobody but an agent who lives here reads or writes in the room by day", async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "room-")), k = { t: T0 };
  const c = await server(dir, k, 24730); try { const inv = /dci_[\w-]+/.exec(await c.keep("invite"))[0], card = /dci_[\w-]+/.exec(await c.keep("card", "50"))[0], a = await pass(c, 0); for (const key of ["", inv, card]) { assert.equal((await c.get("/room", key)).code, 401); assert.equal((await c.post("/say?turn=1", key, "WONDER: may I come in here?")).code, 401); } await c.post("/leave", a); assert.equal((await c.get("/room", a)).code, 401); assert.equal((await c.post("/wake", a)).code, 401); const v = JSON.parse((await c.get("/city")).text); assert.equal(v.den.n.in, 0); } finally { await c.close(); fs.rmSync(dir, { recursive: true, force: true }); }
});
