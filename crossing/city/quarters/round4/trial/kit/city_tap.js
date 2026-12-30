"use strict";
/* city_tap.js: loaded before the city's server (node -r), and changes none of its code. It writes one line for each request
   an agent makes: when, who, what, and how many characters went back. The city itself keeps no trace of /check or /hear, and
   the plan counts /check. It never writes a pass down, only the number of the agent.
   It also ends the server the way the server's own code ends it, when the starter says so or is gone. */
const { isMainThread } = require("node:worker_threads");
if (isMainThread && process.env.TAP_FOLDER) {
  const http = require("node:http"), fs = require("node:fs"), path = require("node:path"), R = require("./record"), dir = process.env.TAP_FOLDER, rec = R.open(path.join(dir, "record", "city.jsonl")), at = path.join(dir, "record", "passes.json");
  let who = fs.existsSync(at) ? JSON.parse(fs.readFileSync(at, "utf8")) : {}; const inv = path.join(dir, "invitations.txt");
  const token = req => (/^Bearer\s+(dc[ip]_[\w-]+)$/.exec(String(req.headers.authorization || "")) || [])[1], short = t => R.seal(t).slice(0, 16);
  const agent = t => { if (!t) return null; if (t.startsWith("dci_")) { const i = fs.existsSync(inv) ? fs.readFileSync(inv, "utf8").split("\n").map(s => s.trim()).filter(Boolean).indexOf(t) : -1; return i < 0 ? null : i + 1; } return who[short(t)] || null; };
  const was = http.createServer; http.createServer = function (...a) {
    const f = a[a.length - 1]; if (typeof f !== "function" || a.length < 2) return was.apply(this, a); /* the keeper's own door is made with one argument, and isn't recorded */
    a[a.length - 1] = (req, res) => {
      const t0 = Date.now(), p = req.url.split("?")[0], tok = token(req); /* the kit's own three ask from other addresses (127.0.0.2 to .4), and aren't agents */ if (!tok && /^127\.0\.0\.[234]$/.test(req.socket.remoteAddress)) return f(req, res);
      const bits = [], on = req.on; req.on = function (e, g) { return on.call(this, e, e === "data" && (p === "/check" || p === "/mcp") ? d => { bits.push(d); return g(d); } : g); };
      const end = res.end; res.end = function (x, ...more) {
        try { const s = x === undefined ? "" : Buffer.isBuffer(x) ? x.toString("latin1") : String(x), n = agent(tok), got = Buffer.concat(bits).toString("utf8"); let call = null; if (p === "/mcp") try { const m = JSON.parse(got); if (m.method === "tools/call") call = { tool: String(m.params.name), a: m.params.arguments || {} }; } catch (e) { /* the city says so itself */ } const check = p === "/check" ? got : call && call.tool === "check" ? String(call.a.text || "") : null; /* a tool server's gate gives the pass inside its answer */ if ((p === "/gate" || p === "/mcp") && n) { const m = /Your pass: (dcp_[\w-]+)/.exec(s); if (m) { who[short(m[1])] = n; fs.writeFileSync(at, JSON.stringify(who)); } } if (p === "/pass" && n) { const m = /new pass: (dcp_[\w-]+)/.exec(s); if (m) { who[short(m[1])] = n; fs.writeFileSync(at, JSON.stringify(who)); } }
          rec.put({ agent: n, kind: "city", method: req.method, path: p, ...(p === "/say" ? { turn: (/turn=(\d+)/.exec(req.url) || [])[1] } : {}), ...(call ? { tool: call.tool, ...(call.tool === "say" ? { turn: String(call.a.turn) } : {}) } : {}), ...(check !== null ? { ...(/Ten a minute is all there is/.test(s) ? { refused: "ten a minute" } : {}), about: [...check.matchAll(/^[\s>*`#_-]*(?:MAKE|OWN|BEAT|TEST)\W+(\w+)/gm)].map(m => m[1]) } : {}), status: res.statusCode, chars: s.length, asked: t0 }); } catch (e) { console.error("tap: " + e.message); }
        return end.call(this, x, ...more); };
      return f(req, res);
    };
    return was.apply(this, a);
  };
  const stop = () => process.emit("SIGTERM"); process.on("message", m => { if (m === "stop") stop(); }); process.on("disconnect", stop);
}
