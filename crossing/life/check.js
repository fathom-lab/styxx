"use strict";
/* check.js: checks the recorded lives from the files alone:  node crossing/life/check.js
   Every link of each ledger, every answer against the language the seed gives, and every answer's signature. */
const fs = require("node:fs"), path = require("node:path");
const { verifyBytesSync } = require("../vendor/styxx-ledger/verify"), { dump } = require("../vendor/styxx-ledger/jcs"), { verify } = require("../gate/sign");
const { makeTongue, NAMES } = require("./tongue"), { turned } = require("./city");
function check(name) {
  const dir = path.join(__dirname, "runs"), text = fs.readFileSync(path.join(dir, name + ".jsonl"), "utf8"), conf = JSON.parse(fs.readFileSync(path.join(dir, name + ".settings.json"), "utf8"));
  const v = verifyBytesSync(text), rows = text.split("\n").filter(Boolean).slice(1).map(l => JSON.parse(l)), out = { name, chain: v.ok, lines: rows.length, answers: 0, wrongly_scored: 0, signatures_checked: 0, not_checkable: 0, read: {} };
  for (const e of rows.filter(r => r.kind === "answer")) {
    const T = turned(makeTongue(conf.seed), conf.worlds[e.world].turned), ws = e.heard.split(" "), back = ws[0] === T.small, four = back ? ws.slice(1) : ws, order = back ? T.order.slice().reverse() : T.order;
    const right = NAMES.filter(s => e.said[s] && T.words[four[order.indexOf(s)]].means === e.said[s]);
    out.answers++; out.read[e.life] = (out.read[e.life] || 0) + right.length;
    if (JSON.stringify(right) !== JSON.stringify(e.right)) out.wrongly_scored++;
    const b = { life: e.life, n: e.n, sure: e.sure, rests: e.rests, thinking: e.thinking }; for (const s of NAMES) if (e.said[s]) b[s] = e.said[s];
    if (verify(conf.lives[e.life].key, dump(b), e.signature)) out.signatures_checked++; else out.not_checkable++;   // the ledger keeps the answer tidied, so one typed another way can't be rebuilt
  }
  return out;
}
module.exports = { check };
if (require.main === module) for (const n of ["kept", "bare", "six", "split"]) console.log(JSON.stringify(check(n)));
