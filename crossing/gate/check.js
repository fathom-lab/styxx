"use strict";
/* check.js: checks a gate's ledger with nothing but the ledger. Every link of the chain, every handover's signature
   against the key written at the top, and, if you have them, an agent's receipts against the lines they are for.

     node crossing/gate/check.js ledger.jsonl [receipts.jsonl ...] */
const fs = require("node:fs");
const { verifyBytesSync } = require("../vendor/styxx-ledger/verify");
const { verify, words, receiptWords } = require("./sign");
function check(text, receipts) {
  const v = verifyBytesSync(text), rows = text.split("\n").filter(Boolean).slice(1).map(l => JSON.parse(l)), keys = {}, bad = [];
  let signed = 0;
  for (const e of rows) {
    if (e.kind === "key") keys[e.of] = e.key;
    if (e.kind !== "crossing") continue;
    const s = e.signed;
    if (!s || s.key !== keys[e.from] || !verify(s.key, words({ ...e, nonce: s.nonce, files: s.files }), s.signature)) bad.push(e.seq); else signed++;
  }
  const lost = (receipts || []).filter(r => !verify(keys["the gate"], receiptWords(r), r.signature) || !rows[r.line - 1] || rows[r.line - 1].entry_id !== r.entry_id || rows[r.line - 1].decision !== r.decision).map(r => r.line);
  return { chain: v.ok, problems: v.problems, lines: rows.length, signed, unsigned: bad, receipts: (receipts || []).length, receipts_not_kept: lost };
}
module.exports = { check };
if (require.main === module) { const r = check(fs.readFileSync(process.argv[2], "utf8"), process.argv.slice(3).flatMap(f => fs.readFileSync(f, "utf8").split("\n").filter(Boolean).map(l => JSON.parse(l)))); console.log(JSON.stringify(r, null, 1)); process.exit(r.chain && !r.unsigned.length && !r.receipts_not_kept.length ? 0 : 1); }
