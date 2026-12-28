"use strict";
/* sign.js: what is signed, and how. Ed25519, from Node's own crypto. A signature covers the order, the job, the try,
   the gate's fresh number, the name, the note, the claims, and the hash of every file handed over. */
const crypto = require("node:crypto");
const { dump } = require("../vendor/styxx-ledger/jcs");

const makeKey = () => { const k = crypto.generateKeyPairSync("ed25519"); return { secret: k.privateKey.export({ type: "pkcs8", format: "pem" }), open: k.publicKey.export({ type: "spki", format: "der" }).subarray(-32).toString("hex") }; };
const pub = hex => crypto.createPublicKey({ key: Buffer.concat([Buffer.from("302a300506032b6570032100", "hex"), Buffer.from(hex, "hex")]), type: "spki", format: "der" });
const sign = (secret, text) => crypto.sign(null, Buffer.from(text, "utf8"), secret).toString("hex");
const verify = (hex, text, sig) => { try { return /^[0-9a-f]{64}$/.test(hex) && /^[0-9a-f]{128}$/.test(sig) && crypto.verify(null, Buffer.from(text, "utf8"), pub(hex), Buffer.from(sig, "hex")); } catch (e) { return false; } };
const pick = e => ({ schema: "crossing/signed/v0", order: e.order, job: e.job, attempt: e.attempt, from: e.from, nonce: e.nonce, note: e.note, reply: e.reply, files: e.files.map(f => ({ name: f.name, sha256: f.sha256 })) });
const words = e => dump(pick(e));                                   // the exact text a handover's signature is over
const receiptWords = r => dump({ schema: "crossing/receipt/v0", line: r.line, entry_id: r.entry_id, decision: r.decision, paid: r.paid });
module.exports = { makeKey, sign, verify, words, receiptWords };
