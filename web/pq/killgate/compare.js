// The kill gate's verdict: reads the cases and the three runners' verdicts and checks (a)-(d).
// usage: node compare.js <cases.json> <js.json> <py.json> <noble.json> <out receipt.json> <utc stamp>
"use strict";
const fs = require("fs"), path = require("path"), crypto = require("crypto");
const [casesPath, jsPath, pyPath, noblePath, outPath] = process.argv.slice(2, 7).map((p) => path.resolve(p));
const stamp = process.argv[7];
const sha = (p) => crypto.createHash("sha256").update(fs.readFileSync(p)).digest("hex");
const doc = JSON.parse(fs.readFileSync(casesPath, "utf8"));
const js = JSON.parse(fs.readFileSync(jsPath, "utf8")), py = JSON.parse(fs.readFileSync(pyPath, "utf8")), nb = JSON.parse(fs.readFileSync(noblePath, "utf8"));
const C = doc.cases;
if (js.verdicts.length !== C.length || py.verdicts.length !== C.length || nb.verdicts.length !== C.length) throw new Error("verdict counts differ from case count");

const tally = (pred) => { const r = { n: 0, ok: 0, bad: [] }; C.forEach((c, i) => { const v = pred(c, i); if (v === null) return; r.n++; if (v) r.ok++; else if (r.bad.length < 20) r.bad.push({ id: c.id, group: c.group, set: c.set, tcId: c.tcId, why: c.why, js: js.verdicts[i], py: py.verdicts[i], noble: nb.verdicts[i] }); }); r.holds = r.n > 0 && r.ok === r.n; return r; };
const by = (pred, key) => { const out = {}; C.forEach((c, i) => { if (!pred(c)) return; const k = key(c); out[k] = (out[k] || 0) + 1; }); return out; };
const part = (c) => c.why.replace(/^flip HT\d+$/, "flip HT layer").replace(/ \(preHash, M' rebuilt\)$/, "");

const a = {
  what: "every ACVP sigVer test for SHA2-128s/128f gives the expected result (pure via verify, preHash via verifyInternal on M' built by the gate, internal via verifyInternal)",
  check: tally((c, i) => c.group === "acvp-sigVer" ? js.verdicts[i] === c.expect : null),
  by_interface: by((c) => c.group === "acvp-sigVer", (c) => c.set.slice(-4) + " " + c.iface + " expect=" + c.expect),
  domain_separation: tally((c, i) => c.group === "domain-separation" ? js.verdicts[i] === false : null),   // valid HashSLH-DSA signatures only
};
const b = {
  what: "every ACVP sigGen expected signature verifies under PK = sk[2n:], and fails after a one-bit flip in R, FORS, each hypertree layer, the message, the context and the public key",
  valid_verify: tally((c, i) => c.group === "acvp-sigGen" && c.op === null && c.expect === true ? js.verdicts[i] === true : null),
  flips_reject: tally((c, i) => c.group === "acvp-sigGen" && c.expect === false ? js.verdicts[i] === false : null),
  flips_by_part: by((c) => c.group === "acvp-sigGen" && c.expect === false, part),
  flips_not_made: doc.skipped.filter((s) => s.group === "acvp-sigGen"),
  by_interface: by((c) => c.group === "acvp-sigGen" && c.op === null && c.expect === true, (c) => c.set.slice(-4) + " " + c.iface),
};
const agree = (other) => (c, i) => js.verdicts[i] === true ? other.verdicts[i] === true : (js.verdicts[i] === false ? other.verdicts[i] === false : false);
const groupsOf = (pred) => by(pred, (c) => c.group);
const c_ = {
  what: "JS and styxx/slhdsa.py agree, accept for accept and reject for reject, on every case",
  all: tally(agree(py)),
  per_group: groupsOf(() => true),
  fresh_signatures: C.filter((x) => x.group === "fresh" && x.op === null && x.expect === true).length,
  fresh_by_set: by((x) => x.group === "fresh" && x.op === null && x.expect === true, (x) => x.set.slice(-4)),
  fresh_valid_accepted_by_both: tally((x, i) => x.group === "fresh" && x.op === null ? js.verdicts[i] === true && py.verdicts[i] === true : null),
  fresh_mutations_rejected_by_both: tally((x, i) => x.group === "fresh" && x.expect === false ? js.verdicts[i] === false && py.verdicts[i] === false : null),
  malformed_rejected_by_both: tally((x, i) => x.group === "malformed" ? js.verdicts[i] === false && py.verdicts[i] === false : null),
  python_raised: py.raised,
};
const d = {
  what: "JS and @noble/post-quantum agree, accept for accept and reject for reject, on every case (a noble throw counts as a reject)",
  all: tally(agree(nb)),
  noble_throws: nb.throws.length,
  noble_throws_by_why: nb.throws.reduce((o, t) => { o[t.why] = (o[t.why] || 0) + 1; return o; }, {}),
};
const expectAll = tally((c, i) => js.verdicts[i] === c.expect && py.verdicts[i] === c.expect && nb.verdicts[i] === c.expect);
const gate = { a: a.check.holds && a.domain_separation.holds, b: b.valid_verify.holds && b.flips_reject.holds, c: c_.all.holds && py.raised === 0, d: d.all.holds, js_never_threw: js.threw === 0 };
gate.holds = Object.values(gate).every(Boolean);

const acvpDir = path.join(path.dirname(casesPath), "..", "acvp");
const receipt = {
  what: "kill gate of the in-browser SLH-DSA verifier (invention 3): web/pq/slhdsa_verify.js against NIST ACVP, styxx/slhdsa.py and @noble/post-quantum",
  run_utc: stamp,
  inputs: {
    acvp: { repository: "https://github.com/usnistgov/ACVP-Server", commit: "c719d09ba78c58c8a2083f0967c23fafb2e088bc",
      files_sha256: Object.fromEntries(["sigVer_prompt", "sigVer_expectedResults", "sigGen_prompt", "sigGen_expectedResults"].map((f) => [`gen-val/json-files/SLH-DSA-${f.split("_")[0]}-FIPS205/${f.split("_")[1]}.json`, sha(path.join(acvpDir, f + ".json"))])) },
    cases_sha256: sha(casesPath), cases: C.length,
    fresh_sigs_sha256: sha(path.join(path.dirname(casesPath), "fresh_sigs.json")),
    killgate_scripts_sha256: Object.fromEntries(fs.readdirSync(__dirname).filter((f) => /\.(js|mjs|py|sh)$/.test(f)).sort()
      .map((f) => [f, crypto.createHash("sha256").update(fs.readFileSync(path.join(__dirname, f), "utf8").replace(/\r\n/g, "\n")).digest("hex")])),
    verifier: { sha256: js.verifier_sha256, bytes: js.verifier_bytes, node: js.node },
    python: { module_sha256: py.module_sha256, python: py.python },
    oracle: { package: nb.runner, node: nb.node },
  },
  gate, a, b, c: c_, d, all_three_match_expectation: expectAll,
  node_verify_ms: js.bench,
};
const data = JSON.stringify(receipt, null, 1) + "\n";
fs.writeFileSync(outPath, data);
if (fs.readFileSync(outPath, "utf8") !== data) throw new Error("write check failed");
const line = (r) => `${r.ok}/${r.n}${r.holds ? "" : " FAIL"}`;
console.log(`gate holds: ${gate.holds}  ${JSON.stringify(gate)}`);
console.log(`(a) sigVer ${line(a.check)}  domain separation ${line(a.domain_separation)}  ${JSON.stringify(a.by_interface)}`);
console.log(`(b) sigGen valid ${line(b.valid_verify)}  flips rejected ${line(b.flips_reject)}  ${JSON.stringify(b.flips_by_part)}  not made: ${b.flips_not_made.length}`);
console.log(`(c) JS==Python ${line(c_.all)}  fresh sigs ${c_.fresh_signatures} ${JSON.stringify(c_.fresh_by_set)}  fresh valid ${line(c_.fresh_valid_accepted_by_both)}  fresh flips ${line(c_.fresh_mutations_rejected_by_both)}  malformed ${line(c_.malformed_rejected_by_both)}  python raised ${py.raised}  groups ${JSON.stringify(c_.per_group)}`);
console.log(`(d) JS==noble ${line(d.all)}  noble throws ${d.noble_throws} ${JSON.stringify(d.noble_throws_by_why)}`);
console.log(`all three == expectation ${line(expectAll)}   node verify ms ${JSON.stringify(js.bench)}`);
for (const r of [a.check, a.domain_separation, b.valid_verify, b.flips_reject, c_.all, d.all, expectAll]) if (r.bad.length) console.log("BAD", JSON.stringify(r.bad.slice(0, 5)));
