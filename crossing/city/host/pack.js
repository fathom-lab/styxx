"use strict";
/* pack.js: everything a server needs, in one file.   node host/pack.js OUT.tgz
   It takes the files the server really loads, and the page, and nothing else. No key, pass or log is ever in it. */
const fs = require("node:fs"), os = require("node:os"), path = require("node:path"), { execFileSync } = require("node:child_process"), root = path.join(__dirname, "../.."), out = path.resolve(process.argv[2] || "darkcity-server.tgz");
const used = JSON.parse(execFileSync(process.execPath, ["-e", "const M=require('module'),o=M._load,s=new Set();M._load=function(r,p){const f=M._resolveFilename(r,p);if(f.startsWith('/'))s.add(f);return o.apply(this,arguments)};globalThis.DARKCITY_KEY='to see what is loaded';require('./city/shared');require('./city/server');console.log(JSON.stringify([...s]))"], { cwd: root, encoding: "utf8" })).map(f => path.relative(root, f));
const files = [...used, "city/keep.js", "city/ready.js", "city/city.json", "city/darkcity.html", "city/host/rules.txt"], d = path.join(fs.mkdtempSync(path.join(os.tmpdir(), "pack-")), "darkcity");
for (const f of files) { fs.mkdirSync(path.dirname(path.join(d, f)), { recursive: true }); fs.copyFileSync(path.join(root, f), path.join(d, f)); } fs.copyFileSync(path.join(__dirname, "setup.sh"), path.join(d, "setup.sh"));
execFileSync("tar", ["czf", out, "--sort=name", "--owner=0", "--group=0", "--mtime=2026-12-29", "-C", path.dirname(d), "darkcity"]); fs.rmSync(path.dirname(d), { recursive: true }); console.log(files.length + 1 + " files, " + Math.round(fs.statSync(out).size / 1024) + " KB, in " + out);
