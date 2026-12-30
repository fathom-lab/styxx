"use strict";
/* node build.js DATA OUT [NAME] [COIN] [MINDS]   puts a page together. DATA comes from data.js or seq.js. With - for DATA the page
   carries no city and asks its own server for the line. COIN is a piece of page about a coin outside, kept out of here. MINDS comes from minds.py */
const fs = require("fs"), path = require("path"), at = f => fs.readFileSync(path.join(__dirname, f), "utf8"), safe = t => t.replace(/</g, "\\u003c");
const carry = minds => "<script type=\"application/json\" id=\"minds\">" + safe(minds) + "</script>";
function build(data, name = "page", coin = "", minds = "") { return at(name + ".html").replace("<!--MINDS-->", m => (minds ? carry(minds) : data === null ? m : "")).replace("<!--COIN-->", () => coin).replace("<script>", () => (data === null ? "<script>window.LIVE_LINE = \"/line.json\";</script>\n<script>" : "<script>")).replace("/*CITY*/null", () => (data === null ? "null" : safe(data))).replace("/*TYPE*/null", () => safe(at("type.json"))).replace("/*WORLDS*/", () => at(name === "page" ? "worlds.js" : name + ".js")).replace("/*MINDS*/", () => (name === "line" ? at("minds.js") : "")); }
module.exports = { build, carry };
if (require.main === module) { const [d, out, name, coin, minds] = process.argv.slice(2); fs.writeFileSync(out, build(d === "-" ? null : fs.readFileSync(d, "utf8"), name, coin && coin !== "-" && fs.readFileSync(coin, "utf8"), minds && fs.readFileSync(minds, "utf8"))); console.log(fs.statSync(out).size); }
