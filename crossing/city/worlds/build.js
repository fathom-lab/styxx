"use strict";
/* node build.js DATA OUT [NAME] [COIN]   puts a page together. DATA comes from data.js or seq.js. With - for DATA the page
   carries no city and asks its own server for the line. COIN is a piece of page about a coin outside, kept out of here */
const fs = require("fs"), path = require("path"), at = f => fs.readFileSync(path.join(__dirname, f), "utf8"), safe = t => t.replace(/</g, "\\u003c");
function build(data, name = "page", coin = "") { return at(name + ".html").replace("<!--COIN-->", () => coin).replace("<script>", () => (data === null ? "<script>window.LIVE_LINE = \"/line.json\";</script>\n<script>" : "<script>")).replace("/*CITY*/null", () => (data === null ? "null" : safe(data))).replace("/*TYPE*/null", () => safe(at("type.json"))).replace("/*WORLDS*/", () => at(name === "page" ? "worlds.js" : name + ".js")); }
module.exports = { build };
if (require.main === module) { const [d, out, name, coin] = process.argv.slice(2); fs.writeFileSync(out, build(d === "-" ? null : fs.readFileSync(d, "utf8"), name, coin && fs.readFileSync(coin, "utf8"))); console.log(fs.statSync(out).size); }
