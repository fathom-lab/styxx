"use strict";
/* data.js: everything the page knows, taken from the recorded ledgers by the same code the first page used. */
const { gather, world } = require("../page/build");
module.exports = () => { const d = gather(); d.bare = world("bare").filter(e => e.k === "answer").map(e => ({ life: e.life, n: e.n, right: e.right.length, held: e.held, broke: e.broke })); return d; };
