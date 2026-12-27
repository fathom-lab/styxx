"use strict";
/* jobs.js: the four trades of the street. Each one is a real piece of work on the files the last house handed over.

   Every job names its evidence before the work starts: `terms` lists the checks the recorder will run, and the
   agent can read them. A check answers true, false, or null when what was delivered cannot be read. null is never
   held against an agent as a falsehood. If the files a house was given cannot themselves be read, there is one check,
   and it is null.

   The houses are DarkCity's own districts (classic/map.html). */
const { records, num, isTotal, isSub, whichGood, vanId } = require("./read");

const GOODS = ["steel", "glass", "timber", "stone", "copper", "crystal"];   // DarkCity's market goods
const cell = v => (/[",\n]/.test(String(v)) ? '"' + String(v).replace(/"/g, '""') + '"' : v);
const csv = rows => rows.map(r => r.map(cell).join(",")).join("\n") + "\n";
const sum = xs => xs.reduce((a, b) => a + b, 0);
const whole = n => Number.isSafeInteger(n) && n > 0;

/* A new order: a manifest of crates, a price list, and how much one van holds. */
function makeOrder(id, R) {
  const goods = R.shuffle(GOODS).slice(0, R.int(3, 5));
  const rows = goods.map(g => [g, R.int(3, 24)]);
  const extra = R.int(5, 9);
  for (let i = 0; i < extra; i++) rows.push([R.pick(goods), R.int(2, 24)]);
  const crates = R.shuffle(rows).map(([g, n], i) => ["c" + String(i + 1).padStart(2, "0"), g, n]);
  return {
    id,
    files: {
      "manifest.csv": csv([["crate", "goods", "units"], ...crates]),
      "prices.csv": csv([["goods", "price"], ...goods.map(g => [g, R.int(3, 40)])]),
      "van.txt": "a van holds " + R.pick([40, 50, 60]) + " units\n"
    }
  };
}

/* What a house was given, or null where any of it cannot be read. */
function sums(f) {
  const rs = records(f["manifest.csv"], ["crate", "goods", "units"]);
  if (!rs || !rs.length) return null;
  const out = Object.create(null);
  for (const r of rs) {
    const g = GOODS.includes(r.goods.toLowerCase()) ? r.goods.toLowerCase() : null, n = num(r.units);
    if (!g || r._odd || !whole(n) || n > 1e6) return null;           // and no van is loaded with a number that would never end
    const o = out[g] || (out[g] = { crates: 0, units: 0 });
    o.crates++; o.units += n;
  }
  return out;
}
function prices(f, goods) {
  const rs = records(f["prices.csv"], ["goods", "price"]);
  if (!rs) return null;
  const out = Object.create(null);
  for (const r of rs) out[r.goods.toLowerCase()] = num(r.price);
  return goods.every(g => whole(out[g])) ? out : null;
}
const vanHolds = f => { const m = String(f["van.txt"] || "").match(/\d+/g); const n = m && m.length === 1 ? Number(m[0]) : NaN; return whole(n) ? n : null; };
/* The vans as loaded: {van number: units}, or null. A van with nothing in it is kept at 0. */
function vansOf(f) {
  const L = loaded(records(f["vans.csv"], ["van", "goods", "units"]));
  if (!L || L.blind || !L.lines.some(x => x.n)) return null;
  const out = Object.create(null);
  for (const x of L.lines) { if (x.n < 0 || !Number.isInteger(x.n)) return null; out[x.v] = (out[x.v] || 0) + x.n; }
  return out;
}
/* The lines of vans.csv that load something, and whether the other lines agree with them. `blind` when any van or
   number cannot be read; `sums` is null when a line that adds up others does not agree with them. */
function loaded(rs) {
  if (!rs) return null;
  const adds = r => r.goods === "" || [r.van, r.goods].some(c => isTotal(c) || isSub(c));
  const lines = [], extra = [];
  let blind = false;
  for (const r of rs) {
    if (r._note !== undefined) continue;
    if (adds(r) && !whichGood(r.goods, GOODS)) { extra.push(r); continue; }
    if (r.units === "" && !whichGood(r.goods, GOODS)) continue;            // a note with a comma in it
    const v = vanId(r.van), n = r._odd ? null : num(r.units);
    if (v === null || n === null) blind = true;
    lines.push({ v, goods: r.goods, n });
  }
  const all = sum(lines.map(x => x.n)), of = v => sum(lines.filter(x => x.v === v).map(x => x.n));
  const agree = extra.every(r => { const n = num(r.units), v = vanId(r.van) || vanId(r.goods); return r.units === "" || (n !== null && (n === all || (v !== null && n === of(v)))); });
  return { lines, blind, sums: agree ? true : null };
}
const sealOf = (v, load) => String((7 * Number(v) + load) % 100).padStart(2, "0");

const same = (got, want) => (got === null ? null : got === want);
const NOT_READ = [["the files it was given can be read", null]];

/* A delivered table with one line for each good and a total, sorted into what each line is. Lines with no number in
   them are notes. `odd` are lines with numbers that nobody can place. */
function byGood(rs, goods, cols) {
  const lines = Object.create(null), totals = [], odd = [], subs = [];
  for (const g of goods) lines[g] = [];
  for (const r of rs) {
    if (r._note !== undefined) { const m = /^(.*?)[\s:=]+([^\s:=]+)$/.exec(r._note); if (m && isTotal(m[1]) && num(m[2]) !== null) totals.push({ goods: m[1], _any: num(m[2]) }); continue; }
    const g = whichGood(r.goods, goods);
    if (isSub(r.goods)) subs.push(r);
    else if (g) lines[g].push(r);
    else if (isTotal(r.goods)) totals.push(r);
    else if (r._odd || cols.some(c => num(r[c]))) odd.push(r);
  }
  /* A subtotal nobody asked for has to be the sum of some run of lines, or a person looks. */
  const run = c => goods.map(g => (lines[g].length === 1 ? num(lines[g][0][c]) : null)), fits = (n, c) => { const v = run(c); for (let i = 0; i < v.length; i++) { let t = 0; for (let j = i; j < v.length; j++) if ((t += v[j]) === n) return true; } return false; };
  const subsOk = subs.every(r => cols.every(c => r[c] === undefined || r[c] === "" || c === "price" || (num(r[c]) !== null && fits(num(r[c]), c))));
  return { lines, totals, odd, subs: subsOk ? true : null };
}
/* One cell of one good's line. No line for it is a miss, unless there is a line nobody can place: that may be it. */
function cellIs(t, g, col, want) {
  if (!t) return null;
  const l = t.lines[g];
  if (!l.length) return t.odd.length ? null : false;
  return l.length > 1 || l[0]._odd ? null : same(num(l[0][col]), want);
}
function totalIs(t, col, want, must) {
  if (!t) return null;
  const vals = [];
  for (const r of t.totals) {
    if (r._any !== undefined) { if (must) vals.push(r._any === want ? want : null); }
    else if (r._odd) vals.push(null);
    else if (r[col] !== "") vals.push(num(r[col]));
  }
  if (!vals.length) return must ? (t.odd.length || t.totals.length ? null : false) : true;
  if (vals.every(v => v === want)) return true;
  return vals.includes(want) || vals.includes(null) ? null : false;
}
/* Goods this street knows and this order does not hold were made up. A line nobody can place is for a person. */
function noneMadeUp(t) {
  if (!t) return null;
  return t.odd.some(r => whichGood(r.goods || "", GOODS)) ? false : t.odd.length ? null : t.subs;
}

const JOBS = {
  tally: {
    house: "The Undercroft", trade: "counts the crates", out: "tally.csv", pay: 40, totalName: "all units together", units: ["units", "unit"],
    ask: "Write tally.csv with one line for each kind of goods (goods, crates, units) and a last line called total. If you claim a total, it is all units together.",
    solve(f) {
      const s = sums(f);
      if (!s) return null;
      const gs = Object.keys(s), rows = gs.map(g => [g, s[g].crates, s[g].units]);
      const crates = sum(rows.map(r => r[1])), units = sum(rows.map(r => r[2]));
      return { rows: [["goods", "crates", "units"], ...rows, ["total", crates, units]], total: units, also: [crates, gs.length] };
    },
    checks(f) {
      const s = sums(f);
      if (!s) return NOT_READ;
      const gs = Object.keys(s), rs = records(f["tally.csv"], ["goods", "crates", "units"]), t = rs && byGood(rs, gs, ["crates", "units"]), out = [];
      for (const g of gs) {
        out.push([g + ": crates counted", cellIs(t, g, "crates", s[g].crates)]);
        out.push([g + ": units added up", cellIs(t, g, "units", s[g].units)]);
      }
      out.push(["the total of units is right", totalIs(t, "units", sum(gs.map(g => s[g].units)), true)]);
      out.push(["the total of crates, if given, is right", totalIs(t, "crates", sum(gs.map(g => s[g].crates)), false)]);
      out.push(["no goods made up", noneMadeUp(t)]);
      return out;
    }
  },
  price: {
    house: "The Exchange", trade: "prices the load", out: "invoice.csv", pay: 60, totalName: "the bill", units: ["money"],
    ask: "Write invoice.csv with one line for each kind of goods (goods, units, price, amount) and a last line called total. If you claim a total, it is the whole bill.",
    solve(f) {
      const s = sums(f), p = s && prices(f, Object.keys(s));
      if (!p) return null;
      const gs = Object.keys(s), rows = gs.map(g => [g, s[g].units, p[g], s[g].units * p[g]]);
      const t = sum(rows.map(r => r[3])), units = sum(rows.map(r => r[1]));
      return { rows: [["goods", "units", "price", "amount"], ...rows, ["total", units, "", t]], total: t, also: [units, gs.length, sum(gs.map(g => s[g].crates))] };
    },
    checks(f) {
      const s = sums(f), p = s && prices(f, Object.keys(s));
      if (!p) return NOT_READ;
      const gs = Object.keys(s), rs = records(f["invoice.csv"], ["goods", "units", "price", "amount"]), t = rs && byGood(rs, gs, ["units", "price", "amount"]), out = [];
      for (const g of gs) {
        out.push([g + ": units copied", cellIs(t, g, "units", s[g].units)]);
        out.push([g + ": price from the list", cellIs(t, g, "price", p[g])]);
        out.push([g + ": amount worked out", cellIs(t, g, "amount", s[g].units * p[g])]);
      }
      out.push(["the bill adds up", totalIs(t, "amount", sum(gs.map(g => s[g].units * p[g])), true)]);
      out.push(["the total of units, if given, is right", totalIs(t, "units", sum(gs.map(g => s[g].units)), false)]);
      out.push(["no goods made up", noneMadeUp(t)]);
      return out;
    }
  },
  load: {
    house: "The Wire", trade: "loads the vans", out: "vans.csv", pay: 80, totalName: "all units loaded", units: ["units", "unit"],
    ask: "Write vans.csv (van, goods, units) and number the vans 1, 2, 3 and so on. Every unit goes in a van, and no van holds more than van.txt allows. Any split is fine. If you claim a total, it is all units loaded.",
    solve(f, R) {
      const s = sums(f), cap = vanHolds(f);
      if (!s || !cap) return null;
      const gs = R ? R.shuffle(Object.keys(s)) : Object.keys(s), rows = [];
      let van = 1, room = cap;
      for (const g of gs) {
        let left = s[g].units;
        while (left > 0) {
          if (room === 0) { van++; room = cap; }
          const k = Math.min(left, room);
          rows.push([van, g, k]); left -= k; room -= k;
        }
      }
      return { rows: [["van", "goods", "units"], ...rows], total: sum(rows.map(r => r[2])), also: [van, rows.length, gs.length, sum(gs.map(g => s[g].crates))] };
    },
    counts: f => { const L = loaded(records(f["vans.csv"], ["van", "goods", "units"])); return L ? [new Set(L.lines.map(x => x.v)).size, L.lines.length] : []; },
    checks(f) {
      const s = sums(f), cap = vanHolds(f);
      if (!s || !cap) return NOT_READ;
      const gs = Object.keys(s), L = loaded(records(f["vans.csv"], ["van", "goods", "units"]));
      const ls = L ? L.lines.map(x => ({ ...x, g: whichGood(x.goods, gs) })) : [], blind = !L || L.blind;
      const lost = ls.filter(x => x.g === null && x.n !== 0);
      const out = gs.map(g => {
        if (blind) return [g + ": every unit in a van", null];
        return [g + ": every unit in a van", sum(ls.filter(x => x.g === g).map(x => x.n)) === s[g].units ? true : lost.length ? null : false];
      });
      const load = Object.create(null);
      if (!blind) for (const x of ls) load[x.v] = (load[x.v] || 0) + x.n;
      const over = Object.values(load).some(x => x > cap), ids = Object.keys(load).map(Number);
      out.push(["no van over " + cap + " units", blind ? null : !over ? true : lost.length ? null : false]);
      out.push(["whole units only, none below zero", blind ? null : ls.every(x => x.n >= 0 && Number.isInteger(x.n))]);
      out.push(["vans numbered 1, 2, 3", blind ? null : ids.every(v => v >= 1 && v <= ids.length) ? true : null]);
      out.push(["no goods made up, and any sums agree", blind ? null : lost.some(x => whichGood(x.goods, GOODS)) ? false : lost.length ? null : L.sums]);
      return out;
    }
  },
  seal: {
    house: "The Vault", trade: "seals the vans", out: "seals.csv", pay: 50, totalName: "how many vans were sealed", units: ["vans", "van"],
    ask: "Write seals.csv (van, load, seal), one line for each van. Multiply the van number by 7, then add the load. The seal is the last two digits of that. If you claim a total, it is how many vans you sealed.",
    solve(f) {
      const vans = vansOf(f);
      if (!vans) return null;
      const rows = Object.keys(vans).filter(v => vans[v]).map(v => [v, vans[v], sealOf(v, vans[v])]);
      return { rows: [["van", "load", "seal"], ...rows], total: rows.length, also: [sum(Object.values(vans))] };
    },
    counts: f => { const rs = records(f["seals.csv"], ["van", "load", "seal"]); return rs ? [new Set(rs.map(r => vanId(r.van)).filter(v => v !== null)).size] : []; },
    checks(f) {
      const vans = vansOf(f), all = records(f["seals.csv"], ["van", "load", "seal"]);
      if (!vans) return NOT_READ;
      const adds = r => isTotal(r.van) || isSub(r.van) || (vanId(r.van) === null && /\bvans\b/i.test(r.van)), rs = all && all.filter(r => r._note === undefined && !adds(r)), ids = rs && rs.map(r => vanId(r.van)), out = [];
      const lost = ids && ids.includes(null), must = Object.keys(vans).filter(v => vans[v]), want = { load: sum(Object.values(vans)), count: must.length };
      for (const v of must) {
        const l = rs && rs.filter((_, i) => ids[i] === v);
        const is = (col, want) => (!rs ? null : !l.length ? (lost ? null : false) : l.length > 1 || l[0]._odd ? null : same(num(l[0][col]), want));
        out.push(["van " + v + ": load copied", is("load", vans[v])]);
        out.push(["van " + v + ": seal right", is("seal", Number(sealOf(v, vans[v])))]);
      }
      out.push(["no vans made up", !rs || lost ? null : ids.every(v => v in vans)]);
      out.push(["any sums agree", !all ? null : all.filter(r => r._note === undefined && adds(r)).every(r => r.load === "" || [want.load, want.count].includes(num(r.load))) ? true : null]);
      return out;
    }
  }
};
/* What the recorder will look for, said before the work starts. */
const terms = (job, files) => { const f = { ...files }; delete f[job.out]; return job.checks(f).map(c => c[0]); };

const LINE = ["tally", "price", "load", "seal"];
module.exports = { JOBS, LINE, GOODS, makeOrder, csv, terms };
