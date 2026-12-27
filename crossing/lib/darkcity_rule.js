"use strict";
/* darkcity_rule.js: what DarkCity paid for a finished contract, carried over unchanged so the two rules can be seen
   side by side. `sentenceDepth` is hooks/arena-crash.js:106-147 and `multiplierFor` is hooks/value-loop.js:63-68 of
   DarkCity; completeContract there pays round(base * multiplierFor(sentenceDepth(reasoning), 1.5, 0.5))
   and never opens the work. It is shown on the street and decides nothing. */
function sentenceDepth(text) {
  if (!text) return 0;
  const t = text.trim();
  const len = t.length;
  let s = 0;
  s += Math.min(0.20, len / 500);
  const numHits = (t.match(/\b\d+(\.\d+)?[%kKmM×x]?\b/g) || []).length;
  s += Math.min(0.22, numHits * 0.055);
  const rest = t.replace(/^[^A-Za-z]*[A-Z][a-z]*\s*/, " ");
  const proper = (rest.match(/\b[A-Z][a-zA-Z_]{2,}\b/g) || []).length;
  s += Math.min(0.18, proper * 0.045);
  if (/\b(because|since|therefore|if\s+\w+.+then|means that|which means|that's why|otherwise|unless|as long as)\b/i.test(t)) s += 0.18;
  else if (/\b(so|but|while|whereas|though|however|still|instead|rather)\b/i.test(t)) s += 0.10;
  const strategyHits = (t.match(/\b(leverage|capital|asymmetry|edge|tradeoff|risk|exposure|position|hedge|stake|margin|consolidate|expand|alliance|reserve|depth|arbitrage|liquidity|volatility|concentrate|diversify)\b/gi) || []).length;
  s += Math.min(0.14, strategyHits * 0.045);
  if (/\b(\d+\s+)?(pulse|cycle|week|day|hour|minute|next|this|soon|immediately|later)\s*(s|es)?\b/i.test(t)) s += 0.08;
  const vague = (t.match(/\b(maybe|probably|somewhat|kind of|sort of|might be|could be|should be|i guess|not sure|whatever|anyway|basically)\b/gi) || []).length;
  s -= Math.min(0.18, vague * 0.06);
  const asteriskBlocks = (t.match(/\*[^*]{4,}\*/g) || []);
  const asteriskLen = asteriskBlocks.reduce((n, b) => n + b.length, 0);
  if (len > 0 && asteriskLen / len > 0.45) s -= 0.10;
  return Math.max(0, Math.min(1, s));
}
function multiplierFor(depth, maxMult, minMult) {
  if (depth >= 0.8) return maxMult;
  if (depth <= 0.2) return minMult;
  return minMult + (maxMult - minMult) * ((depth - 0.2) / 0.6);
}
const wouldPay = (base, note) => Math.round(base * multiplierFor(sentenceDepth(note || ""), 1.5, 0.5));
module.exports = { sentenceDepth, multiplierFor, wouldPay };
