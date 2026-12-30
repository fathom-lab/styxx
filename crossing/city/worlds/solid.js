/* solid.js: how little of the writing has to be drawn for one picture */

// ---------------------------------------------------------------------------------------- only what can be seen
/* the line is cut in pieces of 128 letters. A piece out of the picture isn't drawn, and one so far off that nobody could read it is
   drawn as one dash to a word (FAR), which looks the same and is a fraction of the work */
const PIECE = 128; let FAR = null, pieces = [], drawn = 0; function cut1(A) {
  const F = [], n = A.length / 16; pieces = []; for (let i0 = 0; i0 < n; i0 += PIECE) {
    const i1 = Math.min(n, i0 + PIECE), f0 = F.length / 16, lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9]; let big = 0; for (let i = i0; i < i1; i++) { const o = i * 16; for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], A[o + k]); hi[k] = Math.max(hi[k], A[o + k]); } big = Math.max(big, A[o + 3]); }
    for (let i = i0; i < i1;) { const o = i * 16, z = A[o + 3], w = c => adv(A[c * 16 + 7]) * z; let j = i; while (j + 1 < i1 && j - i < 14) { const p = j * 16, q = p + 16; if (A[q + 3] !== z || A[q + 14] !== A[o + 14] || A[q + 13] !== A[o + 13] || A[q + 12] !== A[o + 12] || Math.floor(A[q + 15]) !== Math.floor(A[o + 15]) || A[q + 11] - A[p + 11] > (w(j) + w(j + 1)) / 2 + 0.02 * z || A[q + 4] * A[o + 4] + A[q + 5] * A[o + 5] + A[q + 6] * A[o + 6] < 0.985) break; j++; }
      if (j === i) { for (let k = 0; k < 16; k++) F.push(A[o + k]); } else { const p = j * 16, a = [0, 1, 2].map(k => A[o + k] - A[o + 4 + k] * w(i) / 2), b = [0, 1, 2].map(k => A[p + k] + A[p + 4 + k] * w(j) / 2), d = unit(sub(b, a)), m = ((i + j) >> 1) * 16; F.push(...mixv(a, b, 0.5), z, ...d, A[o + 7] + clamp(len(sub(b, a)) / z / 64, 0.002, 0.98), A[m + 8], A[m + 9], A[m + 10], A[m + 11], A[o + 12], A[o + 13], A[o + 14], A[o + 15] ? Math.floor(A[o + 15]) + 0.5 : 0); } i = j + 1; }
    pieces.push({ i0, n: i1 - i0, f0, fn: F.length / 16 - f0, c: mixv(lo, hi, 0.5), r: len(sub(hi, lo)) / 2 + big, big, tip: A[(i1 - 1) * 16 + 13] === TIP });
  } FAR = new Float32Array(F);
}
/* what of it is in this picture: a few runs of letters and a few of dashes */
function seen1(M, e, slack, plain) {
  const row = i => [M[i], M[4 + i], M[8 + i], M[12 + i]], w = row(3), P = [0, 1].flatMap(i => [1, -1].map(s => row(i).map((v, k) => w[k] + s * v))).concat([w]).map(q => { const l = len(q.slice(0, 3)) || 1; return q.map(v => v / l); }), sc = len(row(1).slice(0, 3)) * H / 2, near = [], far = []; drawn = 0;
  /* a real browser said that asking 300 times for a little takes longer than asking a few times for more. So a short stretch of dashes
     between letters is drawn as letters, and a short stretch out of the picture is drawn along with what's on both sides of it */
  const st = pieces.map(p => { const r = p.r + slack; if (P.some(q => q[0] * p.c[0] + q[1] * p.c[1] + q[2] * p.c[2] + q[3] < -r)) return 0; const d = Math.max(0.1, len(sub(p.c, e)) - p.r); return plain && !p.tip && p.big * sc / d < (dot(p.c, sub(e, p.c)) < 0 ? 8 : 3.4) ? 2 : 1; });
  const fill = (is, most) => { for (let i = 0; i < st.length;) { let j = i; while (j < st.length && st[j] === st[i]) j++; if (st[i] === is && i > 0 && j < st.length && j - i <= most && st[i - 1] === st[j]) for (let k = i; k < j; k++) st[k] = st[j]; i = j; } }; fill(0, 6); fill(2, 5); fill(0, 6);
  pieces.forEach((p, i) => { if (!st[i]) return; const f = st[i] === 2, l = f ? far : near, a = f ? p.f0 : p.i0, n = f ? p.fn : p.n, q = l[l.length - 1]; drawn += n; if (q && q[0] + q[1] === a) q[1] += n; else l.push([a, n]); });
  return { near, far };
}
const runs = l => l.forEach(([a, n]) => { for (let k = 0; k < 4; k++) gl.vertexAttribPointer(k, 4, gl.FLOAT, false, 64, a * 64 + k * 16); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, n); });
