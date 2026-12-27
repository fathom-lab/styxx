"use strict";
/* cam.js: where the reader stands. */
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]], cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]], unit = a => { const l = Math.hypot(...a) || 1; return a.map(v => v / l); }, dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
/* the eye goes round `look` at `far`, turned by `az` and raised by `el`; `shift` moves the picture on the screen */
function camera(look, far, az, el, fov, aspect, shift) {
  const eye = [look[0] + far * Math.cos(el) * Math.sin(az), look[1] + far * Math.sin(el), look[2] + far * Math.cos(el) * Math.cos(az)], z = unit(sub(eye, look)), x = unit(cross([0, 1, 0], z)), y = cross(z, x), f = 1 / Math.tan(fov / 2), n = 0.05, r = 40, a = (r + n) / (n - r), b = 2 * r * n / (n - r), s = shift || [0, 0];
  // clip = [ (f/aspect) X - sx Z , f Y - sy Z , aZ + b , -Z ] with X Y Z in the eye's frame
  const fx = f / aspect, R = [[x[0], x[1], x[2], -dot(x, eye)], [y[0], y[1], y[2], -dot(y, eye)], [z[0], z[1], z[2], -dot(z, eye)]], vp = new Float32Array(16);
  for (let i = 0; i < 4; i++) { const X = R[0][i], Y = R[1][i], Z = R[2][i]; vp[i * 4] = fx * X - s[0] * Z; vp[i * 4 + 1] = f * Y - s[1] * Z; vp[i * 4 + 2] = a * Z + (i === 3 ? b : 0); vp[i * 4 + 3] = -Z; }
  return { eye, vp, inv: invert(vp), right: x, up: y, back: z, project(p) { const q = [0, 1, 2, 3].map(k => vp[k] * p[0] + vp[4 + k] * p[1] + vp[8 + k] * p[2] + vp[12 + k]); return { x: q[0] / q[3] * 0.5 + 0.5, y: 0.5 - q[1] / q[3] * 0.5, d: q[3] }; } };
}
function invert(m) { const a = Array.from({ length: 4 }, (_, r) => [m[r], m[4 + r], m[8 + r], m[12 + r], r === 0 ? 1 : 0, r === 1 ? 1 : 0, r === 2 ? 1 : 0, r === 3 ? 1 : 0]); for (let c = 0; c < 4; c++) { let p = c; for (let r = c + 1; r < 4; r++) if (Math.abs(a[r][c]) > Math.abs(a[p][c])) p = r; [a[c], a[p]] = [a[p], a[c]]; const d = a[c][c]; for (let k = 0; k < 8; k++) a[c][k] /= d; for (let r = 0; r < 4; r++) if (r !== c) { const f = a[r][c]; for (let k = 0; k < 8; k++) a[r][k] -= f * a[c][k]; } } const o = new Float32Array(16); for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) o[c * 4 + r] = a[r][4 + c]; return o; }
module.exports = { camera, unit };
