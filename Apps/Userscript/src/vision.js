// Sub-pixel work on the real pixels. Mirrors vision.py (refine_nose,
// _refine_center_grad) and aimline.py.
const px = (f, x, y, c) => f.data[(Math.max(0, Math.min(f.h - 1, y)) * f.w + Math.max(0, Math.min(f.w - 1, x))) * 4 + c];
function samp(f, x, y, o) { // bilinear r, g, b into o
  const xi = Math.floor(x), yi = Math.floor(y), a = x - xi, b = y - yi;
  if (xi >= 0 && yi >= 0 && xi < f.w - 1 && yi < f.h - 1) {
    const p = (yi * f.w + xi) * 4, q = p + f.w * 4, d = f.data, A = (1 - a) * (1 - b), B = a * (1 - b), C = (1 - a) * b, D = a * b;
    for (let c = 0; c < 3; c++) o[c] = A * d[p + c] + B * d[p + 4 + c] + C * d[q + c] + D * d[q + 4 + c];
  } else for (let c = 0; c < 3; c++) o[c] = (1 - a) * (1 - b) * px(f, xi, yi, c) + a * (1 - b) * px(f, xi + 1, yi, c) + (1 - a) * b * px(f, xi, yi + 1, c) + a * b * px(f, xi + 1, yi + 1, c);
  return o;
}
const pct = (a, q) => { a = Float64Array.from(a).sort(); const i = (a.length - 1) * q, l = Math.floor(i); return a[l] + (a[Math.min(a.length - 1, l + 1)] - a[l]) * (i - l); };

function circleFit(P) { // least squares; [cx, cy, r]
  let n = 0, sx = 0, sy = 0, xx = 0, yy = 0, xy = 0, xz = 0, yz = 0, zz = 0;
  const mx = P.reduce((a, p) => a + p[0], 0) / P.length, my = P.reduce((a, p) => a + p[1], 0) / P.length;
  for (const p of P) { const x = p[0] - mx, y = p[1] - my, z = x * x + y * y; n++; sx += x; sy += y; xx += x * x; yy += y * y; xy += x * y; xz += x * z; yz += y * z; zz += z; }
  const d = xx * yy - xy * xy, a = (xz * yy - yz * xy) / (2 * d), b = (yz * xx - xz * xy) / (2 * d); // sx = sy = 0
  return [a + mx, b + my, Math.sqrt(zz / n + a * a + b * b)];
}
// outline of a ball from colour-gradient peaks along rays
// Ball size over all balls, in px, or null: where the colour is halfway between
// ball and cloth. (A circle fit settles on the steepest shading, a little inside.)
function edgeRadius(f, C, R) {
  if (!C.length || R < 3.5) return null;
  const M = 48, K = []; for (let i = 0; i < 37; i++) K.push(0.72 + 0.02 * i);
  const far = K.findIndex((k) => k > 1.3), a = K.findIndex((k) => k > 0.78), b = K.findIndex((k) => k >= 0.92), v = [0, 0, 0], per = [], end = K[36] * R;
  for (const c of C) {
    const got = [];
    for (let m = 0; m < M; m++) {
      const t = (2 * Math.PI * m) / M, x = Math.cos(t), y = Math.sin(t), P = [[], [], []];
      if (C.some((o) => o !== c && len([c[0] + x * end, c[1] + y * end], o) <= 1.5 * R)) continue; // runs towards another ball
      for (const k of K) { samp(f, c[0] + x * k * R, c[1] + y * k * R, v); for (let q = 0; q < 3; q++) P[q].push(v[q]); }
      const bed = P.map((q) => median(q.slice(far)));
      if (P.some((q, i) => q.slice(far).some((z) => Math.abs(z - bed[i]) >= 22))) continue;
      const d = K.map((_, i) => Math.max(...P.map((q, j) => Math.abs(q[i] - bed[j])))), top = median(d.slice(a, b));
      if (top <= 30) continue;
      let j = 36; while (j >= 0 && d[j] < 0.5 * top) j--;
      if (j >= 0 && j < 36) got.push(K[j] + ((d[j] - 0.5 * top) / Math.max(1e-6, d[j] - d[j + 1])) * 0.02);
    }
    if (got.length >= 10) per.push(median(got));
  }
  const e = per.length ? median(per) : 0;
  return e > 0.95 && e < 1.13 ? e * R : null; // else a ring is drawn round the balls, or there's no clear edge
}
function refineBall(f, c, R) {
  const N = 64, P = [], pk = [], v = [0, 0, 0], w = [0, 0, 0], n = Math.floor((0.6 * R) / 0.25);
  for (let k = 0; k < N; k++) {
    const a = (2 * Math.PI * k) / N, dx = Math.cos(a), dy = Math.sin(a), g = [];
    for (let i = 0; i <= n; i++) { const r = 0.7 * R + i * 0.25; samp(f, c[0] + dx * (r + 0.75), c[1] + dy * (r + 0.75), v); samp(f, c[0] + dx * (r - 0.75), c[1] + dy * (r - 0.75), w); g.push(hyp(v[0] - w[0], v[1] - w[1], v[2] - w[2])); }
    let j = 0; for (let i = 1; i < g.length; i++) if (g[i] > g[j]) j = i;
    if (j > 0 && j < g.length - 1) { const den = g[j - 1] - 2 * g[j] + g[j + 1], r = 0.7 * R + (j + (den < -1e-9 ? Math.max(-0.5, Math.min(0.5, (0.5 * (g[j - 1] - g[j + 1])) / den)) : 0)) * 0.25; P.push([c[0] + dx * r, c[1] + dy * r, g[j]]); }
    pk.push(g[j]);
  }
  const thr = Math.max(14, 0.35 * median(pk));
  let S = P.filter((p) => p[2] > thr);
  if (S.length < 0.55 * N) return null;
  const all = S; let q, rms;
  for (let it = 0; it < 4; it++) {
    q = circleFit(S);
    const e = all.map((p) => Math.abs(hyp(p[0] - q[0], p[1] - q[1]) - q[2])), t = Math.max(0.8, 2.5 * 1.4826 * median(S.map((p) => Math.abs(hyp(p[0] - q[0], p[1] - q[1]) - q[2]))));
    S = all.filter((_, i) => e[i] < t);
    if (S.length < 0.45 * N) return null;
    rms = Math.sqrt(S.reduce((a, p) => a + (hyp(p[0] - q[0], p[1] - q[1]) - q[2]) ** 2, 0) / S.length);
  }
  return hyp(q[0] - c[0], q[1] - c[1]) > 0.4 * R || !(q[2] > 0.85 * R && q[2] < 1.15 * R) || rms > Math.max(1, 0.07 * R) ? null : { c: [q[0], q[1]], r: q[2], rms };
}

function solve3(m, v) { // m symmetric: [aa, ab, ac, bb, bc, cc]
  const [a, b, c, d, e, f] = m, A = d * f - e * e, B = c * e - b * f, C = b * e - c * d, k = 1 / (a * A + b * B + c * C);
  return [k * (A * v[0] + B * v[1] + C * v[2]), k * (B * v[0] + (a * f - c * c) * v[1] + (b * c - a * e) * v[2]), k * (C * v[0] + (b * c - a * e) * v[1] + (a * d - b * b) * v[2])];
}
// Exact ball centres, now that the ball size is known: slide a circle of that size until it lies on the outline. The
// first steps go by colour more than brightness, because a ball's shaded side can be as dark as its shadow and a ring
// drawn round it brighter than either; the last one goes by brightness, which is sharper.
function placeBalls(f, from, R) {
  if (R < 3.5) return from;
  const M = 64, N = 33, K = [], U = [], h = Math.max(1, Math.round(0.7 / (0.025 * R))), px3 = [0, 0, 0], v = new Float64Array(N * 4), s = new Float64Array(N), g = new Float64Array(N);
  for (let i = 0; i < N; i++) K.push(0.6 + 0.025 * i);
  for (let m = 0; m < M; m++) { const a = ((m + 0.5) * 2 * Math.PI) / M; U.push([Math.cos(a), Math.sin(a)]); }
  return from.map((c0) => {
    let c = c0;
    const near = from.filter((o) => { const l = len(o, c0); return l > 0.5 * R && l < 2.35 * R; }).map((o) => [(o[0] - c0[0]) / len(o, c0), (o[1] - c0[1]) / len(o, c0)]);
    const free = U.map((u) => near.every((d) => u[0] * d[0] + u[1] * d[1] <= 0.93)); // no reading towards a ball that touches this one
    for (const [reach, colour] of [[0.14, true], [0.08, true], [0.05, true], [0.04, false]]) {
      const off = [], top = [];
      for (let m = 0; m < M; m++) {
        for (let i = 0; i < N; i++) {
          samp(f, c[0] + U[m][0] * K[i] * R, c[1] + U[m][1] * K[i] * R, px3);
          if (colour) { const a = 60 * Math.log(px3[0] + 16), b = 60 * Math.log(px3[1] + 16), d = 60 * Math.log(px3[2] + 16), e = (a + b + d) / 3; v[4 * i] = a - e; v[4 * i + 1] = b - e; v[4 * i + 2] = d - e; v[4 * i + 3] = 0.3 * e; }
          else { v[4 * i] = px3[0]; v[4 * i + 1] = px3[1]; v[4 * i + 2] = px3[2]; v[4 * i + 3] = 0; }
        }
        let j = 0;
        for (let i = 0; i < N; i++) {
          g[i] = i < h || i >= N - h ? 0 : Math.abs(v[4 * (i + h)] - v[4 * (i - h)]) + Math.abs(v[4 * (i + h) + 1] - v[4 * (i - h) + 1]) + Math.abs(v[4 * (i + h) + 2] - v[4 * (i - h) + 2]) + Math.abs(v[4 * (i + h) + 3] - v[4 * (i - h) + 3]);
          s[i] = g[i] * Math.exp(-0.5 * ((K[i] - 1) / reach) ** 2); if (s[i] > s[j]) j = i;
        }
        j = Math.max(1, Math.min(N - 2, j));
        off.push((K[j] + 0.025 * Math.max(-1, Math.min(1, (0.5 * (s[j - 1] - s[j + 1])) / Math.min(-1e-6, s[j - 1] - 2 * s[j] + s[j + 1]))) - 1) * R); top.push(g[j]);
      }
      const usual = Math.max(30, median(top)), w = top.map((t, m) => (t > 18 && free[m] ? Math.min(1, t / usual) : 0)), use = w.map((q, m) => (q > 0.3 ? m : -1)).filter((m) => m >= 0);
      if (use.length < 20) continue;
      let k = w, z;
      for (let it = 0; it < 5; it++) {
        const S = [0.3, 0, 0, 0.3, 0, M * (0.15 / (0.03 * R)) ** 2], y = [0, 0, 0];
        for (let m = 0; m < M; m++) { const q = k[m] * k[m], [a, b] = U[m]; S[0] += q * a * a; S[1] += q * a * b; S[2] += q * a; S[3] += q * b * b; S[4] += q * b; S[5] += q; y[0] += q * a * off[m]; y[1] += q * b * off[m]; y[2] += q * off[m]; }
        z = solve3(S, y);
        const e = off.map((o, m) => Math.abs(o - z[0] * U[m][0] - z[1] * U[m][1] - z[2])), t = 1.3 * Math.max(0.1, 1.4826 * median(use.map((m) => e[m])));
        k = w.map((q, m) => q / Math.max(1, e[m] / t) ** 1.5);
      }
      const to = [c[0] + z[0], c[1] + z[1]]; if (len(to, c0) <= 0.4 * R) c = to;
    }
    return c;
  });
}

const wfit = (t, x, w) => { let s = 0, a = 0, b = 0, c = 0, d = 0; for (let i = 0; i < t.length; i++) { const q = w[i] * w[i]; s += q; a += q * t[i]; b += q * x[i]; c += q * t[i] * t[i]; d += q * t[i] * x[i]; } const e = s * c - a * a; return [(s * d - a * b) / e, (c * b - a * d) / e]; };

// slide each cushion line onto the strongest edge right next to it
const pctl = (v, p) => { const a = [...v].sort((x, y) => x - y), t = (a.length - 1) * p, i = Math.floor(t); return a[i] + (a[Math.min(i + 1, a.length - 1)] - a[i]) * (t - i); };
const meet = (p, a, q, b) => { const e = a[0] * b[1] - a[1] * b[0], t = ((q[0] - p[0]) * b[1] - (q[1] - p[1]) * b[0]) / e; return [p[0] + t * a[0], p[1] + t * a[1]]; };
const TL = Array.from({ length: 28 }, (_, k) => (k < 14 ? 0.12 + (0.3 * k) / 13 : 0.58 + (0.3 * (k - 14)) / 13)), TS = Array.from({ length: 24 }, (_, k) => 0.2 + (0.6 * k) / 23);
function outward(a, b, mid) { const l = len(a, b), u = [(b[0] - a[0]) / l, (b[1] - a[1]) / l], n = [-u[1], u[0]]; return [u, (mid[0] - a[0]) * n[0] + (mid[1] - a[1]) * n[1] > 0 ? [-n[0], -n[1]] : n]; }
// how strong an edge runs along the line a-b, at m offsets from o0 in half pixels
function railEdges(f, a, b, n, long, o0, m) {
  const M = m - 3, p = new Float32Array(m * 3), v = [0, 0, 0], G = (long ? TL : TS).map((t) => {
    const g = new Float32Array(M);
    for (let k = 0; k < m; k++) { const o = o0 + k * 0.5; samp(f, a[0] + (b[0] - a[0]) * t + n[0] * o, a[1] + (b[1] - a[1]) * t + n[1] * o, v); p[3 * k] = v[0]; p[3 * k + 1] = v[1]; p[3 * k + 2] = v[2]; }
    for (let k = 0; k < M; k++) g[k] = Math.hypot(p[3 * k + 9] - p[3 * k], p[3 * k + 10] - p[3 * k + 1], p[3 * k + 11] - p[3 * k + 2]);
    return g;
  });
  return Array.from({ length: M }, (_, k) => median(G.map((g) => g[k])));
}
const ratio2 = (a, w) => Math.exp(-0.5 * ((a - 2) / w) ** 2);
// Of the edges near each side of a rectangle, the four best supported together, with a little extra for a 2:1 table.
function twoToOne(r) {
  const at = (q, n) => q.top.map(([, p]) => p[0] * n[0] + p[1] * n[1]), n0 = [-r[0].u[1], r[0].u[0]], n1 = [-r[1].u[1], r[1].u[0]], P = [at(r[0], n0), at(r[1], n1), at(r[2], n0), at(r[3], n1)]; let best = -1, pick = null;
  P[0].forEach((a, i) => P[2].forEach((c, k) => P[1].forEach((b, j) => P[3].forEach((d, m) => {
    const v = r[0].top[i][0] + r[2].top[k][0] + r[1].top[j][0] + r[3].top[m][0] + 0.3 * ratio2(Math.abs(b - d) / Math.max(1, Math.abs(a - c)), 0.025); if (v > best) { best = v; pick = [i, j, k, m]; }
  }))));
  return [best, pick.map((x, i) => ({ p: r[i].top[x][1], u: r[i].u }))];
}
const corners = (l) => l.map((q, i) => { const p = l[(i + 3) % 4]; return meet(p.p, p.u, q.p, q.u); });
const centre = (q) => [0, 1].map((k) => q.reduce((a, p) => a + p[k], 0) / 4);
// Cushion lines must rest on a visible edge, and a table seen straight on is a rectangle. Returns [quad, is a rectangle].
function settleQuad(f, quad, R) {
  const mid = centre(quad), far = Math.max(1.6 * R, 0.024 * len(quad[0], quad[1])), o0 = -far - 0.75, m = Math.ceil((far + 0.76 - o0) / 0.5), at = Array.from({ length: m - 3 }, (_, k) => o0 + k * 0.5 + 0.75);
  const side = (i, d) => {
    let a = quad[i], b = quad[(i + 1) % 4]; const l = len(a, b);
    if (d) { const c = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]; a = [c[0] - (d[0] * l) / 2, c[1] - (d[1] * l) / 2]; b = [c[0] + (d[0] * l) / 2, c[1] + (d[1] * l) / 2]; }
    const [u, n] = outward(a, b, mid), e = railEdges(f, a, b, n, i % 2 === 0, o0, m), c = 2 + 0.1 * Math.max(...e) + 1.5 * pctl(e, 0.3), pt = (k) => [a[0] + n[0] * at[k], a[1] + n[1] * at[k]];
    const s = e.map((q, j) => (q / (q + c)) * Math.exp(-0.5 * (at[j] / (0.75 * far)) ** 2)), k = s.indexOf(Math.max(...s)), top = [k];
    for (let j = 1; j < s.length - 1; j++) if (j !== k && s[j] >= s[j - 1] && s[j] > s[j + 1] && s[j] > 0.15) top.push(j);
    return { p: pt(k), u, s: s[k], top: top.sort((x, y) => s[y] - s[x]).slice(0, 6).map((j) => [s[j], pt(j)]) };
  };
  let best = [0, 1, 2, 3].map((i) => side(i)), flat = false, score = best.reduce((a, q) => a + q.s, 0); const ang = best.map((q) => Math.atan2(q.u[1], q.u[0])), H = Math.PI / 2;
  const sg = Math.sin(ang[1] - ang[0]) > 0 ? 1 : -1; let t = ang.map((a, i) => a - sg * i * H); t = t.map((x) => t[0] + wrap(x - t[0]));
  if (Math.max(...t) - Math.min(...t) < 8 / DEG) {
    const md = median(t), sq = Math.round(md / H) * H;
    const near = Math.abs(md - sq) < 2.5 / DEG;
    for (const [j, x] of [...(near ? [sq] : []), ...t].entries()) {
      const [v, pick] = twoToOne([0, 1, 2, 3].map((i) => side(i, [Math.cos(x + sg * i * H), Math.sin(x + sg * i * H)])));
      if (v + (flat ? 0 : 0.25) > score) { best = pick; flat = true; score = v + (near && j === 0 ? 0.1 : 0); } // a turned table has to be clearly better
    }
  }
  const out = corners(best);
  if (!out.every((p) => Number.isFinite(p[0]) && Number.isFinite(p[1]))) return [quad, false];
  return [flat ? noses(f, quad, out) : out, flat];
}
// Cushions are the same width all round. Where a nose edge and a back edge show up the same distance apart on all four sides, the inner one is the nose, however faint.
function noses(f, quad, rect) {
  const L = len(rect[0], rect[1]), far = 0.024 * L + 1, wide = 0.036 * L, o0 = -far - 0.75, n = Math.ceil((far + wide + 3 - o0) / 0.5), at = Array.from({ length: n - 3 }, (_, k) => o0 + k * 0.5 + 0.75), m = at.filter((x) => x <= far).length, c = centre(quad), S = [];
  for (let i = 0; i < 4; i++) {
    let a = rect[i], b = rect[(i + 1) % 4]; const [u, w] = outward(a, b, c), q = quad[i], r = quad[(i + 1) % 4], k = ((q[0] + r[0]) / 2 - a[0]) * w[0] + ((q[1] + r[1]) / 2 - a[1]) * w[1];
    a = [a[0] + w[0] * k, a[1] + w[1] * k]; b = [b[0] + w[0] * k, b[1] + w[1] * k];
    let e = railEdges(f, a, b, w, i % 2 === 0, o0, n); const z = 1.5 + 1.5 * pctl(e, 0.4); e = e.map((x) => x / (x + z));
    S.push({ a, u, w, I: e.slice(0, m).map((x, j) => x * Math.exp(-0.5 * (at[j] / (0.75 * far)) ** 2)), O: e.map((_, j) => Math.max(...e.slice(Math.max(0, j - 2), j + 3))) });
  }
  let top = -1, V = null, P = null;
  for (let k = Math.floor(0.026 * L); k < Math.floor(2 * wide); k++) {
    const v = [], p = [];
    for (const { I, O } of S) { let g = -1, x = 0; for (let j = 0; j < m; j++) { const q = I[j] * O[j + k]; if (q > g) { g = q; x = j; } } v.push(Math.sqrt(g)); p.push(x); }
    const t = v[0] + v[1] + v[2] + v[3]; if (t > top) { top = t; V = v; P = p; }
  }
  if (!V) return rect;
  const out = corners(S.map(({ a, u, w }, i) => ({ p: [a[0] + w[0] * at[P[i]], a[1] + w[1] * at[P[i]]], u }))), two = (q) => ratio2(len(q[0], q[1]) / len(q[1], q[2]), 0.025);
  return Math.min(...V) > 0.6 && top + 0.4 * (two(out) - two(rect)) > 3.4 ? out : rect; // surer when it makes the table 2:1
}
// Colours on and just beside the four cushion lines, to notice the table moving.
function railLook(f, q) {
  const o = [];
  for (let i = 0; i < 4; i++) {
    const a = q[i], b = q[(i + 1) % 4], l = len(a, b), n = [(a[1] - b[1]) / l, (b[0] - a[0]) / l];
    for (let d = -3; d <= 3; d++) { const r = []; for (let k = 0; k < 24; k++) { const t = 0.08 + (0.84 * k) / 23, x = Math.max(0, Math.min(f.w - 1, Math.round(a[0] + (b[0] - a[0]) * t + n[0] * d))), y = Math.max(0, Math.min(f.h - 1, Math.round(a[1] + (b[1] - a[1]) * t + n[1] * d))), p = (y * f.w + x) * 4; r.push(f.data[p], f.data[p + 1], f.data[p + 2]); } o.push(r); }
  }
  return o;
}
// A moved cushion changes a whole line of these; a ball or the stick only part of one.
const railsSame = (a, b) => a.every((r, i) => { let n = 0; for (let k = 0; k < r.length; k += 3) n += Math.max(Math.abs(r[k] - b[i][k]), Math.abs(r[k + 1] - b[i][k + 1]), Math.abs(r[k + 2] - b[i][k + 2])) > 20; return n < 12; });
function refineNose(f, quad) {
  const side = len(quad[0], quad[1]), d = Math.max(2, 0.0055 * side), mid = [0, 1].map((k) => quad.reduce((a, p) => a + p[k], 0) / 4), v = [0, 0, 0], L = [];
  for (let i = 0; i < 4; i++) {
    const a = quad[i], b = quad[(i + 1) % 4], l = len(a, b), u = [(b[0] - a[0]) / l, (b[1] - a[1]) / l];
    let n = [-u[1], u[0]]; if ((mid[0] - a[0]) * n[0] + (mid[1] - a[1]) * n[1] > 0) n = [-n[0], -n[1]];
    const T = i % 2 ? Array.from({ length: 24 }, (_, k) => 0.2 + (0.6 * k) / 23) : Array.from({ length: 28 }, (_, k) => (k < 14 ? 0.12 + (0.3 * k) / 13 : 0.58 + (0.3 * (k - 14)) / 13)), m = Math.floor((2 * d + 3) / 0.5) + 1;
    const G = T.map((t) => { const pr = []; for (let k = 0; k < m; k++) { const o = -d - 1.5 + k * 0.5; pr.push(samp(f, a[0] + (b[0] - a[0]) * t + n[0] * o, a[1] + (b[1] - a[1]) * t + n[1] * o, v).slice()); } return pr.slice(3).map((p, k) => hyp(p[0] - pr[k][0], p[1] - pr[k][1], p[2] - pr[k][2])); });
    const M = m - 3, off = (k) => -d - 0.75 + k * 0.5, W = Array.from({ length: M }, (_, k) => median(G.map((g) => g[k])) * Math.exp(-0.5 * (off(k) / (0.75 * d)) ** 2));
    let k = 0; for (let j = 1; j < M; j++) if (W[j] > W[k]) k = j;
    if (W[k] < 6 || k === 0 || k === M - 1) { L.push([a, u]); continue; }
    const X = [], Y = [];
    G.forEach((g, q) => { let j = Math.max(0, k - 3); for (let r = j; r < Math.min(M, k + 4); r++) if (g[r] > g[j]) j = r; if (g[j] <= 0.5 * W[k]) return; let e = 0; if (j > 0 && j < M - 1) { const den = g[j - 1] - 2 * g[j] + g[j + 1]; if (den < -1e-6) e = Math.max(-0.5, Math.min(0.5, (0.5 * (g[j - 1] - g[j + 1])) / den)); } X.push(T[q] * l); Y.push(off(j) + 0.5 * e); });
    if (X.length < 8) { L.push([[a[0] + n[0] * off(k), a[1] + n[1] * off(k)], u]); continue; }
    let w = X.map(() => 1), s, o;
    for (let r = 0; r < 8; r++) { [s, o] = wfit(X, Y, w); w = X.map((x, q) => 1 / Math.max(1, Math.abs(Y[q] - s * x - o) / 0.3)); }
    if (Math.abs(s) > Math.tan(1.5 / DEG)) { s = 0; o = off(k); }
    const z = hyp(1, s); L.push([[a[0] + n[0] * o, a[1] + n[1] * o], [(u[0] + s * n[0]) / z, (u[1] + s * n[1]) / z]]);
  }
  const out = L.map((_, i) => { const [p, a] = L[(i + 3) % 4], [q, b] = L[i], e = a[0] * b[1] - a[1] * b[0], t = ((q[0] - p[0]) * b[1] - (q[1] - p[1]) * b[0]) / e; return [p[0] + t * a[0], p[1] + t * a[1]]; });
  return out.every((p, i) => Number.isFinite(p[0]) && len(p, quad[i]) < 4 * d + 3) ? out : quad;
}

// Some tables have a thin bright line drawn along the nose, and its outer edge is the stronger one. The cloth stops at the inner edge.
function skipLip(f, quad, R) {
  const wide = 0.15 * R + 4, m = Math.ceil((wide + 6.01) / 0.5), off = Array.from({ length: m }, (_, k) => -wide - 3 + k * 0.5), c = centre(quad), p = [0, 0, 0], L = [];
  for (let i = 0; i < 4; i++) {
    const a = quad[i], b = quad[(i + 1) % 4], [u, n] = outward(a, b, c), T = i % 2 ? TS : TL;
    const v = off.map((o) => median(T.map((t) => { samp(f, a[0] + (b[0] - a[0]) * t + n[0] * o, a[1] + (b[1] - a[1]) * t + n[1] * o, p); return (p[0] + p[1] + p[2]) / 3; })));
    let k = -1; off.forEach((o, j) => { if (o >= -1.5 && o <= -0.5 && (k < 0 || v[j] > v[k])) k = j; });
    const top = v[k], bed = median(v.filter((_, j) => off[j] < -wide)), back = Math.min(...v.filter((_, j) => off[j] >= 1.5)), half = (top + bed) / 2; let d = 0;
    if (top - bed > 10 && top - back > 10) { while (k > 0 && v[k] > half) k--; if (off[k] > -wide) d = off[k] + (0.5 * (half - v[k])) / (v[k + 1] - v[k]); }
    L.push({ p: [a[0] + n[0] * d, a[1] + n[1] * d], u });
  }
  const out = corners(L);
  return out.every((q) => Number.isFinite(q[0]) && Number.isFinite(q[1])) ? out : quad;
}

// ------------------------------------------------------------- exact aim
const inside = (f, x, y) => x > 1 && y > 1 && x < f.w - 2 && y < f.h - 2;
function aimSearch(f, c, d, n, R, reach, slop, wide, keep = 4) {
  const t0 = 1.25 * R, t1 = Math.max(t0 + 24, reach * R), T = [];
  for (let i = 0; i < 48; i++) { const t = t0 + ((t1 - t0) * i) / 47; if (!inside(f, c[0] + t * d[0], c[1] + t * d[1])) break; T.push(t); }
  const N = T.length; if (N < 10) return [];
  const mm = Math.tan(slop / DEG), ds = Math.max(0.5, R / 16), S = R + 3 * ds + T[N - 1] * mm, ns = Math.ceil((2 * S) / ds) + 1, v = [0, 0, 0], pl = [new Float32Array(N * ns), new Float32Array(N * ns)];
  for (let i = 0; i < N; i++) for (let j = 0; j < ns; j++) { const s = -S + j * ds; samp(f, c[0] + T[i] * d[0] + s * n[0], c[1] + T[i] * d[1] + s * n[1], v); pl[0][i * ns + j] = 0.299 * v[0] + 0.587 * v[1] + 0.114 * v[2]; pl[1][i * ns + j] = 0.7 * (v[0] - v[2]); }
  const nm = 2 * Math.ceil((mm * T[N - 1]) / (1.3 * ds)) + 1, no = Math.floor((2 * R + ds / 2) / ds) + 1, ms = (k) => -mm + (2 * mm * k) / (nm - 1), os = (k) => -R + k * ds, dm = (2 * mm) / (nm - 1), tm = T[N >> 1], rm = 2 + Math.floor(0.02 / dm), out = [];
  const ix = new Int32Array(nm * no * N); // which sample each candidate line crosses
  for (let a = 0, q = 0; a < nm; a++) for (let b = 0; b < no; b++) for (let i = 0; i < N; i++) ix[q++] = i * ns + Math.max(0, Math.min(ns - 1, Math.round((os(b) + ms(a) * T[i] + S) / ds)));
  pl.forEach((P, k) => {
    const Q = new Float32Array(N * ns), D = new Float32Array(N * ns), A = new Float32Array(nm * no);
    for (let i = 0; i < N; i++) for (let j = 0; j < ns; j++) { const o = i * ns; Q[o + j] = 0.52 * P[o + j] + 0.24 * (P[o + Math.max(0, j - 1)] + P[o + Math.min(ns - 1, j + 1)]); }
    for (let i = 0; i < N; i++) for (let j = 1; j < ns - 1; j++) D[i * ns + j] = Q[i * ns + j + 1] - Q[i * ns + j - 1];
    const no1 = median(Array.from(D, Math.abs)) * 1.5 + 1, cap = 4 * no1 + 5;
    for (let i = 0; i < D.length; i++) D[i] = Math.abs(D[i]) < 1.5 * no1 ? 0 : Math.max(-cap, Math.min(cap, D[i]));
    for (let a = 0, q = 0; a < nm * no; a++) { let s = 0; for (let i = 0; i < N; i++) s += D[ix[q++]]; A[a] = s / (cap * N); }
    for (const sg of [1, -1]) {
      const top = Array.from(A.keys()).filter((i) => sg * A[i] > 0.05).sort((a, b) => sg * (A[b] - A[a])).slice(0, 12);
      for (const q of top) {
        const mi = (q / no) | 0, oi = q % no, x = sg * A[q], at = os(oi) + ms(mi) * tm; let y = 0, mj = mi, oj = oi;
        for (let a = Math.max(0, mi - rm); a < Math.min(nm, mi + rm + 1); a++) for (let b = 0; b < no; b++) { const g = os(b) + ms(a) * tm - at, z = -sg * A[a * no + b]; if (g > 0.8 && g < wide * R && z > y) { y = z; mj = a; oj = b; } }
        const am = (mi + mj) >> 1, ao = (oi + oj) >> 1, s = (Math.min(x, y) + 0.3 * Math.max(x, y)) * (1 - 0.6 * (os(ao) / R) ** 2) * (1 - 0.25 * (ms(am) / mm) ** 2);
        if (s > 0.1) out.push({ s, k, e1: [ms(mi), os(oi)], e2: [ms(mj), os(oj)], sg });
      }
    }
  });
  out.sort((a, b) => b.s - a.s);
  const pick = [], ax = (q) => ((q.e1[0] + q.e2[0]) * tm + q.e1[1] + q.e2[1]) / 2;
  for (const q of out) { if (pick.every((r) => r.k !== q.k || Math.abs(ax(q) - ax(r)) > 0.12 * R)) pick.push(q); if (pick.length >= keep) break; }
  return pick;
}
function aimRefine(f, c, d, n, R, ahead, reach, slop, cand) {
  const T = [], st = Math.max(1, R / 6), lim = reach * R, v = [0, 0, 0], ds = 0.25;
  for (let t = 1.2 * R; t < 45 * R; t += st) { if (!inside(f, c[0] + t * d[0], c[1] + t * d[1])) break; T.push(t); }
  const N = T.length, lines = [], seen = [];
  for (const [e, sg] of [[cand.e1, cand.sg], [cand.e2, -cand.sg]]) {
    let [m, o] = e, hit, X;
    for (const [win, far] of [[Math.max(1.6, R / 10), lim], [1.4, 1.6 * lim], [1.2, 1e9], [1, 1e9]]) {
      const M = Math.floor((2 * win + 2) / ds) + 1, top = new Float64Array(N), g = new Float64Array(M); X = new Float64Array(N);
      for (let i = 0; i < N; i++) {
        const t = T[i], bx = c[0] + t * (d[0] + m * n[0]), by = c[1] + t * (d[1] + m * n[1]);
        for (let j = 0; j < M; j++) { const s = o - win - 1 + j * ds; samp(f, bx + s * n[0], by + s * n[1], v); g[j] = cand.k ? 0.7 * (v[0] - v[2]) : 0.299 * v[0] + 0.587 * v[1] + 0.114 * v[2]; }
        let mx = 0; for (let j = 4; j < M; j++) mx = Math.max(mx, sg * (g[j] - g[j - 4]));
        let a = 0, b = 0; for (let j = 4; j < M; j++) { const q = sg * (g[j] - g[j - 4]); if (q > 0.5 * mx) { a += q; b += q * (-win - 1 + (j - 2) * ds); } }
        top[i] = mx; X[i] = o + m * t + b / Math.max(a, 1e-6);
      }
      const nr = Array.from(top).filter((_, i) => T[i] < lim), ref = nr.length ? median(nr) : 0, thr = Math.max(5, 0.35 * ref);
      hit = Array.from(top, (q, i) => q > thr && T[i] < far);
      if (hit.filter(Boolean).length < 8) return null;
      let on = -1; for (let i = 0; i + 13 <= N; i++) { let q = 0; for (let j = 0; j < 13; j++) q += !hit[i + j]; if (on < 0) { if (q / 13 < 0.35) on = i; } else if (q / 13 > 0.8) { for (let j = i; j < N; j++) hit[j] = false; break; } }
      if (hit.filter(Boolean).length < 8) return null;
      const w0 = hit.map((h, i) => (h ? Math.min(top[i] / Math.max(ref, 1), 1.5) : 0)); let w = w0;
      for (let it = 0; it < 4; it++) { const q = wfit(T, X, w); w = w0.map((z, i) => z / Math.max(1, Math.abs(X[i] - q[0] * T[i] - q[1]) / 0.3)); if (it === 3) [m, o] = q; }
    }
    lines.push([m, o]); seen.push(hit.map((h, i) => h && Math.abs(X[i] - m * T[i] - o) < 1));
  }
  const m = (lines[0][0] + lines[1][0]) / 2, o = (lines[0][1] + lines[1][1]) / 2, both = T.map((_, i) => seen[0][i] && seen[1][i]), I = both.map((b, i) => (b ? i : -1)).filter((i) => i >= 0);
  if (I.length < 8 || Math.abs(o) > 0.75 * R || Math.abs(m) > 1.4 * Math.tan(slop / DEG)) return null;
  const a = I[0], b = I[I.length - 1];
  return { angle: wrap(Math.atan2(d[1] + m * n[1], d[0] + m * n[0]) + (ahead ? 0 : Math.PI)), offset: o, score: I.length / (b - a + 1), span: T[b] - T[a], far: T[b], ahead,
    width: Math.abs((lines[1][0] - lines[0][0]) * (I.reduce((q, i) => q + T[i], 0) / I.length) + lines[1][1] - lines[0][1]) };
}
function aimSide(f, c, hint, R, ahead, reach, slop) {
  const g = ahead ? 1 : -1, d = [g * Math.cos(hint), g * Math.sin(hint)], n = [-d[1], d[0]]; let best = null, bq = 0;
  for (const q of aimSearch(f, c, d, n, R, reach, slop, ahead ? 2.3 : 1.9)) {
    const s = aimRefine(f, c, d, n, R, ahead, reach, slop, q);
    if (s) { const v = s.score * Math.min(s.span, 14 * R) * (1 - 0.6 * (s.offset / R) ** 2); if (!best || v > bq) { best = s; bq = v; } }
    if (best && best.score > 0.9 && Math.abs(best.offset) < 0.15 * R) break;
  }
  return best;
}
// {angle, source, score, guide, stick} or null
// How much a raised stick's picture turns away from the shot, per unit of tilt: what stands above the table is pushed out from the middle.
function lean(c, angle, quad) {
  const m = [0, 1].map((k) => quad.reduce((a, q) => a + q[k], 0) / 4), L = Math.max(len(quad[1], quad[0]), 1e-6);
  return (Math.cos(angle) * (c[1] - m[1]) - Math.sin(angle) * (c[0] - m[0])) / L;
}
const goodGuide = (s, R) => !!s && ((s.score > 0.9 && s.span > 5 * R && s.width < 0.42 * R && Math.abs(s.offset) < 0.12 * R) || (s.score > 0.8 && s.span > 10 * R && Math.abs(s.offset) < 0.3 * R) || (dashed(s, R) && s.score > 0.45 && s.span > 8 * R && Math.abs(s.offset) < 0.08 * R) || // or a faint beam exactly as wide as the ball
  (s.score > 0.33 && s.span > 4 * R && Math.abs(s.width - 2 * R) < 0.1 * R && Math.abs(s.offset) < 0.06 * R));
// px to move the cue ball sideways so it sits on the game's own guide line
const onGuide = (r, R) => (r.source === "stick" || !goodGuide(r.guide, R) || Math.abs(r.guide.offset) > 0.12 * R ? [0, 0] : [-r.guide.offset * Math.sin(r.guide.angle), r.guide.offset * Math.cos(r.guide.angle)]);
// Does the guide start at the ball's centre? seen: [lean, offset in R], one per place the ball has been.
// In 3D games it looks pushed to one side, more so further from the middle; then the ball is the better measure.
function guideIsCentred(seen) {
  if (seen.length < 5 || seen.reduce((a, s) => a + Math.abs(s[0]), 0) < 0.4) return false;
  return Math.abs(seen.reduce((a, s) => a + s[0] * s[1], 0) / seen.reduce((a, s) => a + s[0] * s[0], 0)) < 0.2;
}
function tiltFrom(seen, least = 3) { // seen: [lean, stick angle minus true angle]; 0 until it's clear
  const q = seen.slice(-60).filter((s) => Math.abs(s[0]) > 0.04), tot = q.reduce((a, s) => a + Math.abs(s[0]), 0);
  if (q.length < least || tot < 0.3) return 0;
  let k = 0, acc = 0; for (const s of [...q].sort((a, b) => a[1] / a[0] - b[1] / b[0])) { acc += Math.abs(s[0]); k = s[1] / s[0]; if (acc >= tot / 2) break; }
  return median(q.map((s) => Math.abs(s[1] - k * s[0]))) < 0.6 * median(q.map((s) => Math.abs(s[1]))) && Math.abs(k) < 0.5 ? k : 0;
}
// how surely this is the stick or guide: long, unbroken, through the ball's centre; 14 is the most
const strength = (s, R) => (s ? ((s.score * Math.min(s.span, 14 * R)) / R) * Math.exp(-0.5 * (s.offset / (0.15 * R)) ** 2) : 0);
const chosen = (r, R) => { const g = strength(r.guide, R), s = strength(r.stick, R); return r.source === "guide" ? g : r.source === "stick" ? s : g + s; };
// a thin broken line: a guide the game drew, never a stick, so it always points away from the cue ball
const dashed = (s, R) => s.width < 0.3 * R && s.score > 0.35 && s.score < 0.75;
// a thin line from the cue ball that stops where a ball would touch the first one in its way: a guide, so it points away from the cue ball
const along = (s, c, p) => { const g = s.ahead ? 1 : -1, u = [g * Math.cos(s.angle), g * Math.sin(s.angle)], q = [p[0] - c[0], p[1] - c[1]]; return [q[0] * u[0] + q[1] * u[1], q[1] * u[0] - q[0] * u[1]]; };
function endsAtBall(s, c, R, balls) {
  if (s.width > 0.42 * R || s.far - s.span > 1.9 * R) return false;
  let x = 1e9; for (const p of balls) { const [a, b] = along(s, c, p), y = Math.abs(b - s.offset); if (a > 0 && y < 1.95 * R) x = Math.min(x, a - Math.sqrt(4 * R * R - y * y)); }
  return x < 1e9 && x - s.far > -0.3 * R && x - s.far < 1.8 * R;
}
// with a ball touching the cue ball, a thin line through that ball's middle shows where it goes, and a short one square to it where the cue ball goes: neither says how you're aiming
const afterHit = (s, c, R, balls) => s.width <= 0.42 * R && balls.some((p) => { const [x, y] = along(s, c, p); return Math.hypot(x, y) < 2.3 * R && ((x > 0 && Math.abs(y) < 0.35 * R) || (Math.abs(x) < 0.25 * R && s.far < 6 * R)); });
const turned = (s) => (s ? { ...s, angle: wrap(s.angle + Math.PI), ahead: !s.ahead } : null);
// does the strip run on past the cushion? A stick can; a guide drawn on the table rarely does
function overRail(s, c, R, quad) {
  if (dashed(s, R)) return false;
  const g = s.ahead ? s.far : -s.far, e = [c[0] + g * Math.cos(s.angle), c[1] + g * Math.sin(s.angle)], m = centre(quad);
  return quad.some((a, i) => { const [, n] = outward(a, quad[(i + 1) % 4], m); return (e[0] - a[0]) * n[0] + (e[1] - a[1]) * n[1] > 1.5 * R; });
}
// a thin line running straight through the ball, square to the table: the head line, not an aim
const printed = (s, res, R, axis) => { const t = (((s.angle - axis) * DEG) % 90 + 90) % 90; return Math.min(t, 90 - t) < 1 && s.width < 0.42 * R && res.some(([, q]) => Math.cos(q.angle - s.angle) < -0.9998 && Math.abs(q.width - s.width) < 0.12 * R); };
// look all the way round the ball: [rough aim, strength] or null
function sweep(f, c, R, hint = null, quad = null, balls = []) {
  const cand = []; let res = [];
  for (let k = 0; k < 30; k++) { const h = (k * 12) / DEG, d = [-Math.cos(h), -Math.sin(h)], n = [-d[1], d[0]]; for (const q of aimSearch(f, c, d, n, R, 16, 7, 1.3, 2)) cand.push([q, d, n]); }
  cand.sort((a, b) => b[0].s - a[0].s);
  for (const [q, d, n] of cand.slice(0, 14)) { const s = aimRefine(f, c, d, n, R, false, 16, 7, q); if (s && !afterHit(s, c, R, balls)) res.push([strength(s, R), s]); }
  if (quad) { const axis = Math.atan2(quad[1][1] - quad[0][1], quad[1][0] - quad[0][0]); res = res.filter((q) => !printed(q[1], res, R, axis)); }
  if (!res.length) return null;
  const [v, s] = res.reduce((a, b) => (b[0] > a[0] ? b : a)), thick = res.filter((q) => q[0] > Math.max(5, 0.5 * v)).reduce((a, b) => (!a || b[1].width > a[1].width ? b : a), null);
  const over = quad ? res.filter((q) => q[0] > Math.max(5, 0.5 * v) && overRail(q[1], c, R, quad)).reduce((a, b) => (!a || b[0] > a[0] ? b : a), null) : null;
  if (over) return [over[1].angle, over[0]]; // lies over the rail: the stick
  if (thick && thick[1].width > 0.42 * R && thick[1].width > 1.3 * s.width) return [thick[1].angle, thick[0]]; // the stick is the thick one
  if (dashed(s, R) || endsAtBall(s, c, R, balls)) return [wrap(s.angle + Math.PI), v];
  if (hint !== null) return [Math.cos(s.angle - hint) > 0 ? s.angle : wrap(s.angle + Math.PI), v];
  if (v < 5) return null;
  const o = res.find(([w, q]) => w > 0.4 * v && Math.cos(q.angle - s.angle) < -0.998);
  if (o) return [s.width > o[1].width ? s.angle : o[1].angle, v];
  return s.width > 0.42 * R ? [s.angle, v] : null;
}
function roughAim(f, c, R, hint, touching, quad, balls = []) { // the model's idea, checked against the pixels
  let have = 0;
  if (hint !== null) { const r = fitAim(f, c, R, hint, 16, 7, quad, 0, touching, balls); if (r) { have = chosen(r, R); if (have > 6 && (r.source !== "guide" || (!touching && goodGuide(r.guide, R)))) return r.angle; if (r.source === "guide") have *= 0.5; } }
  const s = sweep(f, c, R, hint, quad, balls);
  if (!s || s[1] <= have + 0.3) return hint;
  if (!touching) { const r = fitAim(f, c, R, s[0], 16, 16, null, 0, false, balls); if (r && r.source === "guide" && goodGuide(r.guide, R)) return r.angle; } // found a steeply raised stick? the guide may be a few degrees off it
  return s[0];
}
function fitAim(f, c, R, hint, reach = 16, slop = 7, quad = null, tilt = 0, touching = true, balls = []) {
  let [a, b] = [true, false].map((k) => aimSide(f, c, hint, R, k, reach, slop)).map((s) => (s && afterHit(s, c, R, balls) ? null : s));
  if (!a && !b) return null;
  if (!b && quad && overRail(a, c, R, quad)) { b = turned(a); a = null; } // the hint was back to front
  else if (b && dashed(b, R) && (!a || (a.width > 0.3 * R && strength(b, R) > 2))) [a, b] = [turned(b), turned(a)];
  else if (b && (!a || a.width > 1.3 * b.width) && endsAtBall(b, c, R, balls) && !(quad && overRail(b, c, R, quad))) [a, b] = [turned(b), turned(a)];
  const stick = b ? wrap(b.angle - (tilt && quad ? tilt * lean(c, b.angle, quad) : 0)) : 0, out = (angle, source, score) => ({ angle, source, score, guide: a, stick: b });
  if (a && b) {
    const d = Math.abs(wrap(stick - a.angle)) * DEG;
    // The game drew the guide on the table, so it has no lean. But with a ball touching, a line from the cue ball can be where it goes after the hit.
    if (d > 0.15 && (d < 4 || !touching) && goodGuide(a, R)) return out(a.angle, "guide", a.score);
    if (d >= 4 && b.width > a.width && strength(b, R) > Math.max(5, 0.6 * strength(a, R))) return out(stick, "stick", b.score);
    if (d < 1.2) { const x = (a.score * a.span) ** 2, y = (b.score * b.span) ** 2; return out(wrap(a.angle + (wrap(stick - a.angle) * y) / (x + y)), "stick+guide", Math.max(a.score, b.score)); }
  }
  const q = (s) => (s ? s.score * s.span * (1 - (0.6 * Math.abs(s.offset)) / R) : 0);
  return q(a) >= q(b) ? out(a.angle, "guide", a.score) : out(stick, "stick", b.score);
}
// drawn hole near where a pocket should be: dark blob centre and size
function refinePockets(f, T) {
  const v = [0, 0, 0];
  let lum = 0; for (let i = 0; i < 81; i++) { samp(f, ...T.img([T.L * (0.1 + 0.8 * ((i % 9) / 8)), T.W * (0.1 + 0.8 * (((i / 9) | 0) / 8))]), v); lum += (v[0] + v[1] + v[2]) / 243; }
  const thr = Math.min(70, 0.45 * lum), R = T.R, st = R / 5;
  for (const p of T.pockets) {
    const m = 24, g = [], q = new Uint8Array(m * 2 + 1 << 6); let seed = null, bd = 1e9;
    for (let j = -m; j <= m; j++) for (let i = -m; i <= m; i++) { samp(f, ...T.img([p.c[0] + i * st, p.c[1] + j * st]), v); const dk = 0.299 * v[0] + 0.587 * v[1] + 0.114 * v[2] < thr; g.push(dk); const d = hyp(i, j); if (dk && d < 9 && d < bd) { bd = d; seed = [i, j]; } }
    if (!seed) continue;
    const S = 2 * m + 1, id = (i, j) => (j + m) * S + i + m, done = new Uint8Array(S * S), Q = [seed]; let n = 0, sx = 0, sy = 0, edge = false; done[id(...seed)] = 1;
    while (Q.length) { const [i, j] = Q.pop(); n++; sx += i; sy += j; if (Math.abs(i) === m || Math.abs(j) === m) edge = true; for (const [a, b] of [[i + 1, j], [i - 1, j], [i, j + 1], [i, j - 1]]) if (Math.abs(a) <= m && Math.abs(b) <= m && !done[id(a, b)] && g[id(a, b)]) { done[id(a, b)] = 1; Q.push([a, b]); } }
    const r = Math.sqrt(n / Math.PI) * st;
    if (edge || r < 0.9 * R || r > 3.4 * R) continue;
    const c = [p.c[0] + (sx / n) * st, p.c[1] + (sy / n) * st], ox = Math.max(-c[0], c[0] - T.L), oy = Math.max(-c[1], c[1] - T.W), off = Math.max(0, p.id[1] === "c" ? oy : (ox + oy) / 2);
    Object.assign(p, { c, hole: r, tip: tipFromHole(r, Math.min(off, 0.95 * r), R), seen: true });
  }
  findJaws(f, T);
}
// c: colours [place][across] walking out of a pocket, the first three on the cloth side of the nose and the rest on the
// cushion side. The place where the cushion starts, or null.
function cushionEnd(c, d) {
  const mid = (q, a, b) => [0, 1, 2].map((k) => median(q.slice(a, b).map((v) => v[k]))), gap = (a, b) => Math.max(...a.map((v, k) => Math.abs(v - b[k])));
  const bed = c.map((q) => mid(q, 0, 3)), cush = c.map((q) => mid(q, 3, 6)), last = d.length - 1, far = d.map((v) => v > 0.55 * d[last]), over = (q) => [0, 1, 2].map((k) => median(q.filter((_, i) => far[i]).map((v) => v[k])));
  const look = over(cush), step = gap(look, over(bed)); if (step < 12) return null; // cushion and cloth look the same
  const bad = cush.map((v) => gap(v, look) >= 0.5 * step); let k = 0;
  for (let i = last - 2; i >= 0; i--) if (bad[i] && bad[i + 1] && bad[i + 2]) { k = i + 3; break; } // three wrong places in a row end the cushion
  return k > 0 && k < 0.55 * d.length ? d[k] : null;
}
function findJaws(f, T) { // measure where the cushions end at each pocket (pocket.tip)
  const { L, W, R } = T, across = [-0.55, -0.4, -0.25, 0.2, 0.3, 0.4], seen = Object.fromEntries(T.pockets.map((k) => [k.id, []]));
  for (const rail of "tblr") {
    const long = rail === "t" || rail === "b", n = { t: [0, -1], b: [0, 1], l: [-1, 0], r: [1, 0] }[rail], o = { t: [0, 0], b: [0, W], l: [0, 0], r: [L, 0] }[rail], u = long ? [1, 0] : [0, 1], size = long ? L : W;
    for (const [at, way, pid] of long ? [[0, 1, rail + "l"], [L, -1, rail + "r"], [L / 2, -1, rail + "c"], [L / 2, 1, rail + "c"]] : [[0, 1, "t" + rail], [W, -1, "b" + rail]]) {
      const d = []; for (let i = 0; i < Math.ceil(Math.min(9 * R, size / 2 - 3 * R) / (0.1 * R) - 1e-9); i++) d.push(0.1 * i);
      if (d.length < 30) continue;
      const v = cushionEnd(d.map((k) => across.map((q) => samp(f, ...T.img([o[0] + (at + way * k * R) * u[0] + q * R * n[0], o[1] + (at + way * k * R) * u[1] + q * R * n[1]]), [0, 0, 0]))), d);
      if (v !== null) seen[pid].push(v);
    }
  }
  for (const side of [false, true]) {
    const P = T.pockets.filter((k) => (k.id[1] === "c") === side), every = P.flatMap((k) => seen[k.id]), hole = median(P.map((k) => k.hole)) / R, usual = every.length >= (side ? 2 : 3) ? median(every) : null;
    for (const k of P) {
      if (usual === null) { k.tip = Math.min(k.tip, k.hole + 0.5 * R); continue; } // nothing to see: go by the hole
      const s = seen[k.id], v = s.length === 2 ? (s[0] + s[1]) / 2 : usual;
      k.tip = Math.max(1.2, Math.min(Math.abs(v - usual) < 0.4 ? v : usual, hole + 0.5)) * R;
    }
  }
}
