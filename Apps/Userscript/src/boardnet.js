// Runs the trained board recogniser. Same network and decoding as the Windows
// app (cuepilot/boardnet.py); no outside libraries.
const FIND = 384, RW = 576, RH = 320, BOX = [48, 40, 480, 240], ST = 4;
const KINDS = ["cue", "eight", "solid", "stripe"];

// ------------------------------------------------------------- small maths
const hyp = Math.hypot;
function hm(H, x, y) { const w = H[6] * x + H[7] * y + H[8]; return [(H[0] * x + H[1] * y + H[2]) / w, (H[3] * x + H[4] * y + H[5]) / w]; }
function mul3(A, B) { const o = new Array(9); for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) o[i * 3 + j] = A[i * 3] * B[j] + A[i * 3 + 1] * B[3 + j] + A[i * 3 + 2] * B[6 + j]; return o; }
function inv3(m) {
  const [a, b, c, d, e, f, g, h, i] = m, A = e * i - f * h, B = f * g - d * i, C = d * h - e * g, t = a * A + b * B + c * C;
  return [A / t, (c * h - b * i) / t, (b * f - c * e) / t, B / t, (a * i - c * g) / t, (c * d - a * f) / t, C / t, (b * g - a * h) / t, (a * e - b * d) / t];
}
// unit square -> quad (Heckbert), and quad -> quad
function sq2q(q) {
  const [[x0, y0], [x1, y1], [x2, y2], [x3, y3]] = q, sx = x0 - x1 + x2 - x3, sy = y0 - y1 + y2 - y3;
  const dx1 = x1 - x2, dx2 = x3 - x2, dy1 = y1 - y2, dy2 = y3 - y2, den = dx1 * dy2 - dx2 * dy1;
  const g = (sx * dy2 - dx2 * sy) / den, h = (dx1 * sy - sx * dy1) / den;
  return [x1 - x0 + g * x1, x3 - x0 + h * x3, x0, y1 - y0 + g * y1, y3 - y0 + h * y3, y0, g, h, 1];
}
const q2q = (a, b) => mul3(sq2q(b), inv3(sq2q(a)));
const len = (a, b) => hyp(a[0] - b[0], a[1] - b[1]);
const roll = (q, n) => q.map((_, i) => q[(i + n) % q.length]);
const longFirst = (q) => (len(q[0], q[1]) + len(q[2], q[3]) >= len(q[1], q[2]) + len(q[3], q[0]) ? q : roll(q, 1));
const sig = (x) => 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, x))));

function hull(pts) {
  pts = pts.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const cr = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const half = (it) => { const h = []; for (const p of it) { while (h.length > 1 && cr(h[h.length - 2], h[h.length - 1], p) <= 0) h.pop(); h.push(p); } h.pop(); return h; };
  return half(pts).concat(half(pts.reverse()));
}
// largest four-corner polygon on the hull, clockwise on screen
function hullQuad(pts) {
  let h = hull(pts);
  if (h.length < 4) return null;
  if (h.length > 36) { const n = h.length; h = Array.from({ length: 36 }, (_, i) => h[Math.floor((i * n) / 36)]); }
  const n = h.length, ar = (a, b, c) => Math.abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]));
  let best = 0, bi = null;
  for (let i = 0; i < n; i++) for (let k = i + 2; k < n; k++) {
    let A = 0, ja = 0, B = 0, jb = 0;
    for (let j = i + 1; j < k; j++) { const v = ar(h[i], h[k], h[j]); if (v > A) { A = v; ja = j; } }
    for (let j = k + 1; j < n + i; j++) { const v = ar(h[i], h[k], h[j % n]); if (v > B) { B = v; jb = j % n; } }
    if (A && B && A + B > best) { best = A + B; bi = [i, ja, k, jb]; }
  }
  if (!bi) return null;
  const q = bi.map((i) => h[i]);
  let s = 0;
  for (let i = 0; i < 4; i++) s += q[i][0] * q[(i + 1) % 4][1] - q[(i + 1) % 4][0] * q[i][1];
  return s > 0 ? q : q.reverse();
}

// ------------------------------------------------------------- pixels
// frames are {w, h, data: RGBA bytes}
function shrink(f, k) {
  const w = Math.max(1, Math.round(f.w * k)), h = Math.max(1, Math.round(f.h * k)), out = new Uint8ClampedArray(w * h * 4), sx = f.w / w, sy = f.h / h;
  const x0 = new Int32Array(w), x1 = new Int32Array(w);
  for (let i = 0; i < w; i++) { x0[i] = Math.floor(i * sx); x1[i] = Math.max(x0[i] + 1, Math.min(f.w, Math.ceil((i + 1) * sx))); }
  const wx = Array.from({ length: w }, (_, i) => { const a = i * sx, b = (i + 1) * sx, r = []; for (let x = x0[i]; x < x1[i]; x++) r.push(Math.min(b, x + 1) - Math.max(a, x)); return r; });
  for (let j = 0; j < h; j++) {
    const a = j * sy, b = (j + 1) * sy, r0 = Math.floor(a), r1 = Math.max(r0 + 1, Math.min(f.h, Math.ceil(b)));
    for (let i = 0; i < w; i++) {
      let R = 0, G = 0, B = 0, W = 0;
      for (let y = r0; y < r1; y++) {
        const wy = Math.min(b, y + 1) - Math.max(a, y);
        for (let x = x0[i], p = (y * f.w + x) * 4, q = 0; x < x1[i]; x++, p += 4, q++) { const t = wy * wx[i][q]; R += f.data[p] * t; G += f.data[p + 1] * t; B += f.data[p + 2] * t; W += t; }
      }
      const p = (j * w + i) * 4;
      out[p] = R / W; out[p + 1] = G / W; out[p + 2] = B / W; out[p + 3] = 255;
    }
  }
  return { w, h, data: out };
}
// perspective warp straight into the network's input (BGR, normalised, NHWC with 4 channels)
function warpInto(dst, f, M, W, H, scale) {
  if (scale < 0.6) {
    const k = Math.max(scale * 1.25, 0.05);
    f = shrink(f, k);
    M = mul3(M, [1 / k, 0, 0.5 / k - 0.5, 0, 1 / k, 0.5 / k - 0.5, 0, 0, 1]);
  }
  const I = inv3(M), { w, h, data } = f, K = 1 / 255 / 0.25, pad = 114;
  const at = (x, y, c) => (x < 0 || y < 0 || x >= w || y >= h ? pad : data[(y * w + x) * 4 + c]);
  for (let j = 0, o = 0; j < H; j++) for (let i = 0; i < W; i++, o += 3) {
    const z = I[6] * i + I[7] * j + I[8], x = (I[0] * i + I[1] * j + I[2]) / z, y = (I[3] * i + I[4] * j + I[5]) / z;
    const xi = Math.floor(x), yi = Math.floor(y), fx = x - xi, fy = y - yi, a = (1 - fx) * (1 - fy), b = fx * (1 - fy), c = (1 - fx) * fy, d = fx * fy;
    if (xi >= 0 && yi >= 0 && xi < w - 1 && yi < h - 1) {
      const p = (yi * w + xi) * 4, q = p + w * 4;
      for (let k = 0; k < 3; k++) dst[o + 2 - k] = (a * data[p + k] + b * data[p + 4 + k] + c * data[q + k] + d * data[q + 4 + k]) * K - 1.8;
    } else for (let k = 0; k < 3; k++) dst[o + 2 - k] = (a * at(xi, yi, k) + b * at(xi + 1, yi, k) + c * at(xi, yi + 1, k) + d * at(xi + 1, yi + 1, k)) * K - 1.8;
  }
}

// ------------------------------------------------------------- the network
const half = (h) => { const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, m = h & 1023; return e === 0 ? s * m * 2 ** -24 : e === 31 ? NaN : s * (1 + m / 1024) * 2 ** (e - 15); };

class Net {
  constructor(meta, bin, wasm) {
    this.meta = meta;
    const P = (n) => (n + 3) & ~3;
    let top = 65536;
    const take = (n) => { const a = top; top += (n * 4 + 15) & ~15; return a; };
    this.plan = {};
    for (const name of Object.keys(meta)) {
      const m = meta[name], size = { x: [m.h, m.w, 3] }, ops = [];
      for (const op of m.ops) {
        const [h, w] = size[op.i];
        if (op.op === "up") { size[op.o] = [h * 2, w * 2, size[op.i][2]]; ops.push({ ...op, h, w, c: size[op.i][2] }); continue; }
        const s = op.s || 1, co = P(op.co);
        ops.push({ ...op, h, w, co, k: take((op.op === "dw" ? 9 : op.op === "pw" ? op.ci : 9 * op.ci) * co), b: take(co) });
        const prev = size[op.o], ns = [Math.ceil(h / s), Math.ceil(w / s), co];
        size[op.o] = prev && prev[0] * prev[1] * prev[2] > ns[0] * ns[1] * ns[2] ? Object.assign(ns, { cap: prev.cap || prev[0] * prev[1] * prev[2] }) : Object.assign(ns, { cap: prev && prev.cap });
        this._cap = this._cap || {};
        this._cap[name + op.o] = Math.max(this._cap[name + op.o] || 0, ns[0] * ns[1] * co);
      }
      for (const op of m.ops) if (op.op === "up") this._cap[name + op.o] = size[op.o][0] * size[op.o][1] * size[op.o][2];
      this._cap[name + "x"] = m.h * m.w * 3;
      this.plan[name] = { m, ops, buf: {} };
    }
    // buffers are shared between the two networks
    const share = {};
    for (const key of Object.keys(this._cap)) { const b = key.replace(/^(find|read)/, ""); share[b] = Math.max(share[b] || 0, this._cap[key]); }
    for (const b of Object.keys(share)) share[b] = take(share[b] + 8);
    for (const p of Object.values(this.plan)) p.buf = share;
    this.mem = new WebAssembly.Memory({ initial: Math.ceil(top / 65536) + 1 });
    this.f = new Float32Array(this.mem.buffer);
    const u8 = bin instanceof Uint8Array ? bin : new Uint8Array(bin), dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
    for (const p of Object.values(this.plan)) for (const op of p.ops) {
      if (!op.n) continue;
      const src = p.m.ops[p.ops.indexOf(op)], rc = src.co, g = op.op === "dw" ? 1 : op.ci, ks = op.op === "pw" ? 1 : 9, K = op.k >> 2;
      for (let o = 0, a = op.at; o < rc; o++) for (let c = 0; c < g; c++) for (let q = 0; q < ks; q++, a += 2) this.f[K + (q * g + c) * op.co + o] = half(dv.getUint16(a, true));
      for (let o = 0; o < rc; o++) this.f[(op.b >> 2) + o] = dv.getFloat32(op.at + op.n[0] * 2 + o * 4, true);
    }
    this.x = new WebAssembly.Instance(wasm, { env: { memory: this.mem } }).exports;
  }
  input(name) { const p = this.plan[name]; return new Float32Array(this.mem.buffer, p.buf.x, p.m.h * p.m.w * 3); }
  run(name) {
    const { ops, buf, m } = this.plan[name], x = this.x;
    for (const o of ops) {
      const n = o.h * o.w;
      if (o.op === "conv") x.conv3(buf[o.i], o.h, o.w, o.ci, o.co, o.s, o.k, o.b, buf[o.o]);
      else if (o.op === "dw") x.dw3(buf[o.i], o.h, o.w, o.co, o.s, o.d, o.k, o.b, buf[o.o]);
      else if (o.op === "pw") x.pw(buf[o.i], n, o.ci, o.co, o.k, o.b, o.add ? buf[o.add] : 0, o.relu ? 1 : 0, buf[o.o]);
      else x.up2(buf[o.i], o.h, o.w, o.c, buf[o.add], buf[o.o]);
    }
    const c = (m.out + 3) & ~3, H = m.h / ST, W = m.w / ST, f = new Float32Array(this.mem.buffer, buf.out, H * W * c);
    return { H, W, at: (ch, y, xx) => f[(y * W + xx) * c + ch] };
  }
}

// ------------------------------------------------------------- reading a board
function peaks(o, ch, thr) {
  const { H, W } = o, z = new Float32Array(H * W), out = [];
  for (let y = 0, i = 0; y < H; y++) for (let x = 0; x < W; x++, i++) z[i] = sig(o.at(ch, y, x));
  for (let y = 0, i = 0; y < H; y++) for (let x = 0; x < W; x++, i++) {
    if (z[i] <= thr) continue;
    let top = true;
    for (let b = Math.max(0, y - 1); top && b <= Math.min(H - 1, y + 1); b++) for (let a = Math.max(0, x - 1); a <= Math.min(W - 1, x + 1); a++) if (z[b * W + a] > z[i]) { top = false; break; }
    if (top) out.push({ x, y, v: z[i] });
  }
  return { z, list: out.sort((a, b) => b.v - a.v) };
}
function fitLine(t, v, w) {
  let k = [0, 0], wt = w.slice();
  for (let it = 0; it < 9; it++) {
    let s = 0, st = 0, sv = 0, stt = 0, stv = 0;
    for (let i = 0; i < t.length; i++) { const q = wt[i] * wt[i]; s += q; st += q * t[i]; sv += q * v[i]; stt += q * t[i] * t[i]; stv += q * t[i] * v[i]; }
    const d = s * stt - st * st;
    k = [(s * stv - st * sv) / d, (stt * sv - st * stv) / d];
    if (it < 8) wt = w.map((q, i) => q / Math.max(1, Math.abs(v[i] - (k[0] * t[i] + k[1])) / 0.25) ** 1.5);
  }
  let ok = 0, all = 0;
  for (let i = 0; i < t.length; i++) { all += w[i]; if (Math.abs(v[i] - (k[0] * t[i] + k[1])) < 0.6) ok += w[i]; }
  return [k, ok / all];
}
const median = (a) => { a = a.slice().sort((x, y) => x - y); const n = a.length; return n ? (n % 2 ? a[n >> 1] : (a[n / 2 - 1] + a[n / 2]) / 2) : 0; };

function white(f, c, r) { // is a plain white ball there?
  const x = Math.round(c[0]), y = Math.round(c[1]), k = Math.max(1, Math.floor(0.55 * r)); let n = 0, w = 0;
  for (let j = Math.max(0, y - k); j <= Math.min(f.h - 1, y + k); j++) for (let i = Math.max(0, x - k); i <= Math.min(f.w - 1, x + k); i++) { const q = (j * f.w + i) * 4, a = f.data[q], b = f.data[q + 1], d = f.data[q + 2], hi = Math.max(a, b, d); n++; w += hi > 130 && Math.min(a, b, d) > 0.68 * hi; }
  return n > 0 && w / n > 0.8;
}
// How far from any strong colour the ball is: the lowest channel, taken over its middle.
function palest(f, c, r) {
  const x = Math.round(c[0]), y = Math.round(c[1]), k = Math.max(1, Math.floor(0.55 * r)), v = [];
  for (let j = Math.max(0, y - k); j <= Math.min(f.h - 1, y + k); j++) for (let i = Math.max(0, x - k); i <= Math.min(f.w - 1, x + k); i++) { const q = (j * f.w + i) * 4; v.push(Math.min(f.data[q], f.data[q + 1], f.data[q + 2])); }
  return v.length ? median(v) : 0;
}
// How much of the ball's outer part has no colour. A stripe seen end-on is white in the middle too, but it has a coloured rim.
function plainRim(f, c, r) {
  let n = 0;
  for (const k of [0.72, 0.82]) for (let i = 0; i < 32; i++) {
    const a = (2 * Math.PI * i) / 32, x = Math.min(f.w - 1, Math.max(0, Math.floor(c[0] + k * r * Math.cos(a) + 0.5))), y = Math.min(f.h - 1, Math.max(0, Math.floor(c[1] + k * r * Math.sin(a) + 0.5))), q = (y * f.w + x) * 4;
    if (Math.min(f.data[q], f.data[q + 1], f.data[q + 2]) > 0.6 * Math.max(f.data[q], f.data[q + 1], f.data[q + 2])) n++;
  }
  return n / 64;
}
// A white or cream ball rather than an empty ring with the cloth showing through.
const solid = (f, c, r) => white(f, c, r) || (palest(f, c, r) > 110 && !hollow(f, c, r));
// One of the four arrows some games put round a cue ball you can move: the same thing sits at all four corners.
function handle(f, cue, c, r) {
  const d = [c[0] - cue[0], c[1] - cue[1]], n = Math.hypot(d[0], d[1]); if (!(n > 1.5 * r && n < 4 * r)) return false;
  const k = Math.max(1, Math.floor(0.4 * r)), look = (x, y) => { const o = [[], [], []]; x = Math.trunc(x + 0.5); y = Math.trunc(y + 0.5); for (let j = Math.max(0, y - k); j <= Math.min(f.h - 1, y + k); j++) for (let i = Math.max(0, x - k); i <= Math.min(f.w - 1, x + k); i++) for (let q = 0; q < 3; q++) o[q].push(f.data[(j * f.w + i) * 4 + q]); return o[0].length ? o.map(median) : null; };
  const m = (Math.abs(d[0]) + Math.abs(d[1])) / 2, P = [[1, 1], [-1, 1], [1, -1], [-1, -1]].map(([a, b]) => look(cue[0] + Math.sign(d[0]) * m * a, cue[1] + Math.sign(d[1]) * m * b)), bed = look(cue[0] + (d[0] / n) * 5 * r, cue[1] + (d[1] / n) * 5 * r), gap = (a, b) => Math.max(...a.map((v, i) => Math.abs(v - b[i])));
  return !!bed && P.every((q) => q && gap(q, P[0]) < 40 && gap(q, bed) > 24);
}
// The end of the stick, taken for a ball: it's behind the cue ball, and the bed shows right beside it, where a ball would still be.
function stickEnd(f, cue, c, r, aim, bed) {
  let d = [c[0] - cue[0], c[1] - cue[1]]; const n = Math.hypot(d[0], d[1]); if (n < 1.2 * r || Math.cos(Math.atan2(-d[1], -d[0]) - aim) < Math.cos((14 * Math.PI) / 180)) return false;
  d = [d[0] / n, d[1] / n]; const s = [-d[1], d[0]], lim = (v, m) => Math.max(0, Math.min(m - 1, Math.round(v)));
  const at = (a, b) => { const q = (lim(c[1] + r * (a * s[1] + b * d[1]), f.h) * f.w + lim(c[0] + r * (a * s[0] + b * d[0]), f.w)) * 4; return [f.data[q], f.data[q + 1], f.data[q + 2]]; }, gap = (p, q) => Math.max(Math.abs(p[0] - q[0]), Math.abs(p[1] - q[1]), Math.abs(p[2] - q[2]));
  let near = [1.8, 2.3, -1.8, -2.3].map((a) => at(a, 0)).filter((q) => gap(q, bed) < 60); if (!near.length) near = [bed];
  let k = 0; for (const a of [0.75, -0.75]) for (const b of [-0.3, 0, 0.3]) { const p = at(a, b); k += near.some((q) => gap(p, q) < 24); }
  return k >= 2;
}
function hollow(f, c, r) { // same colour inside as around it: a ring drawn on the cloth, not a ball
  const k = Math.ceil(1.8 * r), x = Math.round(c[0]), y = Math.round(c[1]), A = [[], [], []], B = [[], [], []];
  for (let j = Math.max(0, y - k); j <= Math.min(f.h - 1, y + k); j++) for (let i = Math.max(0, x - k); i <= Math.min(f.w - 1, x + k); i++) { const d = Math.hypot(i - c[0], j - c[1]), t = d < 0.65 * r ? A : d > 1.25 * r && d < 1.8 * r ? B : null; if (t) for (let q = 0; q < 3; q++) t[q].push(f.data[(j * f.w + i) * 4 + q]); }
  return !A[0].length || !B[0].length || Math.max(...[0, 1, 2].map((q) => Math.abs(median(A[q]) - median(B[q])))) < 24;
}
class BoardNet {
  constructor(meta, bin, wasm) { this.net = new Net(meta, bin, wasm); }
  find(f) {
    const s = Math.min(FIND / f.w, FIND / f.h), M = [s, 0, (FIND - f.w * s) / 2, 0, s, (FIND - f.h * s) / 2, 0, 0, 1];
    warpInto(this.net.input("find"), f, M, FIND, FIND, s);
    const o = this.net.run("find"), { H, W } = o, p = new Float32Array(H * W), lab = new Int32Array(H * W);
    for (let i = 0; i < H * W; i++) p[i] = sig(o.at(0, (i / W) | 0, i % W));
    let best = null, n = 0;
    for (let i = 0; i < H * W; i++) {
      if (p[i] <= 0.5 || lab[i]) continue;
      const st = [i], c = []; lab[i] = ++n; let sum = 0;
      while (st.length) {
        const q = st.pop(), x = q % W, y = (q / W) | 0; c.push(q); sum += p[q];
        for (const [a, b] of [[x - 1, y], [x + 1, y], [x, y - 1], [x, y + 1]]) if (a >= 0 && b >= 0 && a < W && b < H && p[b * W + a] > 0.5 && !lab[b * W + a]) { lab[b * W + a] = n; st.push(b * W + a); }
      }
      if (!best || sum > best.sum) best = { sum, c };
    }
    if (!best || best.c.length < 40) return null;
    const pts = [];
    for (const q of best.c) { const x = q % W, y = (q / W) | 0; pts.push([x, y], [x + 1, y], [x, y + 1], [x + 1, y + 1]); }
    const q = hullQuad(pts), I = inv3(M);
    return q && { quad: longFirst(q.map(([x, y]) => hm(I, x * ST - 0.5, y * ST - 0.5))), score: best.sum / best.c.length };
  }
  _raw(f, quad) {
    quad = longFirst(quad);
    const [x, y, w, h] = BOX, M = q2q(quad, [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]);
    warpInto(this.net.input("read"), f, M, RW, RH, w / ((len(quad[0], quad[1]) + len(quad[2], quad[3])) / 2));
    return [this.net.run("read"), M];
  }
  _lines(o) {
    const [x, y, w, h] = BOX, fits = []; let conf = 1;
    for (const [ch, v] of [[10, 0], [11, 0], [12, 1], [13, 1]]) {
      const N = v ? o.W : o.H, m = v ? o.H : o.W, a = v ? y / ST + 5 : x / ST + 6, b = v ? (y + h) / ST - 5 : (x + w) / ST - 6, T = [], P = [], Q = [], Ms = [];
      for (let t = 0; t < m; t++) {
        if (!(t + 0.5 > a && t + 0.5 < b)) continue;
        let top = -1e9, k = 0;
        const z = (i) => (v ? o.at(ch, t, i) : o.at(ch, i, t));
        for (let i = 0; i < N; i++) { const q = z(i); if (q > top) { top = q; k = i; } }
        let all = 0, mass = 0, pos = 0;
        for (let i = 0; i < N; i++) { const e = Math.exp(z(i) - top); all += e; if (Math.abs(i - k) <= 2) { mass += e; pos += e * (i + 0.5); } }
        T.push(t + 0.5); P.push(pos / mass); Ms.push(mass / all); Q.push((mass / all) ** 2 + 1e-3);
      }
      const [k, ok] = fitLine(T, P, Q);
      fits.push(k); conf = Math.min(conf, ok * median(Ms));
    }
    const [[a1, b1], [a2, b2], [c1, d1], [c2, d2]] = fits, X = (a, b, c, d) => { const q = (c * b + d) / (1 - a * c); return [q * ST - 0.5, (a * q + b) * ST - 0.5]; };
    return [[X(a1, b1, c1, d1), X(a1, b1, c2, d2), X(a2, b2, c2, d2), X(a2, b2, c1, d1)], conf];
  }
  read(f, quad, passes = 3) {
    let o, M, I, conf;
    for (let i = 0; i < passes; i++) {
      [o, M] = this._raw(f, quad); I = inv3(M);
      const [qc, cf] = this._lines(o), nq = qc.map((p) => hm(I, p[0], p[1])), old = longFirst(quad), side = len(nq[0], nq[1]);
      if (!nq.flat().every(Number.isFinite) || side < 40) return null;
      for (let j = 0; j < 4; j++) { const a = nq[j], b = nq[(j + 1) % 4], c = nq[(j + 2) % 4]; if ((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]) <= 0) return null; }
      conf = cf; quad = nq;
      if (Math.max(...nq.map((p, j) => Math.max(Math.abs(p[0] - old[j][0]), Math.abs(p[1] - old[j][1])))) / side < 0.012) break;
    }
    return this._decode(f, o, M, I, quad, conf);
  }
  // Touching balls can melt into one spot on the model's map. Where the map says "ball" but none was taken, look for a ball's outline in the picture.
  _split(f, out, o, M, I, med) {
    let R = median(out.balls.map((b) => b.r)); if (R < 3.5) return;
    const P = []; for (let y = 0; y < o.H; y++) for (let x = 0; x < o.W; x++) { const h = sig(o.at(0, y, x)); if (h > 0.2) P.push({ c: hm(I, (x + 0.5) * ST - 0.5, (y + 0.5) * ST - 0.5), h }); }
    const apart = (p) => Math.min(...out.balls.map((b) => len(b.c, p.c)));
    if (!P.some((p) => apart(p) > 1.15 * R)) return;
    const real = out.balls.map((b) => refineBall(f, b.c, R)).filter(Boolean); if (real.length) R = median(real.map((q) => q.r)); // the model's own sizes run large
    const loose = P.filter((p) => apart(p) > 1.25 * R); if (!loose.length) return;
    const fits = new Map(), look = (c) => { const k = Math.round(c[0]) + "," + Math.round(c[1]); if (!fits.has(k)) fits.set(k, refineBall(f, c, R)); return fits.get(k); };
    const clear = (c, skip) => out.balls.every((b) => b === skip || len(b.c, c) > 1.75 * R);
    for (const b of out.balls) { // first put merged spots onto a real ball
      if (Math.min(...loose.map((p) => len(p.c, b.c))) > 3 * R || look(b.c)) continue;
      const q = P.filter((p) => len(p.c, b.c) < 1.2 * R).map((p) => look(p.c)).filter((q) => q && clear(q.c, b)).sort((a, b) => a.rms - b.rms)[0];
      if (q) { b.c = q.c; [b.u, b.v] = hm(M, q.c[0], q.c[1]); }
    }
    for (const p of loose.sort((a, b) => b.h - a.h).slice(0, 40)) {
      if (out.ghost && out.ghost.score > 0.5 && p.h < 0.55 && len(p.c, out.ghost.c) < 0.6 * R && !solid(f, p.c, R)) continue; // the ghost ring, already known
      const q = out.balls.reduce((a, b) => (len(b.c, p.c) < len(a.c, p.c) ? b : a)).c, n = len(p.c, q), d = [(p.c[0] - q[0]) / n, (p.c[1] - q[1]) / n]; if (n < 1.2 * R) continue;
      const t = [...(n < 2.6 * R ? [[q[0] + d[0] * 2.03 * R, q[1] + d[1] * 2.03 * R], [p.c[0] + 0.4 * R * d[0], p.c[1] + 0.4 * R * d[1]]] : []), p.c].map(look).filter((g) => g && clear(g.c) && !hollow(f, g.c, g.r)).sort((a, b) => a.rms - b.rms)[0];
      if (!t) continue;
      const [u, v] = hm(M, t.c[0], t.c[1]), x = Math.max(0, Math.min(o.W - 1, Math.floor((u + 0.5) / ST))), y = Math.max(0, Math.min(o.H - 1, Math.floor((v + 0.5) / ST))), h = sig(o.at(0, y, x)); if (h < 0.2) continue;
      const z = [1, 2, 3, 4].map((k) => o.at(k, y, x)), m = Math.max(...z), e = z.map((q) => Math.exp(q - m)), s = e.reduce((a, b) => a + b), pr = e.map((q) => q / s);
      out.balls.push({ c: t.c, r: R, kind: KINDS[pr.indexOf(Math.max(...pr))], score: h, p: pr, u, v, ur: med });
    }
  }
  _decode(f, o, M, I, quad, conf) {
    const out = { quad, conf, balls: [], pockets: [], ghost: null, aim: null, aimConf: 0 }, clip = (v, a, b) => Math.max(a, Math.min(b, v));
    for (const { x, y, v } of peaks(o, 0, 0.3).list) {
      const cx = (x + clip(o.at(5, y, x), -0.5, 1.5)) * ST - 0.5, cy = (y + clip(o.at(6, y, x), -0.5, 1.5)) * ST - 0.5, r = Math.exp(clip(o.at(7, y, x), -1.5, 3)) * ST;
      if (out.balls.some((g) => (cx - g.u) ** 2 + (cy - g.v) ** 2 < (1.1 * Math.min(r, g.ur)) ** 2)) continue;
      const c = hm(I, cx, cy), a = hm(I, cx + r, cy), b = hm(I, cx, cy + r), z = [1, 2, 3, 4].map((k) => o.at(k, y, x)), t = Math.max(...z), e = z.map((q) => Math.exp(q - t)), s = e.reduce((p, q) => p + q), p = e.map((q) => q / s);
      out.balls.push({ c, r: Math.sqrt(Math.abs((a[0] - c[0]) * (b[1] - c[1]) - (a[1] - c[1]) * (b[0] - c[0]))), kind: KINDS[p.indexOf(Math.max(...p))], score: v, p, u: cx, v: cy, ur: r });
    }
    for (const [ch, name, thr] of [[8, "ghost", 0.35], [9, "pockets", 0.3]]) {
      const { z, list } = peaks(o, ch, thr), got = [];
      for (const { x, y, v } of list) {
        let s = 0, sx = 0, sy = 0;
        for (let b = Math.max(0, y - 1); b <= Math.min(o.H - 1, y + 1); b++) for (let a = Math.max(0, x - 1); a <= Math.min(o.W - 1, x + 1); a++) { const q = z[b * o.W + a]; s += q; sx += q * (a + 0.5); sy += q * (b + 0.5); }
        got.push({ c: hm(I, (sx / s) * ST - 0.5, (sy / s) * ST - 0.5), score: v });
      }
      if (name === "ghost") out.ghost = got[0] || null; else out.pockets = got.slice(0, 6);
    }
    // printed spots are smaller than the balls; a game's own ghost ring isn't a ball
    const med = median(out.balls.map((b) => b.ur)), gh = out.ghost;
    out.balls = out.balls.filter((b) => b.ur > 0.72 * med && !(b.score < 0.6 && hollow(f, b.c, b.r)) && !(gh && b.score < 0.55 && b.score < gh.score + 0.15 && len(b.c, gh.c) < 0.5 * b.r && !solid(f, b.c, b.r)));
    if (out.balls.length) this._split(f, out, o, M, I, med);
    const cues = out.balls.filter((b) => b.kind === "cue"), cueish = (b) => b.p[0] * b.score + 0.5 * white(f, b.c, b.r); let cue = cues.sort((a, b) => cueish(b) - cueish(a))[0];
    for (const b of cues) if (b !== cue) { const q = b.p.slice(1); b.kind = KINDS[1 + q.indexOf(Math.max(...q))]; }
    if (!cue && out.balls.length) {
      const l = out.balls.reduce((a, b) => (b.p[0] > a.p[0] ? b : a)), pale = out.balls.filter((b) => white(f, b.c, b.r)), r = median(out.balls.map((b) => b.r));
      if (l.p[0] > 0.25) cue = l;
      else if (gh && gh.score > 0.5 && white(f, gh.c, r)) { // touching shot: the ghost ring is drawn over the cue ball
        out.balls = out.balls.filter((b) => len(b.c, gh.c) > 0.7 * b.r);
        const q = hm(M, gh.c[0], gh.c[1]);
        out.balls.push((cue = { c: gh.c, r, score: gh.score, p: [1, 0, 0, 0], u: q[0], v: q[1], ur: med }));
      } else if (pale.length === 1) cue = pale[0];
      else if (!pale.length) { // a cream cue ball: clearly the palest of them
        const v = out.balls.map((b) => [palest(f, b.c, b.r), b]).sort((a, b) => b[0] - a[0]);
        if (v[0][1].p[0] > 0.05 && v[0][0] > 110 && v[0][0] > 1.35 * (v[1] ? v[1][0] : 0)) cue = v[0][1];
      }
      if (cue) cue.kind = "cue";
    }
    if (cue) {
      if (plainRim(f, cue.c, cue.r) < 0.75) { // is there a ball that's white all over instead?
        const k = out.balls.filter((b) => b !== cue && white(f, b.c, b.r)).map((b) => [plainRim(f, b.c, b.r), b]).sort((a, b) => b[0] - a[0])[0];
        if (k && k[0] > 0.9) { const q = cue.p.slice(1); cue.kind = KINDS[1 + q.indexOf(Math.max(...q))]; cue = k[1]; cue.kind = "cue"; }
      }
      out.balls = out.balls.filter((b) => b === cue || b.score > 0.7 || !handle(f, cue.c, b.c, cue.r));
      const cx = (cue.u + 0.5) / ST, cy = (cue.v + 0.5) / ST, r = Math.max(1.2, cue.ur / ST); let n = 0, seen = 0, vx = 0, vy = 0;
      for (let y = Math.max(0, Math.floor(cy - r - 1)); y < Math.min(o.H, cy + r + 1); y++) for (let x = Math.max(0, Math.floor(cx - r - 1)); x < Math.min(o.W, cx + r + 1); x++)
        if ((x + 0.5 - cx) ** 2 + (y + 0.5 - cy) ** 2 <= r * r) { n++; seen += sig(o.at(16, y, x)); vx += o.at(14, y, x); vy += o.at(15, y, x); }
      const t = hyp(vx, vy);
      if (n && t > 1e-6) { const a = hm(I, cue.u + (3 * vx) / t, cue.v + (3 * vy) / t), b = hm(I, cue.u - (3 * vx) / t, cue.v - (3 * vy) / t); out.aim = Math.atan2(a[1] - b[1], a[0] - b[0]); out.aimConf = seen / n;
        if (gh && gh.score > 0.45) { const q = Math.atan2(gh.c[1] - cue.c[1], gh.c[0] - cue.c[0]), e = q - out.aim; if (len(gh.c, cue.c) > 2.5 * cue.r && Math.abs(Math.atan2(Math.sin(e), Math.cos(e))) < 0.6) { out.aim = q; out.aimConf = Math.max(out.aimConf, gh.score); } } // the game's ghost ball pins it down
        if (out.aimConf > 0.4) {
          const bed = [[], [], []]; for (let y = 0; y < 8; y++) for (let x = 0; x < 12; x++) { const c = hm(I, ((x + 0.5) / 12) * o.W * ST, ((y + 0.5) / 8) * o.H * ST), q = (Math.max(0, Math.min(f.h - 1, Math.round(c[1]))) * f.w + Math.max(0, Math.min(f.w - 1, Math.round(c[0])))) * 4; for (let k = 0; k < 3; k++) bed[k].push(f.data[q + k]); }
          const m = bed.map(median); out.balls = out.balls.filter((b) => b === cue || b.score > 0.78 || !stickEnd(f, cue.c, b.c, b.r, out.aim, m));
        }
      }
    }
    out.cue = cue || null;
    return out;
  }
}
