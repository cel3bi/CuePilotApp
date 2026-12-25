// Line model and shot advisor. Mirrors cuepilot/geometry.py and advisor.py;
// test/shots.mjs checks both against the same cases.
const POCKETS = ["tl", "tc", "tr", "br", "bc", "bl"], EPS = 1e-6;

const CLEAR = 0.65; // a ball drops if its centre passes this many radii clear of both cushion ends
// where the cushion ends if the hole, centred off outside the nose line, is what cuts it off
function tipFromHole(hole, off, R) { return Math.sqrt(Math.max(hole * hole - off * off, (0.8 * R) ** 2)); }
function defaultPockets(L, W, R) {
  const c = 0.45 * R, s = 0.7 * R, at = { tl: [-c, -c], tc: [L / 2, -s], tr: [L + c, -c], br: [L + c, W + c], bc: [L / 2, W + s], bl: [-c, W + c] };
  return POCKETS.map((id) => { const side = id[1] === "c", hole = (side ? 1.7 : 1.95) * R; return { id, c: at[id], hole, tip: tipFromHole(hole, side ? s : c, R), seen: false }; });
}
class Table {
  constructor(quad, Rpx) {
    this.quad = longFirst(quad);
    const q = this.quad;
    this.L = (len(q[0], q[1]) + len(q[2], q[3])) / 2; this.W = (len(q[1], q[2]) + len(q[3], q[0])) / 2;
    this.H = q2q([[0, 0], [this.L, 0], [this.L, this.W], [0, this.W]], q); this.I = inv3(this.H);
    this.setR(Rpx || this.L / 45); this.inset = null; this.contact = null; this.rebound = null;
  }
  setR(px) { this.R = px / this.scale(this.L / 2, this.W / 2); this.pockets = defaultPockets(this.L, this.W, this.R); }
  img(p) { return hm(this.H, p[0], p[1]); }
  tab(p) { return hm(this.I, p[0], p[1]); }
  jaws(p) { // the two cushion ends either side of a pocket
    const y = p.id[0] === "t" ? 0 : this.W, k = p.id[1];
    return k === "c" ? [[this.L / 2 - p.tip, y], [this.L / 2 + p.tip, y]] : [[k === "l" ? p.tip : this.L - p.tip, y], [k === "l" ? 0 : this.L, y ? y - p.tip : p.tip]];
  }
  scale(x, y) { const o = hm(this.H, x, y); return (len(hm(this.H, x + 1, y), o) + len(hm(this.H, x, y + 1), o)) / 2; }
}
function rayCircle(px, py, dx, dy, c, r, slack = 0) { // a start inside counts as 0 if it heads in
  const fx = px - c[0], fy = py - c[1], b = fx * dx + fy * dy, cc = fx * fx + fy * fy - r * r;
  if (cc <= 0) return b < -1e-9 - slack ? 0 : Infinity;
  const q = b * b - cc;
  if (q < 0) return Infinity;
  const t = -b - Math.sqrt(q);
  return t > EPS ? t : Infinity;
}
function gate(p, d, a, b, clear) { // distance to where the path goes out between cushion ends a and b with room on both sides
  const u = d[0] * (a[1] - p[1]) - d[1] * (a[0] - p[0]), v = d[0] * (b[1] - p[1]) - d[1] * (b[0] - p[0]);
  if (u * v >= 0 || Math.min(Math.abs(u), Math.abs(v)) < clear) return Infinity;
  const ex = b[0] - a[0], ey = b[1] - a[1], t = ((a[0] - p[0]) * ey - (a[1] - p[1]) * ex) / (d[0] * ey - d[1] * ex);
  return t > EPS ? t : Infinity;
}
function trace(T, start, dir, balls, maxB = 3, maxLen = 3 * T.L) {
  const ins = T.inset ?? T.R, D = T.contact ?? 2 * T.R, keep = T.rebound ?? 1, n = hyp(dir[0], dir[1]);
  let p = [start[0], start[1]], d = [dir[0] / n, dir[1] / n], left = maxLen, b = 0;
  const pts = [p], hi = [T.L - ins, T.W - ins], gates = T.pockets.map((k) => T.jaws(k));
  if (!(n > EPS)) return { pts, end: "length", bounces: 0 };
  for (let guard = 0; guard < maxB + 2; guard++) {
    let t = left, kind = "length", k = -1;
    for (let i = 0; i < balls.length; i++) { const q = rayCircle(p[0], p[1], d[0], d[1], balls[i], D, 0.01 * D); if (q < t) { t = q; kind = "ball"; k = i; } }
    let tw = Infinity, ax = [];
    for (const a of [0, 1]) {
      if (Math.abs(d[a]) <= EPS) continue;
      const q = Math.max(0, ((d[a] > 0 ? hi[a] : ins) - p[a]) / d[a]);
      if (q < tw - 1e-9) { tw = q; ax = [a]; } else if (Math.abs(q - tw) <= 1e-9) ax.push(a);
    }
    if (tw < t) { t = tw; kind = "wall"; }
    for (let i = 0; i < gates.length; i++) { const q = gate(p, d, ...gates[i], CLEAR * T.R); if (q < tw + 2.5 * T.R && Math.min(q, tw) <= t) { t = Math.min(q, tw); kind = "pocket"; k = i; } } // no long slides along the cushion
    const q = [p[0] + d[0] * t, p[1] + d[1] * t];
    pts.push(q);
    if (kind === "ball") return { pts, end: "ball", hit: k, ghost: q, bounces: b, dir: d };
    if (kind === "pocket") { pts.push(T.pockets[k].c); return { pts, end: "pocket", pocket: T.pockets[k].id, bounces: b }; }
    if (kind === "length" || b >= maxB) return { pts, end: kind === "length" ? "length" : "bounces", bounces: b };
    d = d.slice(); for (const a of ax) d[a] *= -keep; const z = hyp(d[0], d[1]); d = [d[0] / z, d[1] / z];
    left -= t; b++; p = q;
  }
  return { pts, end: "bounces", bounces: b };
}
function predict(T, cue, aim, balls, cueB = 3, objB = 2) {
  const c = trace(T, cue, aim, balls, cueB), out = { cue: c };
  if (c.end !== "ball") return out;
  const g = c.ghost, o = balls[c.hit], m = len(o, g), n = [(o[0] - g[0]) / m, (o[1] - g[1]) / m], v = c.dir;
  const rest = balls.filter((_, i) => i !== c.hit), dot = v[0] * n[0] + v[1] * n[1], tx = v[0] - dot * n[0], ty = v[1] - dot * n[1], tn = hyp(tx, ty);
  out.ghost = g; out.target = c.hit; out.cut = (Math.acos(Math.max(-1, Math.min(1, dot))) * 180) / Math.PI;
  out.object = trace(T, o, n, rest, objB);
  if (tn > 0.02) out.after = trace(T, g, [tx / tn, ty / tn], rest.concat([o]), 1, 0.3 * T.L * tn);
  return out;
}
function legal(kinds, side) {
  const cnt = (k) => kinds.filter((q) => q === k).length, left = { solids: cnt("solid"), stripes: cnt("stripe"), eight: cnt("eight") }, all = (f) => kinds.map((k, i) => (f(k) ? i : -1)).filter((i) => i >= 0);
  if (side === "any") return [all(() => true), left];
  const a = side === "open" ? all((k) => k === "solid" || k === "stripe") : all((k) => k === side.slice(0, -1));
  return [a.length ? a : all((k) => k === "eight"), left];
}
function clear(a, b, balls, skip, gap) {
  const dx = b[0] - a[0], dy = b[1] - a[1], n = hyp(dx, dy);
  if (n < 1e-9) return true;
  return balls.every((p, i) => { if (i === skip) return true; const rx = p[0] - a[0], ry = p[1] - a[1], t = Math.max(0, Math.min(n, (rx * dx + ry * dy) / n)); return hyp(rx - (t * dx) / n, ry - (t * dy) / n) >= gap; });
}
const DEG = 180 / Math.PI, wrap = (a) => Math.atan2(Math.sin(a), Math.cos(a)), acosd = (v) => Math.acos(Math.max(-1, Math.min(1, v))) * DEG;
function findShots(T, cue, balls, targets, banks = true, limit = 8) {
  const { L, W, R } = T, D = T.contact ?? 2 * R, ins = T.inset ?? R, gap = 1.98 * R, out = [], jaw = (p) => T.jaws(p);
  const consider = (i, pk, goal, half, n, maxIn, mouth, rail, via) => {
    const b = balls[i], d2 = len(goal, b); if (d2 < 1e-6) return;
    const u = [(goal[0] - b[0]) / d2, (goal[1] - b[1]) / d2], g = [b[0] - D * u[0], b[1] - D * u[1]];
    if (!(g[0] >= 0.9 * R && g[0] <= L - 0.9 * R && g[1] >= 0.9 * R && g[1] <= W - 0.9 * R)) return;
    const d1 = len(g, cue); if (d1 < 1e-6) return;
    const v = [(g[0] - cue[0]) / d1, (g[1] - cue[1]) / d1], cut = acosd(v[0] * u[0] + v[1] * u[1]);
    if (cut > 80 || !clear(cue, g, balls, i, gap)) return;
    let k = 1;
    if (!via) { if ((acosd(-(u[0] * n[0] + u[1] * n[1])) > maxIn && d2 > 3 * R) || !clear(b, goal, balls, i, gap)) return; } else {
      const h = via(b, u); if (!h || !clear(b, h, balls, i, gap) || !clear(h, mouth, balls, i, gap)) return;
      const w = [mouth[0] - h[0], mouth[1] - h[1]]; if (acosd(-(w[0] * n[0] + w[1] * n[1]) / Math.max(hyp(...w), 1e-9)) > maxIn) return;
      k = 0.6;
    }
    out.push({ target: i, pocket: pk.id, ghost: g, angle: Math.atan2(v[1], v[0]), cut, margin: (k * Math.atan2(half, d2) * D * Math.cos(cut / DEG)) / d1 * DEG, rail: rail || null });
  };
  for (const pk of T.pockets) {
    const [e, g] = jaw(pk), side = pk.id[1] === "c", s2 = Math.SQRT1_2, up = pk.id[0] === "t" ? 1 : -1, n = side ? [0, up] : [pk.id[1] === "l" ? s2 : -s2, s2 * up], maxIn = side ? 62 : 50, c = [(e[0] + g[0]) / 2, (e[1] + g[1]) / 2], half = Math.max(0.2 * R, len(e, g) / 2 - CLEAR * R);
    for (const i of targets) {
      consider(i, pk, c, half, n, maxIn, c);
      if (banks) for (const [rail, ax, pos] of [["t", 1, ins], ["b", 1, W - ins], ["l", 0, ins], ["r", 0, L - ins]]) {
        if (Math.abs(c[ax] - pos) < 3 * R) continue;
        const m = c.slice(); m[ax] = pos + (pos - c[ax]) / (T.rebound ?? 1); // the pocket's mirror image, as this cushion sees it
        consider(i, pk, m, half, n, maxIn, c, rail, (b, u) => { if (Math.abs(u[ax]) < 1e-6) return null; const t = (pos - b[ax]) / u[ax], h = [b[0] + t * u[0], b[1] + t * u[1]], o = 1 - ax; return t > 0 && h[o] > 2.5 * R && h[o] < (o ? W : L) - 2.5 * R ? h : null; });
      }
    }
  }
  out.sort((a, b) => b.margin - a.margin);
  const kept = []; // under 0.03 degrees to spare is finer than a mouse can aim
  for (const s of out.slice(0, 2 * limit + 4)) { if (kept.length >= limit) break; if (settle(T, cue, balls, s) && s.margin >= 0.03) kept.push(s); }
  return kept.sort((a, b) => b.rank - a.rank);
}
// play the shot, find the aim window that still pots it, and centre on that
function settle(T, cue, balls, s) {
  const pots = (a) => { const p = predict(T, cue, [Math.cos(a), Math.sin(a)], balls, 3, 1); return p.target === s.target && p.cue.bounces === 0 && p.object.pocket === s.pocket && p.object.bounces === (s.rail ? 1 : 0); };
  if (!pots(s.angle)) return false;
  const e = [-1, 1].map((g) => { let lo = 0, hi = 0.05 / DEG; while (hi < 6 / DEG && pots(s.angle + g * hi)) { lo = hi; hi *= 2; } for (let i = 0; i < 7; i++) { const m = (lo + hi) / 2; if (pots(s.angle + g * m)) lo = m; else hi = m; } return g * lo; });
  s.angle += (e[0] + e[1]) / 2; s.margin = ((e[1] - e[0]) * DEG) / 2 * (s.rail ? 0.6 : 1);
  const D = T.contact ?? 2 * T.R, was = T.contact;
  T.contact = 0.95 * D; const late = pots(s.angle); T.contact = was; // many games only notice a hit once the balls overlap a little: a pot that wouldn't survive that counts for less
  const d = [Math.cos(s.angle), Math.sin(s.angle)], b = balls[s.target], fx = cue[0] - b[0], fy = cue[1] - b[1], q = fx * d[0] + fy * d[1], t = -q - Math.sqrt(Math.max(0, q * q - fx * fx - fy * fy + D * D));
  s.ghost = [cue[0] + t * d[0], cue[1] + t * d[1]];
  // up close, being a hair off on where the balls are (0.03 radii) matters more than the aim (0.15 degrees)
  s.rank = (s.margin * (late ? 1 : 0.25)) / Math.hypot(1, ((0.03 * T.R) / Math.max(len(s.ghost, cue), 1e-6)) * DEG / 0.15);
  const m = Math.max(1e-9, len(b, s.ghost)); s.cut = acosd((d[0] * (b[0] - s.ghost[0]) + d[1] * (b[1] - s.ghost[1])) / m);
  return s.margin > 0.02;
}
function advise(T, cue, balls, kinds, side, aim, shots) {
  const [ok, left] = legal(kinds, side), out = { legal: ok, left, shots: shots || findShots(T, cue, balls, ok), status: "none", turn: null, shot: null };
  if (!aim) return out;
  const p = (out.shot = predict(T, cue, aim, balls));
  out.status = p.cue.end === "pocket" || p.after?.end === "pocket" ? "scratch" : p.target === undefined ? "miss" : !ok.includes(p.target) ? "wrong ball" : p.object.pocket ? "pot" : "miss";
  if (out.shots.length) {
    const a = Math.atan2(aim[1], aim[0]), off = (s) => Math.abs(wrap(s.angle - a)) * DEG, near = out.shots.filter((s) => s.rank >= 0.6 * out.shots[0].rank).sort((x, y) => off(x) - off(y))[0];
    if (off(near) < 6) out.shots = [near, ...out.shots.filter((s) => s !== near)];
    out.turn = wrap(out.shots[0].angle - a) * DEG;
  }
  return out;
}
