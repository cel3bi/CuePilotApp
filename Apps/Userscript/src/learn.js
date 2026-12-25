// Learn a game's hidden physics from the shots the player takes: where a ball really turns at the cushion (inset), how
// far apart two balls touch (contact), and how much of its speed into a cushion it keeps (rebound). Ball radii and
// ratios, middle value over shots. Mirrors cuepilot/calibrate.py.
const sub = (a, b) => [a[0] - b[0], a[1] - b[1]], dot2 = (a, b) => a[0] * b[0] + a[1] * b[1];
function lineThrough(P) {
  const m = [0, 1].map((k) => P.reduce((s, p) => s + p[k], 0) / P.length); let a = 0, b = 0, c = 0;
  for (const p of P) { const x = p[0] - m[0], y = p[1] - m[1]; a += x * x; b += x * y; c += y * y; }
  const t = 0.5 * Math.atan2(2 * b, a - c); return [m, [Math.cos(t), Math.sin(t)]];
}
function cross2(c1, d1, c2, d2) { // how far along d1 from c1 and d2 from c2 the lines meet
  const q = d1[1] * d2[0] - d1[0] * d2[1], w = sub(c2, c1); if (Math.abs(q) < 1e-6) return null;
  return [(w[1] * d2[0] - w[0] * d2[1]) / q, (w[1] * d1[0] - w[0] * d1[1]) / q];
}
// Split a ball's track into straight legs: { c, d, a, b }, points a to b. Fast balls are only seen every few ball widths,
// so a leg is only the points that line up, and a turn falls between two of them. first: the first leg's direction, if known.
function legsOf(p, first, off, reach) {
  const out = [], n = p.length; let i = 0;
  while (i < n - 1) {
    const known = i === 0 && first; let c = p[i], d = known ? first : null, k = i + 1;
    for (; k < n; k++) {
      if (known) { const q = sub(p[k], c); if (Math.abs(q[0] * d[1] - q[1] * d[0]) > off || dot2(q, d) < -off) break; continue; }
      const [m, u] = lineThrough(p.slice(i, k + 1));
      if (p.slice(i, k + 1).some((v) => { const q = sub(v, m); return Math.abs(q[0] * u[1] - q[1] * u[0]) > off; }) || (k > i + 1 && dot2(sub(p[k], p[k - 1]), sub(p[k - 1], p[i])) < -off * off)) break;
      const g = dot2(u, sub(p[k], p[i])) >= 0 ? 1 : -1; c = m; d = [g * u[0], g * u[1]];
    }
    if (d && (known || (k - i >= 3 && len(p[k - 1], p[i]) > reach))) out.push({ c, d, a: i, b: k - 1 });
    i = k > i + 1 || known ? k : i + 1;
  }
  return out;
}
// the middle of what was seen; d while there's too little, or while shots disagree by more than the middle differs from d
// (spin or speed decides it there, and no one number helps)
function settled(seen, d) { if (seen.length < 3) return d; const v = seen.slice(-40), m = median(v); return median(v.map((x) => Math.abs(x - m))) < Math.abs(m - d) ? m : d; }
class ShotObserver {
  constructor() { this.moving = false; this.snap = null; this.track = []; this.around = []; this.objs = []; this.still = 0; }
  feed(T, cueImg, objsImg, aim) { // every fresh reading; what was learned when a shot has finished, else null
    if (!T || !cueImg) return null;
    const cue = T.tab(cueImg), objs = objsImg.map((p) => T.tab(p)), R = T.R;
    if (!this.moving) {
      if (aim !== null) { const a = sub(T.tab([cueImg[0] + 10 * Math.cos(aim), cueImg[1] + 10 * Math.sin(aim)]), cue), n = hyp(a[0], a[1]); this.snap = { cue, objs, aim: [a[0] / n, a[1] / n] }; }
      else if (this.snap && len(cue, this.snap.cue) > 0.6 * R) { this.moving = true; this.track = [this.snap.cue, cue]; this.around = [this.snap.objs, objs]; this.objs = this.snap.objs.map((o) => [o]); this.still = 0; }
      return null;
    }
    const f = this.track.push(cue) - 1; this.around.push(objs);
    for (const t of this.objs) {
      if (!objs.length) break;
      const was = t[t.length - 1], o = objs.reduce((a, b) => (len(b, was) < len(a, was) ? b : a));
      if (len(o, was) < 6 * R && len(o, cue) > 1.2 * R) t.push(o);
    }
    this.still = len(this.track[f], this.track[f - 1]) > 0.05 * R ? 0 : this.still + 1;
    if (this.still < 8 && this.track.length <= 900 && !(this.still >= 2 && aim !== null)) return null;
    const got = this._solve(T); this.moving = false; this.snap = null; return got;
  }
  _solve(T) {
    const { R, L, W } = T, tr = this.track, { cue, objs, aim } = this.snap, out = { inset: [], contact: [], rebound: [] }, legs = legsOf(tr, aim, 0.12 * R, 2.5 * R);
    for (let k = 1; k < legs.length; k++) { // two straight legs that meet near a cushion
      const A = legs[k - 1], B = legs[k], u = A.d, v = B.d; if (B.a !== A.b + 1 || Math.abs(u[1] * v[0] - u[0] * v[1]) < 0.15) continue;
      const t = cross2(A.c, u, B.c, v), p = [A.c[0] + t[0] * u[0], A.c[1] + t[0] * u[1]];
      if (dot2(sub(p, tr[A.b]), u) < -0.15 * R || dot2(sub(tr[B.a], p), v) < -0.15 * R) continue; // it turned after one leg's last point and before the next one's first
      const far = [p[0], L - p[0], p[1], W - p[1]], d = Math.min(...far), side = far.indexOf(d), a = side < 2 ? 0 : 1, o = 1 - a, g = side % 2 ? -1 : 1;
      if (!(d > 0.5 * R && d < 2 * R) || u[a] * g > -0.2 || v[a] * g < 0.1 || u[o] * v[o] < 0) continue;
      if (T.pockets.some((q) => len(q.c, p) < 3.5 * R) || this.around.slice(Math.max(0, A.b - 1), B.a + 1).some((q) => q.some((b) => len(b, p) < 3 * R))) continue; // a pocket corner or another ball may have turned it
      out.inset.push(d / R);
      if (Math.min(Math.abs(u[o]), Math.abs(v[o])) > 0.2) { const q = Math.abs(v[a] / v[o]) / Math.abs(u[a] / u[o]); if (q > 0.3 && q < 1.6) out.rebound.push(q); }
    }
    let hit = null; // the first ball on the aim line, and the way it left
    objs.forEach((b, i) => { const q = sub(b, cue), s = Math.abs(q[0] * aim[1] - q[1] * aim[0]), x = dot2(q, aim); if (x > 0 && s < 2.4 * R) { const t = x - Math.sqrt(Math.max(5.76 * R * R - s * s, 0)); if (!hit || t < hit.t) hit = { t, i }; } });
    if (hit) {
      const b = objs[hit.i], path = this.objs[hit.i], k = path.findIndex((q) => len(q, b) > 0.5 * R), rest = path.filter((q) => len(q, b) > 0.5 * R);
      const go = k >= 0 && rest.length >= 3 ? legsOf([b, ...path.slice(k)], null, 0.1 * R, 3 * R)[0] : null;
      if (go && go.a === 0 && go.b >= 3 && Math.abs(aim[0] * go.d[1] - aim[1] * go.d[0]) > 0.25 && dot2(aim, go.d) > 0) {
        const t = cross2(cue, aim, b, go.d), D = -t[1], g = [cue[0] + t[0] * aim[0], cue[1] + t[0] * aim[1]];
        if (t[0] > 0 && Math.min(g[0], L - g[0], g[1], W - g[1]) > 0.8 * R && D > 1.6 * R && D < 2.5 * R) out.contact.push(D / R);
      }
    }
    return out;
  }
}
