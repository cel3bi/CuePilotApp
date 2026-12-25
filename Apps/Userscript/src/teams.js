// Two-colour sets (red/yellow and the like). Mirrors cuepilot/teams.py.
const STANDARD = { solids: "Solids", stripes: "Stripes" };
function ballColour(f, c, r) {
  const q = [];
  for (let y = Math.max(0, Math.floor(c[1] - r)); y <= Math.min(f.h - 1, c[1] + r); y++) for (let x = Math.max(0, Math.floor(c[0] - r)); x <= Math.min(f.w - 1, c[0] + r); x++)
    if ((x - c[0]) ** 2 + (y - c[1]) ** 2 <= (0.75 * r) ** 2) { const p = (y * f.w + x) * 4; q.push([f.data[p], f.data[p + 1], f.data[p + 2]]); }
  if (q.length < 3) return [0, 0, 0];
  q.sort((a, b) => a[0] + a[1] + a[2] - b[0] - b[1] - b[2]); q.length = Math.ceil(q.length * 0.8); // ignore the highlight
  return [0, 1, 2].map((k) => median(q.map((p) => p[k])));
}
function labOf(c) {
  const [r, g, b] = c.map((v) => { v /= 255; return v > 0.04045 ? ((v + 0.055) / 1.055) ** 2.4 : v / 12.92; }), t = (v) => (v > 0.008856 ? Math.cbrt(v) : 7.787 * v + 16 / 116);
  const x = t((0.412453 * r + 0.35758 * g + 0.180423 * b) / 0.950456), y0 = 0.212671 * r + 0.71516 * g + 0.072169 * b, y = t(y0), z = t((0.019334 * r + 0.119193 * g + 0.950227 * b) / 1.088754);
  return [0.5 * (y0 > 0.008856 ? 116 * y - 16 : 903.3 * y0), 500 * (x - y), 200 * (y - z)];
}
function colourName([r, g, b]) {
  const v = Math.max(r, g, b), d = v - Math.min(r, g, b), s = v ? (255 * d) / v : 0;
  if (v < 45) return "Black";
  if (s < 50) return v > 170 ? "White" : "Grey";
  let h = v === r ? (60 * (g - b)) / d : v === g ? 120 + (60 * (b - r)) / d : 240 + (60 * (r - g)) / d; h = (h < 0 ? h + 360 : h) / 2;
  return [[12, "Red"], [22, "Orange"], [38, "Yellow"], [85, "Green"], [100, "Cyan"], [130, "Blue"], [155, "Purple"], [172, "Pink"], [181, "Red"]].find((q) => h < q[0])[1];
}
class Teams {
  constructor() { this.pair = null; this.names = STANDARD; this.standard = 0; }
  // kinds per ball, with two-colour sets mapped onto solid / stripe
  kinds(f, balls) {
    const out = balls.map((b) => b.kind), ids = out.map((k, i) => (k === "solid" || k === "stripe" ? i : -1)).filter((i) => i >= 0);
    if (!ids.length || this.standard >= 5) return out;
    const col = ids.map((i) => ballColour(f, balls[i].c, balls[i].r || balls[i].mr)), lab = col.map(labOf), d3 = (a, b) => hyp(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
    if (!this.pair && ids.some((i) => out[i] === "stripe")) this.standard++; // a normal set; be sure after a few looks
    else if (!this.pair && lab.length >= 3) {
      const a = lab[0], b = lab.reduce((p, q) => (d3(q, a) > d3(p, a) ? q : p)), s = lab.map((q) => (d3(q, a) <= d3(q, b) ? 0 : 1)), n1 = s.filter(Boolean).length;
      if (n1) {
        const pick = (arr, k) => arr.filter((_, i) => s[i] === k), mid = (arr) => [0, 1, 2].map((c) => median(arr.map((q) => q[c]))), cs = [0, 1].map((k) => mid(pick(lab, k)));
        const spread = Math.max(...lab.map((q, i) => d3(q, cs[s[i]]))), nm = [0, 1].map((k) => colourName(mid(pick(col, k))));
        if (spread < 14 && d3(cs[0], cs[1]) > 30 && Math.max(n1, lab.length - n1) >= 2) {
          if (nm[0] !== nm[1] && !nm.includes("White")) { const o = nm[0] < nm[1] ? [0, 1] : [1, 0]; this.pair = o.map((k) => cs[k]); this.names = { solids: nm[o[0]], stripes: nm[o[1]] }; }
        }
      }
    }
    if (this.pair) ids.forEach((i, k) => { out[i] = d3(lab[k], this.pair[0]) <= d3(lab[k], this.pair[1]) ? "solid" : "stripe"; });
    return out;
  }
}
