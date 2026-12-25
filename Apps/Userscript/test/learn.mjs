// node test/learn.mjs: play made-up shots in a game with odd cushions; the learner must find its numbers
import fs from "node:fs";
const rd = (p) => fs.readFileSync(new URL(p, import.meta.url), "utf8");
const m = new Function(rd("../src/boardnet.js") + rd("../src/shots.js") + rd("../src/learn.js") + "\nreturn { Table, trace, predict, ShotObserver };")();
const med = (v) => v.sort((a, b) => a - b)[v.length >> 1];
let seed = 5; const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647), got = { inset: [], contact: [], rebound: [] };
const T = new m.Table([[100, 80], [1100, 80], [1100, 580], [100, 580]], 14), real = { inset: 1.25, contact: 2.08, rebound: 0.82 };
const walk = (pts, step) => { const o = []; let left = 0; for (let i = 1; i < pts.length; i++) { const [a, b] = [pts[i - 1], pts[i]], n = Math.hypot(b[0] - a[0], b[1] - a[1]); let t = left; for (; t < n; t += step) o.push([a[0] + ((b[0] - a[0]) * t) / n, a[1] + ((b[1] - a[1]) * t) / n]); left = t - n; } return o; };
for (let k = 0; k < 60; k++) {
  const cue = [200 + 250 * rnd(), 100 + 300 * rnd()], ball = [600 + 250 * rnd(), 100 + 300 * rnd()], direct = k % 2, a = direct ? Math.atan2(ball[1] - cue[1], ball[0] - cue[0]) + 0.11 * (rnd() - 0.5) : 2 * Math.PI * rnd();
  T.inset = real.inset * T.R; T.contact = real.contact * T.R; T.rebound = real.rebound;
  const p = m.predict(T, cue, [Math.cos(a), Math.sin(a)], [ball], 2, 1), c = walk(p.cue.pts.slice(0, p.cue.end === "pocket" ? -1 : undefined), 22), b = p.object ? walk(p.object.pts, 20) : [], ob = new m.ShotObserver(), noise = () => (rnd() - 0.5) * 0.5, see = (q) => T.img([q[0] + noise(), q[1] + noise()]);
  T.inset = T.contact = T.rebound = null;
  ob.feed(T, see(cue), [see(ball)], a);
  let r = null; for (let i = 1; i < c.length + b.length + 20 && !r; i++) r = ob.feed(T, i < c.length ? see(c[i]) : T.img(c[c.length - 1]), [i < c.length || !b.length ? T.img(ball) : see(b[Math.min(b.length - 1, i - c.length)])], null);
  if (r) for (const q in got) got[q].push(...r[q]);
}
let bad = 0; for (const [k, e] of [["inset", 0.04], ["contact", 0.05], ["rebound", 0.02]]) { const v = med(got[k]); console.log(`${k}: ${v.toFixed(3)} from ${got[k].length} (really ${real[k]})`); if (!(Math.abs(v - real[k]) <= e)) bad++; }
process.exitCode = bad ? 1 : 0;
