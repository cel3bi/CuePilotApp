// node test/shots.mjs: browser line model and advisor vs the Windows app's
import fs from "node:fs";
const rd = (p) => fs.readFileSync(new URL(p, import.meta.url), "utf8");
const m = new Function(rd("../src/boardnet.js") + rd("../src/shots.js") + "\nreturn { Table, advise };")();
let bad = 0, n = 0;
const near = (a, b, e, what) => { n++; if (!(Math.abs(a - b) <= e)) { bad++; if (bad < 10) console.log("differs:", what, a, b); } };
JSON.parse(rd("./shots.json")).forEach((c, k) => {
  const T = new m.Table(c.quad, c.R); T.inset = c.inset; T.contact = c.contact; T.rebound = c.rebound; T.pockets.forEach((q, i) => { q.tip = c.tips[i]; });
  const a = m.advise(T, c.cue, c.balls, c.kinds, c.side, [Math.cos(c.aim), Math.sin(c.aim)]);
  if (a.status !== c.status || JSON.stringify(a.legal) !== JSON.stringify(c.legal) || (a.shot.target ?? null) !== c.target || a.shots.length !== c.shots.length) { bad++; console.log("case", k, a.status, c.status, a.shots.length, c.shots.length); }
  c.cue_path.forEach((p, i) => { near(a.shot.cue.pts[i][0], p[0], 1e-3, "cue x"); near(a.shot.cue.pts[i][1], p[1], 1e-3, "cue y"); });
  (c.object_path || []).forEach((p, i) => { near(a.shot.object.pts[i][0], p[0], 0.01, "obj x"); near(a.shot.object.pts[i][1], p[1], 0.01, "obj y"); });
  c.shots.forEach((s, i) => { const q = a.shots[i]; if (!q) return; near(q.angle, s.angle, 1e-3, `case ${k} shot ${i}`); near(q.margin, s.margin, 0.02, "margin"); });
  if (c.turn !== null) near(a.turn, c.turn, 0.05, "turn");
});
console.log(`${n} values checked, ${bad} differ`); process.exitCode = bad ? 1 : 0;
// the files are joined into one script: a function named twice would silently replace the first
const names = ["boardnet", "shots", "vision", "teams", "learn", "engine"].flatMap((f) => [...rd(`../src/${f}.js`).matchAll(/^function (\w+)/gm)].map((q) => q[1])), twice = names.filter((q, i) => names.indexOf(q) !== i);
if (twice.length) { console.log("named twice:", twice.join(", ")); process.exitCode = 1; }
