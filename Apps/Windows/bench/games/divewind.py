"""DiveWind/billiards (MIT): 2D canvas table with shaded rolling balls, metre-exact tables, several cloth colours.

Everything is read from window.BPG (table, balls, aim, renderer); the shot is played on a clone of the game's own Sim.
"""
from __future__ import annotations

import math

import numpy as np

from . import common as c

LAYOUT = r"""
(a) => {
  const G = window.BPG, sim = G.sim;
  sim.stopAll();
  sim.balls.forEach((b, i) => { b.x = a.pos[i][0]; b.y = a.pos[i][1]; b.on = !!a.pos[i][2]; b.pocket = b.on ? -1 : 0; b.off = false; });
  G.rules.bih = null;
  Object.assign(G.aim, {ang: a.ang, power: a.power, a: 0, b: 0, elev: 0});
}
"""
STATE = r"""
() => {
  const G = window.BPG, r = G.ren, t = r.t;
  return {phase: G.phase, ids: G.sim.balls.map(b => b.id), balls: G.sim.balls.map(b => [b.x, b.y, b.on]), ang: G.aim.ang,
          s: r.s, o: r.w2s(0, 0), ex: r.w2s(1, 0), ey: r.w2s(0, 1), portrait: r.portrait, dpr: r.dpr,
          L: t.L, W: t.W, R: t.R, kind: t.kind, pockets: t.pockets.map(p => [p.x, p.y, p.r])};
}
"""
SIM = r"""
(a) => {
  const G = window.BPG, s = G.sim.clone(), cue = s.get(0), at = s.balls.map(b => [b.x, b.y]);
  let k = 0, hit = null, obj = null, next = null, pot = null; const cush = [];
  const ev = {hit: (x, y) => { if (hit === null && (x === cue || y === cue)) { hit = k; obj = x === cue ? y : x; }
                               else if (hit !== null && next === null && (x === obj || y === obj) && k > hit) next = k; },
              cush: (b) => { if (b === cue && cush[cush.length - 1] !== k) cush.push(k); else if (b === obj && next === null) next = k; },
              pot: (b) => { if (b === cue && pot === null) pot = k; else if (b === obj && next === null) next = k; }};
  s.strike(cue, G.aim.ang, a.v, 0, 0, 0);
  const path = [[cue.x, cue.y]], op = [];
  while (k < a.max) { k++; s.step(a.dt, ev); path.push([cue.x, cue.y]); if (hit !== null) op.push([obj.x, obj.y]); if (next !== null || pot !== null || !s.moving()) break; }
  return {path, hit, obj: obj ? s.balls.indexOf(obj) : null, obj_at: obj ? at[s.balls.indexOf(obj)] : null, obj_path: op, obj_next: next, cush, pot};
}
"""


class DiveWind(c.Bed):
    name = "divewind"
    folder = "DiveWind_billiards"

    def configs(self):
        return [(1280, 720, 1.0, {"type": "eight", "table": "cn", "cloth": "auto"}),
                (1600, 900, 1.0, {"type": "snooker", "table": "cn", "cloth": "auto"}),
                (1920, 1080, 1.0, {"type": "nine", "table": "wpa", "cloth": "#8a2030"}),
                (1366, 768, 1.25, {"type": "eight", "table": "wpa", "cloth": "#1d7a3a"}),
                (800, 1280, 1.0, {"type": "eight", "table": "cn", "cloth": "#1f6fb8"})]

    def start(self):
        o = self.opts
        self.page.add_init_script("localStorage.setItem('bp_opts', JSON.stringify(%s)); localStorage.setItem('bp_guide', '1');"
                                  % c.json.dumps({"type": o["type"], "table": o["table"], "cloth": o["cloth"], "mode": "two"}))
        self.page.goto(self.server.url + "index.html")
        self.page.wait_for_function("window.BPG")
        self.js("BPG.newGame()")
        self.page.wait_for_timeout(4500)   # start message fades
        st = self.js(STATE)
        self.R, self.hl, self.hw, self.pockets, self.n = st["R"], st["L"] / 2, st["W"] / 2, st["pockets"], len(st["ids"])
        self.ids = st["ids"]
        M = np.array([np.subtract(st["ex"], st["o"]), np.subtract(st["ey"], st["o"])])
        self.k = st["s"] * self.dpr
        self.to_px = lambda p: (np.asarray(st["o"]) + np.asarray(p, float).reshape(-1, 2) @ M) * self.dpr - 0.5

    def place(self, pos, ang, power=0.3):
        self.js(LAYOUT, {"pos": [list(p) for p in pos], "ang": ang, "power": power})
        self.page.wait_for_timeout(200)

    def ball_kind(self, i):
        id_ = self.ids[i]
        if id_ == 0:
            return "cue"
        return "solid" if self.opts["type"] == "snooker" else c.pool_kind(int(id_))

    def sample(self, rng):
        R, n = self.R, self.n
        cue = self.ids.index(0)
        others = [i for i in range(n) if i != cue]
        k = int(rng.integers(1, n))
        on = set(rng.choice(others, k, replace=False).tolist()) | {cue}
        hi = (self.hl - R, self.hw - R)
        avoid = [(x, y, r + 0.4 * R) for x, y, r in self.pockets]
        pts = c.random_points(rng, len(on), (-hi[0], -hi[1]), hi, 2.02 * R, avoid)
        if len(pts) < len(on):
            return None
        it = iter(pts[j] for j in rng.permutation(len(pts)))
        pos = [(*map(float, next(it)), 1) if i in on else (0.0, 0.0, 0) for i in range(n)]
        ang = c.random_aim(rng, np.array(pos[cue][:2]), [np.array(p[:2]) for i, p in enumerate(pos) if p[2] and i != cue], 2 * R)
        self.place(pos, ang, float(rng.uniform(0.1, 0.8)))
        img, st = self.shot(), self.js(STATE)
        if st["phase"] != "aim" or abs(st["ang"] - ang) > 1e-9 or \
                any(p[2] and math.hypot(b[0] - p[0], b[1] - p[1]) > 1e-9 for p, b in zip(pos, st["balls"])):
            return None
        sim = self.js(SIM, {"v": 6.0, "dt": 1 / 4000, "max": 80000})
        r = R * self.k
        rect = lambda x, y: [[-x, y], [x, y], [x, -y], [-x, -y]]
        d = np.subtract(*self.to_px([[math.cos(ang), math.sin(ang)], [0, 0]]))
        return img, {
            "variant": f"{self.opts['type']}-{self.opts['table']}-{self.opts['cloth']}", "rotated": bool(st["portrait"]),
            "physics": {"dt": 1 / 4000, "speed": 6.0, "cushion": "restitution 0.78 + friction (not a mirror)"},
            "table": {"cushion_corners_px": self.to_px(rect(self.hl, self.hw)).round(3).tolist(),
                      "bounce_corners_px": self.to_px(rect(self.hl - R, self.hw - R)).round(3).tolist(),
                      "physics_bounce_inset_px": r, "contact_distance_px": 2 * r,
                      "pockets_px": [[*self.to_px([p[:2]])[0].round(2).tolist(), round(p[2] * self.k, 2)] for p in self.pockets]},
            "ball_radius_px": r,
            "balls": [c.ball(self.ball_kind(i), i, self.to_px([p[:2]])[0]) for i, p in enumerate(pos) if p[2]],
            "cue": {"stick": True, "guideline": True, "angle_px": math.atan2(d[1], d[0])},
            "truth": c.played(sim, pos[cue][:2], 2 * R, self.to_px),
        }


if __name__ == "__main__":
    c.run(DiveWind)
