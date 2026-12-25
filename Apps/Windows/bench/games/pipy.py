"""mcj8089/8-ball-billiards by PipyGames (MIT): glossy 2D canvas table with painted room, letterboxed 16:9.

State and physics come from the game's own QA handle (window.__BP). Its domain list allows localhost.
"""
from __future__ import annotations

import math

import numpy as np

from . import common as c

W, H, R = 920, 460, 13.5
POCKETS = [(-2, -2, 27), (W / 2, -4, 27), (W + 2, -2, 27), (-2, H + 2, 27), (W / 2, H + 4, 27), (W + 2, H + 2, 27)]

LAYOUT = r"""
(a) => {
  const e = window.__BP.engine;
  for (const b of e.balls) { const p = a.pos[b.num]; b.x = p[0]; b.y = p[1]; b.potted = !p[2]; b.potT = 9; b.vx = b.vy = 0; b.potPocket = 0; }
  e.aimAngle = a.ang; e.state = a.power > 0 ? 'charge' : 'aim'; e.power = a.power; e.turn = 0; e.turnTime = 30; e.banner = null; e.spin = {x: 0, y: 0};
}
"""
STATE = r"""
() => {
  const e = window.__BP.engine, r = e.canvas.getBoundingClientRect(), k = r.width / 1280;
  const out = []; for (const b of e.balls) out[b.num] = [b.x, b.y, !b.potted];
  return {balls: out, ang: e.aimAngle, state: e.state, turn: e.turn, k, x0: r.left + e.toScreenX(0) * k, y0: r.top + e.toScreenY(0) * k};
}
"""
SIM = r"""
(a) => {
  const e = window.__BP.engine, P = e.physics, keep = P.hooks, save = P.balls.map(b => ({...b}));
  const cue = P.cue; let k = 0, hit = null, obj = null, at = null, next = null, pot = null; const cush = [];
  const pos0 = new Map(P.balls.map(b => [b, [b.x, b.y]]));
  P.hooks = {
    onBallHit: (x, y) => { if (hit === null && (x === cue || y === cue)) { hit = k; obj = x === cue ? y : x; at = pos0.get(obj); }
                           else if (hit !== null && next === null && (x === obj || y === obj) && k > hit) next = k; },
    onCushion: (b) => { if (b === cue) { if (cush[cush.length - 1] !== k) cush.push(k); } else if (b === obj && next === null) next = k; },
    onPocket: (b) => { if (b === cue) { if (pot === null) pot = k; } else if (b === obj && next === null) next = k; }};
  cue.vx = Math.cos(e.aimAngle) * a.v; cue.vy = Math.sin(e.aimAngle) * a.v; cue.spinX = cue.spinY = 0;
  const path = [[cue.x, cue.y]], op = [];
  while (k < a.max) { k++; P._sub(a.dt); path.push([cue.x, cue.y]); if (hit !== null) op.push([obj.x, obj.y]);
                      if (next !== null || pot !== null || !P.balls.some(b => !b.potted && b.speed > 8)) break; }
  P.hooks = keep; P.balls.forEach((b, i) => Object.assign(b, save[i])); P._firstHitDone = false;
  return {path, hit, obj: obj ? obj.num : null, obj_at: at, obj_path: op, obj_next: next, cush, pot};
}
"""


class Pipy(c.Bed):
    name = "pipy"
    folder = "mcj8089_8-ball-billiards"

    def start(self):
        self.page.goto(self.server.url + "single.html")   # the repository lacks one module, the bundled page is complete
        self.page.wait_for_function("window.__BP && !document.getElementById('menu').classList.contains('hidden')")
        self.js("window.__BP.ui.startMatch(0, '2p')")
        self.page.wait_for_timeout(2500)
        self.js("() => { const e = window.__BP.engine; e._showBanner = () => {}; e.banner = null; }")

    def place(self, pos, ang, power=0.0):
        self.js(LAYOUT, {"pos": [list(p) for p in pos], "ang": ang, "power": power})
        self.page.wait_for_timeout(120)

    def mapper(self, st):
        return lambda p: (np.array([st["x0"], st["y0"]]) + np.asarray(p, float).reshape(-1, 2) * st["k"]) * self.dpr - 0.5

    def sample(self, rng):
        k = int(rng.integers(1, 16))
        on = set((rng.choice(15, k, replace=False) + 1).tolist()) | {0}
        pts = c.random_points(rng, len(on), (R, R), (W - R, H - R), 2.02 * R, [(x, y, r + 0.4 * R) for x, y, r in POCKETS])
        if len(pts) < len(on):
            return None
        it = iter(pts[j] for j in rng.permutation(len(pts)))
        pos = [(*map(float, next(it)), 1) if i in on else (0.0, 0.0, 0) for i in range(16)]
        ang = c.random_aim(rng, np.array(pos[0][:2]), [np.array(p[:2]) for p in pos[1:] if p[2]], 2 * R)
        self.place(pos, ang, float(rng.uniform(0.1, 0.9)) if rng.random() < 0.5 else 0.0)
        img, st = self.shot(), self.js(STATE)
        if st["state"] not in ("aim", "charge") or st["turn"] != 0 or abs(st["ang"] - ang) > 1e-9 or \
                any(p[2] and math.hypot(b[0] - p[0], b[1] - p[1]) > 1e-9 for p, b in zip(pos, st["balls"])):
            return None
        f, s = self.mapper(st), st["k"] * self.dpr
        sim = self.js(SIM, {"v": 1850.0, "dt": 1 / 10000, "max": 80000})
        return img, {
            "physics": {"dt": 1 / 10000, "speed": 1850, "cushion": "normal speed x 0.80, along-rail speed kept"},
            "table": {"cushion_corners_px": f([[0, 0], [W, 0], [W, H], [0, H]]).round(3).tolist(),
                      "bounce_corners_px": f([[R, R], [W - R, R], [W - R, H - R], [R, H - R]]).round(3).tolist(),
                      "physics_bounce_inset_px": R * s, "contact_distance_px": 2 * R * s,
                      "pockets_px": [[*f([p[:2]])[0].round(2).tolist(), round(p[2] * s, 2)] for p in POCKETS]},
            "ball_radius_px": R * s,
            "balls": [c.ball(c.pool_kind(i), i, f([p[:2]])[0]) for i, p in enumerate(pos) if p[2]],
            "cue": {"stick": True, "guideline": True, "angle_px": ang},
            "truth": c.played(sim, pos[0][:2], 2 * R, f),
        }


if __name__ == "__main__":
    c.run(Pipy)
