"""manish2007-hue/8pool "8BallPlay" (MIT): flat 2D table inside a dashboard page full of panels and score cards.

The game keeps its state in a closure; a small addition made while serving the page exposes it. The page's stylesheet
library is loaded from its public CDN like the original page does; nothing else leaves localhost.
"""
from __future__ import annotations

import math

import numpy as np

from . import common as c

W, H, RAIL, R = 960, 480, 44, 13.5
X0, X1, Y0, Y1 = RAIL, W - RAIL, RAIL, H - RAIL
POCKETS = [(X0 + 2, Y0 + 2, 25.5), (W / 2, Y0 - 4, 25.5), (X1 - 2, Y0 + 2, 25.5),
           (X0 + 2, Y1 - 2, 25.5), (W / 2, Y1 + 4, 25.5), (X1 - 2, Y1 - 2, 25.5)]

HOOK = """
      window.__g = {
        get balls() { return balls; }, get ang() { return aimAngle; }, set ang(v) { aimAngle = v; },
        get moving() { return isMoving; }, set moving(v) { isMoving = v; }, tick: () => updatePhysics(), first: () => { firstContactId = null; },
        pull: (v) => setPullPower(v, v > 0), reset: () => { ballInHand = false; currentPlayer = 1; turnPotted = []; }
      };
      function updatePhysics() {"""

SIM = r"""
(a) => {
  const g = window.__g, bs = g.balls, save = bs.map(b => ({...b})), cue = bs.find(b => b.id === 0);
  let k = 0, hit = null, obj = null, next = null, pot = null; const cush = [], path = [[cue.x, cue.y]], op = [];
  const start = new Map(bs.map(b => [b, [b.x, b.y]]));
  let v = new Map(); const snap = () => { v = new Map(bs.map(b => [b, [b.vx, b.vy]])); };
  window.__sub = a.sub;
  window.__rec = (stage) => {
    if (stage === 'moved') {            // after moving, cushions and pockets, before ball contacts
      k++; path.push([cue.x, cue.y]);
      for (const b of [cue, obj]) if (b) { const w = v.get(b);
        const bounced = b.vx * w[0] < 0 || b.vy * w[1] < 0;
        if (b === cue) { if (bounced && !b.potted) cush.push(k); if (b.potted && pot === null) pot = k; }
        else if ((bounced || b.potted) && next === null && k > hit) next = k; }
      if (hit !== null) op.push([obj.x, obj.y]);
      snap();
    } else {                            // after ball contacts
      for (const b of bs) { const w = v.get(b); if (b === cue || (b.vx === w[0] && b.vy === w[1])) continue;
        const c0 = v.get(cue);
        if (hit === null && (cue.vx !== c0[0] || cue.vy !== c0[1])) { hit = k; obj = b; op.push([b.x, b.y]); }
        else if (b === obj && next === null && k > hit) next = k; }
      snap();
    }
  };
  cue.vx = Math.cos(g.ang) * a.v; cue.vy = Math.sin(g.ang) * a.v; g.moving = true; snap();
  for (let i = 0; i < 2000 && g.moving && next === null && pot === null; i++) { g.tick(); snap(); }
  window.__rec = null; window.__sub = 0; g.moving = false;
  bs.forEach((b, i) => Object.assign(b, save[i])); g.first(); g.reset();
  return {path, hit, obj: obj ? obj.id : null, obj_at: obj ? start.get(obj) : null, obj_path: op, obj_next: next, cush, pot};
}
"""


class EightBallPlay(c.Bed):
    name = "eightballplay"
    folder = "manish2007-hue_8pool"
    patches = {"index.html": [
        ("\n      function updatePhysics() {", HOOK),
        ("const SUBSTEPS = 4;", "const SUBSTEPS = window.__sub || 4;"),
        ("          // Ball-to-ball collisions\n", "          if (window.__rec) window.__rec('moved');\n"),
        ("        let stillMoving = false;\n", "        let stillMoving = false;\n"),
        ("          evaluateTurn();\n        }\n      }", "          if (!window.__rec) evaluateTurn();\n        }\n      }"),
        ("                  playSound('ball', Math.min(1, p / 14));\n",
         "                  if (window.__rec) window.__rec('hit'); else playSound('ball', Math.min(1, p / 14));\n"),
    ]}
    allow = ("https://cdn.tailwindcss.com/",)

    def _route(self, route):
        if route.request.url.startswith(self.allow):
            return route.continue_()
        return super()._route(route)

    def start(self):
        self.page.goto(self.server.url + "index.html")
        self.page.wait_for_function("window.__g && document.getElementById('pool-canvas').getBoundingClientRect().width > 100")
        self.page.wait_for_timeout(2500)
        self.js("document.getElementById('pool-canvas').scrollIntoView({block: 'center'})")
        self.page.wait_for_timeout(300)

    def place(self, pos, ang, pull=0.0):
        self.js("""a => { const g = window.__g; g.reset(); g.moving = false; for (const b of g.balls) { const p = a.pos[b.id];
                   b.x = p[0]; b.y = p[1]; b.potted = !p[2]; b.vx = b.vy = 0; } g.pull(a.pull); g.ang = a.ang; }""",
                {"pos": [list(p) for p in pos], "ang": ang, "pull": pull})
        self.page.wait_for_timeout(120)

    def state(self):
        return self.js("""() => { const r = document.getElementById('pool-canvas').getBoundingClientRect(), o = [];
            for (const b of window.__g.balls) o[b.id] = [b.x, b.y, !b.potted];
            return {rect: [r.left, r.top, r.width, r.height], balls: o, ang: window.__g.ang, moving: window.__g.moving}; }""")

    def mapper(self, st):
        l, t, w, h = st["rect"]
        return lambda p: (np.array([l, t]) + np.asarray(p, float).reshape(-1, 2) * [w / W, h / H]) * self.dpr - 0.5

    def sample(self, rng):
        k = int(rng.integers(1, 16))
        on = set((rng.choice(15, k, replace=False) + 1).tolist()) | {0}
        pts = c.random_points(rng, len(on), (X0 + R, Y0 + R), (X1 - R, Y1 - R), 2.02 * R,
                              [(x, y, r + 0.4 * R) for x, y, r in POCKETS])
        if len(pts) < len(on):
            return None
        it = iter(pts[j] for j in rng.permutation(len(pts)))
        pos = [(*map(float, next(it)), 1) if i in on else (0.0, 0.0, 0) for i in range(16)]
        ang = c.random_aim(rng, np.array(pos[0][:2]), [np.array(p[:2]) for p in pos[1:] if p[2]], 2 * R)
        self.place(pos, ang)
        img, st = self.shot(), self.state()
        if st["moving"] or abs(st["ang"] - ang) > 1e-9 or \
                any(p[2] and math.hypot(b[0] - p[0], b[1] - p[1]) > 1e-9 for p, b in zip(pos, st["balls"])):
            return None
        f = self.mapper(st)
        sx, sy = st["rect"][2] / W * self.dpr, st["rect"][3] / H * self.dpr
        s = (sx + sy) / 2
        sim = self.js(SIM, {"v": 24.0, "sub": 200})
        d = np.subtract(*f([[math.cos(ang), math.sin(ang)], [0, 0]]))
        return img, {
            "physics": {"substeps": 200, "speed": 24.0, "cushion": "normal speed x 0.82, along-rail speed kept"},
            "table": {"cushion_corners_px": f([[X0, Y0], [X1, Y0], [X1, Y1], [X0, Y1]]).round(3).tolist(),
                      "bounce_corners_px": f([[X0 + R, Y0 + R], [X1 - R, Y0 + R], [X1 - R, Y1 - R], [X0 + R, Y1 - R]]).round(3).tolist(),
                      "physics_bounce_inset_px": R * s, "contact_distance_px": 2 * R * s,
                      "pockets_px": [[*f([p[:2]])[0].round(2).tolist(), round(p[2] * s, 2)] for p in POCKETS]},
            "ball_radius_px": R * s,
            "balls": [c.ball(c.pool_kind(i), i, f([p[:2]])[0]) for i, p in enumerate(pos) if p[2]],
            "cue": {"stick": True, "guideline": True, "angle_px": math.atan2(d[1], d[0])},
            "truth": c.played(sim, pos[0][:2], 2 * R, f),
        }


if __name__ == "__main__":
    c.run(EightBallPlay)
