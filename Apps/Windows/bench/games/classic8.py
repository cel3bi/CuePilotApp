"""henshmi/Classic-8-Ball-Pool (MIT): the TypeScript remake of the game behind bench/classic_pool.py.

Same painted table and ball sprites, but different physics numbers: the cushions stand half a ball diameter from the
ball centre (19 units) instead of 25. Useful as a control: same look, other engine.
"""
from __future__ import annotations

import math

import numpy as np

from . import common as c

W, H, NOSE, D = 1500, 825, 57, 38
POCKETS = [(62, 62, 48), (750, 32, 48), (1435, 62, 48), (62, 762, 48), (750, 794, 48), (1435, 762, 48)]
LO, HI = (NOSE + D / 2, NOSE + D / 2), (W - NOSE - D / 2, H - NOSE - D / 2)
SPRITE = (-0.98, -0.13)      # drawn ball centre relative to the physics position (same sprites as classic_pool)
SPRITE_R = 18.5

SIM = r"""
(a) => {
  const w = window.__game._poolGame, cfg = window.__cfg, k = a.k, bs = w._balls;
  const f0 = cfg.physics.friction, m0 = cfg.ball.minVelocityLength;
  const save = bs.map(b => [b._position.x, b._position.y, b._visible]);
  cfg.physics.friction = 1 - Math.pow(1 - f0, 1 / k); cfg.ball.minVelocityLength = m0 / k;
  const cue = w._cueBall, V = cue._position.constructor; cue.shoot(a.power / k, w._stick._rotation);
  let r;
  try {
    r = (%s)({cue: bs.indexOf(cue), max: 60000,
      read: () => bs.map(b => ({x: b._position.x, y: b._position.y, vx: b._velocity.x, vy: b._velocity.y, on: b._visible})),
      step: () => { for (let i = 0; i < bs.length; i++) { w.resolveBallCollisionWithCushion(bs[i]);
                      for (let j = i + 1; j < bs.length; j++) w.resolveBallsCollision(bs[i], bs[j]); }
                    for (const b of bs) b.update(); for (const b of bs) w.resolveBallInPocket(b); }});
  } finally { cfg.physics.friction = f0; cfg.ball.minVelocityLength = m0; }
  bs.forEach((b, i) => { b._position = new V(save[i][0], save[i][1]); b._visible = save[i][2]; b._moving = false;
                         b._velocity = new V(0, 0); });
  return r;
}
""" % c.TRACK


class Classic8(c.Bed):
    name = "classic8"
    folder = "henshmi_Classic-8-Ball-Pool/dist"
    patches = {"bundle.js": [("(new b).init()", "(window.__game=new b).init()"),
                             ("e.GameConfig={gameSize", "e.GameConfig=window.__cfg={gameSize")]}

    def configs(self):
        return [(1500, 825, 1.0), (1280, 720, 1.0), (1920, 1080, 1.0), (1366, 768, 1.25), (1000, 700, 2.0)]

    def start(self):
        self.page.goto(self.server.url + "index.html")
        self.page.wait_for_function("window.__game && window.__game._poolGame")
        self.js("() => { const g = window.__game; g._menu.active = false; g._inGame = true; window.__cfg.soundOn = false; }")
        self.page.wait_for_timeout(500)
        self.kinds = self.js("""() => { const w = window.__game._poolGame; return w._balls.map(b => b === w._cueBall ? 'cue' :
                                b === w._8Ball ? 'eight' : 'solid'); }""")
        self.cue = self.kinds.index("cue")

    def place(self, pos, ang, power=0.0):
        self.js("""a => { const w = window.__game._poolGame, s = w._stick, V = w._cueBall._position.constructor;
          w._balls.forEach((b, i) => { b._position = new V(a.pos[i][0], a.pos[i][1]); b._visible = !!a.pos[i][2];
                                       b._velocity = new V(0, 0); b._moving = false; });
          w._turnState.ballInHand = false; w._turnState.pocketedBalls = w._balls.filter(b => !b._visible);
          s._movable = false; s._visible = true; s._rotation = a.ang; s._power = a.power;
          s._position = new V(a.pos[a.cue][0], a.pos[a.cue][1]); s._origin = new V(970 + 3 * a.power, 11); }""", {"pos": [list(p) for p in pos], "ang": ang, "power": power,
                                                                        "cue": self.cue})
        self.page.wait_for_timeout(120)

    def state(self):
        return self.js("""() => { const w = window.__game._poolGame, r = document.getElementsByTagName('canvas')[0].getBoundingClientRect();
          return {rect: [r.left, r.top, r.width, r.height], ang: w._stick._rotation, vis: w._stick._visible,
                  balls: w._balls.map(b => [b._position.x, b._position.y, b._visible])}; }""")

    def mapper(self, st, off=(0, 0)):
        l, t, w, h = st["rect"]
        return lambda p: (np.array([l, t]) + (np.asarray(p, float).reshape(-1, 2) + off) * [w / W, h / H]) * self.dpr - 0.5

    def sample(self, rng):
        r = c.sample_layout(rng, len(self.kinds), self.cue, LO, HI, D, POCKETS)
        if r is None:
            return None
        pos, ang = r
        self.place(pos, ang, float(rng.integers(0, 40)))
        img, st = self.shot(), self.state()
        if abs(st["ang"] - ang) > 1e-9 or not st["vis"] or any(bool(p[2]) != b[2] or (p[2] and math.hypot(
                b[0] - p[0], b[1] - p[1]) > 1e-9) for p, b in zip(pos, st["balls"])):
            return None
        f, v = self.mapper(st), self.mapper(st, SPRITE)     # table art, ball art
        s = st["rect"][2] / W * self.dpr
        sim = self.js(SIM, {"k": 40, "power": 45})
        return img, {
            "physics": {"substeps": 40, "power": 45, "cushion": "mirror, 1.8 % loss"},
            "table": c.table_block(f, s, (57.5, 57.5, 1442.5, 767.5), (LO[0], LO[1], HI[0], HI[1]), D, POCKETS),
            "ball_radius_px": SPRITE_R * s,
            "balls": [c.ball(self.kinds[i], i, v([p[:2]])[0]) for i, p in enumerate(pos) if p[2]],
            "cue": {"stick": True, "guideline": False, "angle_px": ang},
            "truth": c.played(sim, pos[self.cue][:2], D, v),
        }


if __name__ == "__main__":
    c.run(Classic8)
