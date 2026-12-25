"""Vhndaree/snooker (MIT): sprite-based snooker, 22 balls, dashed black aim line that ends at the mouse.

The canvas is a fixed 1366x768; the browser scales it with the device pixel ratio only.
"""
from __future__ import annotations

import math

import numpy as np

from . import common as c

W, H, D = 1366, 768, 30
EDGE = (60, 55, 1310, 627)                                  # TABLE_BORDER in the source
BOUNCE = (EDGE[0] + D, EDGE[1] + D, EDGE[2] - D, EDGE[3] - D)   # a full diameter in, not a radius
NOSE = (74.0, 71.0, 1293.6, 610.2)                          # drawn cushion edge, measured from the board sprite
POCKETS = [(69, 69, 35), (685, 55, 35), (1300, 60, 35), (69, 620, 35), (684, 629, 35), (1300, 620, 35)]

SIM = r"""
(a) => {
  const g = snookerGame, bs = g.balls, k = a.k, save = bs.map(b => [b.position.x, b.position.y, b.visible]);
  const fix = Math.pow(FRICTION, 1 / k) / FRICTION, st = window.setTimeout; g.playMusic = false;
  window.setTimeout = () => 0; const red = g.redBallsOnPocket;
  g.cueBall.shootBall(a.power, g.stick.rotationAngle);
  const r = (%s)({cue: bs.indexOf(g.cueBall), max: 60000,
    read: () => bs.map(b => ({x: b.position.x, y: b.position.y, vx: b.velocity.x, vy: b.velocity.y, on: b.visible && !b.inPocket})),
    step: () => { for (const b of bs) if (b.inPocket) b.visible = false; g.handleCollision();
                  for (const b of bs) { b.update(POWER_MULTIPLIER / k); b.velocity = b.velocity.multiply(fix); } }});
  window.setTimeout = st;
  bs.forEach((b, i) => { b.position = new Vector(save[i][0], save[i][1]); b.visible = save[i][2]; b.inPocket = false; b.isMoving = false;
                         b.velocity = new Vector(); b.countPoint = true; });
  g.redBallsOnPocket = red; g.firstHitBall = null; g.stick.visible = true;
  return r;
}
""" % c.TRACK


class Snooker2019(c.Bed):
    name = "snooker2019"
    folder = "Vhndaree_snooker"

    def configs(self):
        return [(1366, 768, 1.0), (1600, 900, 1.0), (1366, 768, 1.25), (1366, 768, 1.5), (1400, 780, 2.0)]

    def start(self):
        self.page.goto(self.server.url + "index.html")
        self.page.wait_for_function("typeof snookerGame !== 'undefined' && snookerGame && snookerGame.balls")
        self.page.wait_for_timeout(500)
        self.js("""() => { const g = snookerGame; g.twoPlayerMode = false; g.drawInstruction = false; g.cueBallOnMouse = false;
                   g.gameStarted = true; g.playMusic = false; g.regenerateNonRedBalls = () => {};
                   for (const k in audios) audios[k] = {cloneNode: () => ({}), play: () => {}}; }""")
        self.colors = self.js("snookerGame.balls.map(b => b.color)")
        self.cue = self.colors.index(8)

    def place(self, pos, ang, reach=300.0, back=0.0):
        cx, cy = pos[self.cue][:2]
        self.js("""a => { const g = snookerGame, s = g.stick;
          g.balls.forEach((b, i) => { b.position = new Vector(a.pos[i][0], a.pos[i][1]); b.visible = !!a.pos[i][2]; b.inPocket = false;
                                      b.velocity = new Vector(); b.isMoving = false; });
          s.reposition(g.cueBall.position); s.origin.x += a.back; s.visible = true;
          Mouse.position = new Vector(a.m[0], a.m[1]); }""",
                {"pos": [list(p) for p in pos], "back": back,
                 "m": [cx + reach * math.cos(ang), cy + reach * math.sin(ang)]})
        self.page.wait_for_timeout(120)

    def state(self):
        return self.js("""() => { const r = document.getElementById('snookerGame').getBoundingClientRect(), g = snookerGame;
          return {rect: [r.left, r.top, r.width, r.height], ang: g.stick.rotationAngle,
                  balls: g.balls.map(b => [b.position.x, b.position.y, b.visible])}; }""")

    def mapper(self, st):
        l, t, w, h = st["rect"]
        return lambda p: (np.array([l, t]) + np.asarray(p, float).reshape(-1, 2) * [w / W, h / H]) * self.dpr - 0.5

    def sample(self, rng):
        r = c.sample_layout(rng, len(self.colors), self.cue, BOUNCE[:2], BOUNCE[2:], D, POCKETS)
        if r is None:
            return None
        pos, ang = r
        self.place(pos, ang, float(rng.uniform(80, 500)), float(rng.integers(0, 60)))
        img, st = self.shot(), self.state()
        if abs(math.remainder(st["ang"] - ang, 2 * math.pi)) > 1e-9 or any(bool(p[2]) != b[2] or (p[2] and math.hypot(
                b[0] - p[0], b[1] - p[1]) > 1e-9) for p, b in zip(pos, st["balls"])):
            return None
        f, s = self.mapper(st), st["rect"][2] / W * self.dpr
        sim = self.js(SIM, {"k": 60, "power": 6000})
        return img, {
            "physics": {"substeps": 60, "power": 6000, "cushion": "mirror, no loss"},
            "table": c.table_block(f, s, NOSE, BOUNCE, D, POCKETS),
            "ball_radius_px": D / 2 * s,
            "balls": [c.ball("cue" if i == self.cue else "solid", i, f([p[:2]])[0]) for i, p in enumerate(pos) if p[2]],
            "cue": {"stick": True, "guideline": True, "angle_px": ang},
            "truth": c.played(sim, pos[self.cue][:2], D, f),
        }


if __name__ == "__main__":
    c.run(Snooker2019)
