"""tailuge/billiards (GPL-3.0, run locally only, no code copied): 3D table seen from above.

Four tables: 8-ball, 9-ball, snooker, three-cushion (no pockets). Answers come from the running page
(globalThis.container) and from its own physics, stepped in the page after the screenshot.
"""
from __future__ import annotations

import math

import numpy as np

from . import common as c

STATE = r"""
() => {
  const C = globalThis.container, cam = C.view.camera.camera, r = C.view.element.getBoundingClientRect();
  return {P: cam.projectionMatrix.elements.slice(), V: cam.matrixWorldInverse.elements.slice(),
          rect: [r.left, r.top, r.width, r.height], ctl: C.controller.name,
          balls: C.table.balls.map(b => [b.pos.x, b.pos.y, b.pos.z, b.state]),
          angle: C.table.cue.aim.angle, elev: C.table.cue.aim.elevation, off: C.table.cue.aim.offset.toArray(),
          helper: C.table.cue.helperMesh.visible, cue: C.table.cue.p1.visible,
          dpr: window.devicePixelRatio};
}
"""

LAYOUT = r"""
(a) => {
  const C = globalThis.container, T = C.table;
  T.halt();
  T.balls.forEach((b, i) => {
    const p = a.pos[i];
    b.pos.set(p[0], p[1], p[2] ? 0 : -50);
    b.state = p[2] ? 'Stationary' : 'InPocket';
    b.vel.set(0, 0, 0); b.rvel.set(0, 0, 0);
  });
  T.outcome = [];
  const cue = T.cue;
  cue.hittingAnimation = false; cue.hitLift = 0;
  cue.aim.pos.copy(T.cueball.pos);
  cue.aim.angle = a.angle; cue.aim.offset.set(0, 0, 0); cue.aim.elevation = 0; cue.aim.power = a.power;
  cue.avoidCueTouchingOtherBall(T);
  cue.showHelper(a.helper);
  C.view.camera.forceMode(C.view.camera.topView);
  C.lastEventTime = performance.now();    // the game stops drawing 60 s after the last input while the balls are still
  C.view.render();
}
"""

SIM = r"""
(a) => {
  const C = globalThis.container, T = C.table, n = T.balls.length;
  T.outcome = []; T.time = 0;
  T.hit();
  const cb = T.cueball, path = [[cb.pos.x, cb.pos.y]], ev = [];
  let seen = 0, obj = null, objPath = [], steps = 0;
  const done = () => { const h = ev.find(e => e.type === 'Collision' && (e.a === 0 || e.b === 0));
    return ev.some(e => (e.type === 'Pot' && e.a === 0) || (h && e.step > h.step && (e.a === obj || e.b === obj))); };
  while (steps < a.max && !T.allStationary() && !(ev.length && done())) {
    const v0 = [cb.pos.x, cb.pos.y], w = T.balls.map(b => [b.pos.x, b.pos.y]);
    T.advance(a.dt); steps++;
    for (; seen < T.outcome.length; seen++) {
      const o = T.outcome[seen];
      const ia = T.balls.indexOf(o.ballA), ib = o.ballB ? T.balls.indexOf(o.ballB) : -1;
      ev.push({type: o.type, a: ia, b: ib, step: steps, at: v0.slice(), other: ib >= 0 ? w[ia === 0 ? ib : ia] : null});
      if (obj === null && o.type === 'Collision' && (ia === 0 || ib === 0)) obj = ia === 0 ? ib : ia;
    }
    path.push([cb.pos.x, cb.pos.y]);
    if (obj !== null) objPath.push([T.balls[obj].pos.x, T.balls[obj].pos.y]);
  }
  T.halt(); T.cue.hittingAnimation = false;
  return {path, ev, obj, objPath, steps};
}
"""


class Tailuge(c.Bed):
    name = "tailuge"
    folder = "tailuge_billiards/dist"
    gl = True
    R = 0.03275

    def configs(self):
        return [(1280, 720, 1.0, {"rule": "eightball"}), (1600, 900, 1.0, {"rule": "snooker"}),
                (1920, 1080, 1.0, {"rule": "nineball"}), (1366, 768, 1.25, {"rule": "threecushion"}),
                (1100, 700, 2.0, {"rule": "eightball"})]

    def start(self):
        rule = self.opts.get("rule", "eightball")
        self.page.goto(f"{self.server.url}index.html?practice&ruletype={rule}")
        self.page.wait_for_function("globalThis.container && container.table && container.controller")
        self.page.wait_for_timeout(2500)
        for _ in range(20):    # leave "place ball"
            if self.js("container.controller.name") == "Aim":
                break
            self.js("container.inputQueue.push({t: 1, key: 'SpaceUp'})")
            self.page.wait_for_timeout(400)
        else:
            raise RuntimeError("never reached aiming")
        R = self.R
        if rule == "threecushion":
            self.tx, self.ty = R * (92.36 / 2 - 1), R * (46.18 / 2 - 1)
            self.pockets = []
        else:
            self.tx, self.ty = R * 43, R * 21
            px, py = self.tx + 1.6 * R, self.ty + 1.6 * R
            self.pockets = [(sx * px, sy * py, 2.2 * R) for sx in (-1, 1) for sy in (-1, 1)] + \
                           [(0, sy * (py + 1.4 * R), 1.8 * R) for sy in (-1, 1)]
        self.rule = rule
        self.nballs = self.js("container.table.balls.length")
        self.step = self.js("container.step")

    # table units (y up, ball-centre height) -> screenshot px
    def mapper(self, st):
        P = np.array(st["P"]).reshape(4, 4).T @ np.array(st["V"]).reshape(4, 4).T
        l, t, w, h = st["rect"]

        def f(pts, z=0.0):
            p = np.asarray(pts, float).reshape(-1, 2)
            q = np.c_[p, np.full(len(p), z), np.ones(len(p))] @ P.T
            n = q[:, :2] / q[:, 3:]
            return np.c_[l + (n[:, 0] + 1) / 2 * w, t + (1 - n[:, 1]) / 2 * h] * self.dpr - 0.5
        return f

    def place(self, pos, angle, helper=True, power=2.5):
        self.js(LAYOUT, {"pos": pos, "angle": angle, "helper": helper, "power": power})
        self.page.wait_for_timeout(350)

    def kind(self, i):
        if i == 0:
            return "cue"
        if self.rule in ("snooker", "threecushion"):
            return "solid"
        return c.pool_kind(i)

    def sample(self, rng):
        R = self.R
        n = self.nballs
        k = n - 1 if self.rule == "threecushion" else int(rng.integers(1, n))
        on = set((rng.choice(n - 1, k, replace=False) + 1).tolist()) | {0}
        avoid = [(x, y, r + 0.4 * R) for x, y, r in self.pockets]
        pts = c.random_points(rng, len(on), (-self.tx, -self.ty), (self.tx, self.ty), 2.004 * R, avoid)
        if len(pts) < len(on):
            return None
        order = rng.permutation(len(pts))
        it = iter(pts[j] for j in order)
        pos = [(*map(float, next(it)), 1) if i in on else (0.0, 0.0, 0) for i in range(n)]
        cue = np.array(pos[0][:2])
        ang = c.random_aim(rng, cue, [np.array(p[:2]) for p in pos[1:] if p[2]], 2 * R)
        helper = bool(rng.random() < 0.6)
        self.place(pos, ang, helper, float(rng.uniform(3.0, 5.2)))
        img, st = self.shot(), self.js(STATE)
        if any(p[2] and math.hypot(b[0] - p[0], b[1] - p[1]) > 1e-6 for p, b in zip(pos, st["balls"])):
            return None
        f = self.mapper(st)
        sim = self.js(SIM, {"dt": self.step / 8, "max": 60000})
        return img, self.label(pos, st, f, sim, helper)

    def label(self, pos, st, f, sim, helper):
        R = self.R
        X, Y = self.tx + R, self.ty + R
        corners = lambda x, y: [[-x, y], [x, y], [x, -y], [-x, -y]]    # image TL, TR, BR, BL
        scale = float(np.linalg.norm(np.subtract(*f([[-1, 0], [1, 0]]))) / 2)
        balls = [c.ball(self.kind(i), i, f([p[:2]])[0]) for i, p in enumerate(pos) if p[2]]
        # direction on screen: y flips
        a0, a1 = f([pos[0][:2], np.add(pos[0][:2], [0.01 * math.cos(st["angle"]), 0.01 * math.sin(st["angle"])])])
        hits = [e for e in sim["ev"] if e["type"] == "Collision" and 0 in (e["a"], e["b"])]
        hit, o = (hits[0]["step"], sim["obj"]) if hits else (None, None)
        t = c.played({
            "path": sim["path"], "hit": hit, "obj": o, "obj_at": pos[o][:2] if hits else None, "obj_path": sim["objPath"],
            "obj_next": next((e["step"] for e in sim["ev"] if o in (e["a"], e["b"]) and e["step"] > hit), None) if hits else None,
            "cush": [e["step"] for e in sim["ev"] if e["type"] == "Cushion" and e["a"] == 0],
            "pot": next((e["step"] for e in sim["ev"] if e["type"] == "Pot" and e["a"] == 0), None),
        }, pos[0][:2], 2 * R, f)
        return {
            "variant": self.rule, "perspective": True,
            "physics": {"engine_step": self.step, "sim_step": self.step / 8, "cushion": "Mathavan (not a mirror)"},
            "table": {"cushion_corners_px": f(corners(X, Y)).round(3).tolist(),
                      "bounce_corners_px": f(corners(self.tx, self.ty)).round(3).tolist(),
                      "physics_bounce_inset_px": R * scale, "contact_distance_px": 2 * R * scale,
                      "pockets_px": [[*f([p[:2]])[0].round(2).tolist(), round(p[2] * scale, 2)] for p in self.pockets]},
            "ball_radius_px": R * scale, "balls": balls,
            "cue": {"stick": True, "guideline": helper, "angle_px": math.atan2(*(a1 - a0)[::-1])},
            "truth": t,
        }


if __name__ == "__main__":
    c.run(Tailuge)
