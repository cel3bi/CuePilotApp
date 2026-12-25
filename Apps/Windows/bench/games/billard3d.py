"""pepperonas/billard (MIT): 3D table with real lighting, seen by its overhead camera.

Three rooms (green cloth, turquoise cloth, worn cloth with stains and dead rails), pool and snooker. Positions, aim and
camera come from the game's own debug hook (?debug=1); the shot is played by the game's own physics module.
"""
from __future__ import annotations

import math
import os

import numpy as np

from . import common as c

SIM = r"""
async (a) => {
  const S = window.__simmod;
  const table = S.makeTable(a.kind, a.worn), w = {table, balls: a.balls.map((b, i) => ({
    id: i, p: {x: b[0], y: b[1]}, v: {x: 0, y: 0}, w: {x: 0, y: 0, z: 0}, z: 0, vz: 0, potted: !b[2]}))};
  S.strikeCue(w, {dir: {x: Math.cos(a.ang), y: Math.sin(a.ang)}, power: a.power, a: 0, b: 0, elev: a.elev});
  const v0 = {x: w.balls[0].v.x, y: w.balls[0].v.y};
  const scratch = S.createScratch(w), out = [], path = [[w.balls[0].p.x, w.balls[0].p.y]];
  let t = 0, hitT = 0, obj = null, objPath = [], seen = 0; const ev = [];
  for (let k = 0; k < a.max; k++) {
    S.step(w, a.dt, t, ev, scratch); t += a.dt;
    for (; seen < ev.length; seen++) {
      const e = ev[seen]; out.push({...e, step: k + 1});
      if (obj === null && e.type === 'ball' && (e.a === 0 || e.b === 0)) { obj = e.a === 0 ? e.b : e.a; hitT = e.t; }
    }
    path.push([w.balls[0].p.x, w.balls[0].p.y]);
    if (obj !== null) objPath.push([w.balls[obj].p.x, w.balls[obj].p.y]);
    if (ev.some(e => (e.type === 'pocket' && e.a === 0) || (obj !== null && e.t > hitT && (e.a === obj || e.b === obj)))) break;
    if (w.balls.every(b => b.potted || (b.v.x === 0 && b.v.y === 0 && b.z === 0))) break;
  }
  return {ev: out, path, obj, objPath, v0, R: table.R, L: table.length, W: table.width, noseH: table.physics.noseH};
}
"""


class Billard3D(c.Bed):
    name = "billard3d"
    folder = "pepperonas_billard/dist"
    gl = True

    def configs(self):
        return [(1280, 720, 1.0, {"room": "club", "kind": "pool", "q": "medium"}),
                (1600, 900, 1.0, {"room": "miami", "kind": "pool", "q": "medium"}),
                (1920, 1080, 1.0, {"room": "dive", "kind": "pool", "q": "low"}),
                (1366, 768, 1.25, {"room": "club", "kind": "snooker", "q": "medium"}),
                (1100, 700, 2.0, {"room": "miami", "kind": "snooker", "q": "low"})]

    def start(self):
        o = self.opts
        self.kind = o["kind"]
        self.worn = o["room"] == "dive"
        self.R, L, W = (0.028575, 2.54, 1.27) if self.kind == "pool" else (0.02625, 3.569, 1.778)
        self.hx, self.hy = L / 2, W / 2
        self.nose = (0.635 if self.kind == "pool" else 0.7) * 2 * self.R
        off = 0.7 * self.R * math.sqrt(0.5)
        rc, rm = (0.058, 0.065) if self.kind == "pool" else (0.0445, 0.0525)
        self.pockets = [(sx * (self.hx + off), sy * (self.hy + off), rc) for sx in (-1, 1) for sy in (-1, 1)] + \
                       [(0.0, sy * (self.hy + self.R), rm) for sy in (-1, 1)]
        self.page.add_init_script("localStorage.setItem('billard-settings', JSON.stringify({location: '%s', lang: 'en'}))"
                                  % o["room"])
        self.page.goto(f"{self.server.url}index.html?debug=1&table={self.kind}&cam=top&q={o['q']}&guides=ghost")
        self.page.wait_for_function("window.__billard && __billard.state().ready")
        self.js("k => __billard.setGame(k, 'training')", "8ball" if self.kind == "pool" else "snooker")
        self.page.wait_for_timeout(1500)
        self.n = len(self.js("__billard.state().balls"))
        with open(os.path.join(c.TESTBEDS, "pepperonas_billard", "dist-sim", "sim.js"), encoding="utf-8") as f:
            src = f.read()
        self.js("""async (src) => { window.__simmod = await import(
            URL.createObjectURL(new Blob([src], {type: 'text/javascript'}))); }""", src)

    def frames(self, k=3):
        f0 = self.js("__billard.state().frames")
        self.page.wait_for_function("f => __billard.state().frames >= f", arg=f0 + k)

    def place(self, pos, ang, pull=0.1):
        ok = self.js("a => __billard.move(0, {all: a})", [list(p) for p in pos])
        ok &= self.js("a => __billard.aim({dir: {x: Math.cos(a[0]), y: Math.sin(a[0])}, pull: a[1], elev: 0.087})",
                      [ang, pull])
        self.frames()
        return ok

    def px(self, pts, z=None):
        """Sim points at height z above the cloth (default: ball centres) -> screenshot px."""
        z = self.R if z is None else z
        r = self.js("a => a.p.map(p => { const s = __billard.simOnScreen(p[0], p[1], a.z, a.r); return [s.x, s.y, s.r]; })",
                    {"p": np.asarray(pts, float).reshape(-1, 2).tolist(), "z": z, "r": self.R})
        r = np.array(r) * self.dpr
        return np.c_[r[:, :2] - 0.5, r[:, 2]]

    def ball_kind(self, i):
        if i == 0:
            return "cue"
        return "solid" if self.kind == "snooker" else c.pool_kind(i)

    def sample(self, rng):
        R, n = self.R, self.n
        k = int(rng.integers(1, n))
        on = set((rng.choice(n - 1, k, replace=False) + 1).tolist()) | {0}
        lo, hi = (-(self.hx - R), -(self.hy - R)), (self.hx - R, self.hy - R)
        avoid = [(x, y, r + 0.4 * R) for x, y, r in self.pockets]
        pts = c.random_points(rng, len(on), lo, hi, 2.004 * R, avoid)
        if len(pts) < len(on):
            return None
        it = iter(pts[j] for j in rng.permutation(len(pts)))
        pos = [(*map(float, next(it)), 1) if i in on else (0.0, 0.0, 0) for i in range(n)]
        ang = c.random_aim(rng, np.array(pos[0][:2]), [np.array(p[:2]) for p in pos[1:] if p[2]], 2 * R)
        if not self.place(pos, ang, float(rng.uniform(0.03, 0.2))):
            return None
        st = self.js("__billard.state()")
        img = self.shot()
        if any(bool(p[2]) == bool(b["potted"]) or (p[2] and math.hypot(b["x"] - p[0], b["y"] - p[1]) > 1e-9)
               for p, b in zip(pos, st["balls"])) or st["settledMode"] != "top":
            return None
        ang = math.atan2(st["aim"]["dir"]["y"], st["aim"]["dir"]["x"])
        sim = self.js(SIM, {"kind": self.kind, "worn": self.worn, "balls": [list(p) for p in pos], "ang": ang,
                            "power": 6.0, "elev": st["aim"]["elev"], "dt": 1 / 4000, "max": 80000})
        return img, self.label(pos, ang, st, sim)

    def label(self, pos, ang, st, sim):
        R, hx, hy = self.R, self.hx, self.hy
        rect = lambda x, y: [[-x, y], [x, y], [x, -y], [-x, -y]]
        on = [i for i, p in enumerate(pos) if p[2]]
        q = self.px([pos[i][:2] for i in on])
        balls = [dict(c.ball(self.ball_kind(i), i, r[:2]), radius_px=round(float(r[2]), 3)) for i, r in zip(on, q)]
        a0, a1 = self.px([pos[0][:2], np.add(pos[0][:2], [0.01 * math.cos(ang), 0.01 * math.sin(ang)])])[:, :2]
        ev = sim["ev"]
        hit = next((e["step"] for e in ev if e["type"] == "ball" and 0 in (e["a"], e["b"])), None)
        o = sim["obj"]
        t = c.played({
            "path": sim["path"], "hit": hit, "obj": o, "obj_at": pos[o][:2] if hit else None, "obj_path": sim["objPath"],
            "obj_next": next((e["step"] for e in ev if o in (e["a"], e.get("b")) and e["step"] > hit), None) if hit else None,
            "cush": [e["step"] for e in ev if e["type"] == "cushion" and e["a"] == 0],
            "pot": next((e["step"] for e in ev if e["type"] == "pocket" and e["a"] == 0), None),
        }, pos[0][:2], 2 * R, self.px)
        r = float(np.median(q[:, 2]))
        return {
            "variant": f"{self.opts['room']}-{self.kind}", "perspective": True,
            "physics": {"dt": 1 / 4000, "power": 6.0, "cushion": "Mathavan impulse model (not a mirror)"},
            "table": {"cushion_corners_px": self.px(rect(hx, hy), self.nose)[:, :2].round(3).tolist(),
                      "bounce_corners_px": self.px(rect(hx - R, hy - R))[:, :2].round(3).tolist(),
                      "physics_bounce_inset_px": r, "contact_distance_px": 2 * r,
                      "pockets_px": [[*self.px([p[:2]], 0.0)[0][:2].round(2).tolist(), round(p[2] / R * r, 2)]
                                     for p in self.pockets]},
            "ball_radius_px": r, "balls": balls,
            "cue": {"stick": True, "guideline": True, "angle_px": math.atan2(*(a1 - a0)[::-1])},
            "truth": t,
        }


if __name__ == "__main__":
    c.run(Billard3D)
