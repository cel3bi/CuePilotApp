"""Drive the MIT-licensed "Classic Pool Game" (henshmi) as a real test bed.

The game runs from local static files in Chromium (Playwright). Its own
JavaScript state gives the true ball positions, cue angle and the paths the
balls actually take, so every screenshot comes with known answers.

Fetch the game first:  python -m bench.fetch_testbeds
"""
from __future__ import annotations

import functools
import http.server
import json
import math
import os
import socketserver
import threading
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GAME_DIR = os.path.join(HERE, "data", "testbeds", "classic-pool")

# game constants (script/Global.js, GamePolicy.js, Ball.js)
GAME_W, GAME_H = 1500, 825
BORDER = 57          # cushion nose, game units
BALL_D = 38          # ball diameter (ball-ball contact distance)
PHYS_R = 25          # cushion bounce offset the game uses (Ball.origin)
HOLES = {"tl": (62, 62), "tc": (750, 32), "tr": (1435, 62), "bl": (62, 762), "bc": (750, 794), "br": (1435, 762)}
HOLE_R = {"tl": 46, "tr": 46, "bl": 46, "br": 46, "tc": 52, "bc": 52}


def _sprite_offset(name: str) -> tuple[float, float]:
    """Alpha centroid of a ball sprite relative to the draw origin (25, 25)."""
    a = cv2.imread(os.path.join(GAME_DIR, "assets", "sprites", name), cv2.IMREAD_UNCHANGED)[..., 3].astype(float)
    ys, xs = np.mgrid[: a.shape[0], : a.shape[1]]
    m = a / 255.0
    return float((xs * m).sum() / m.sum() + 0.5 - 25), float((ys * m).sum() / m.sum() + 0.5 - 25)


SIM_JS = r"""
(args) => {
  const {power, rotation, substeps, maxSteps} = args;
  const W = Game.gameWorld;
  const balls = W.balls;
  const idxWhite = balls.indexOf(W.whiteBall);
  const save = Ball.prototype.update;
  const k = substeps;
  const damp = Math.pow(0.98, 1 / k);
  Ball.prototype.update = function (delta) {
    this.updatePosition(delta);
    this.velocity.multiplyWith(damp);
    if (this.moving && Math.abs(this.velocity.x) < 1 && Math.abs(this.velocity.y) < 1) this.stop();
  };
  const savedSound = Game.sound; Game.sound = false;
  const savedPolicyUpdate = Game.policy.updateTurnOutcome;
  Game.policy.updateTurnOutcome = function () {};
  const prevVis = balls.map(b => b.visible);
  W.whiteBall.shoot(power, rotation);
  const paths = balls.map(b => [[b.position.x, b.position.y]]);
  const inhole = balls.map(b => null);
  const started = balls.map(b => null);
  const whitePos = [];
  let steps = 0;
  try {
    while (steps < maxSteps) {
      for (let i = 0; i < balls.length; i++)
        for (let j = i + 1; j < balls.length; j++)
          W.handleCollision(balls[i], balls[j], DELTA / k);
      for (let i = 0; i < balls.length; i++)
        if (i !== idxWhite && started[i] === null && balls[i].moving) started[i] = steps;
      whitePos.push([W.whiteBall.position.x, W.whiteBall.position.y]);
      for (let i = 0; i < balls.length; i++) balls[i].update(DELTA / k);
      steps++;
      let moving = false;
      for (let i = 0; i < balls.length; i++) {
        const b = balls[i];
        const last = paths[i][paths[i].length - 1];
        if (b.position.x !== last[0] || b.position.y !== last[1]) paths[i].push([b.position.x, b.position.y]);
        if (b.inHole && inhole[i] === null) inhole[i] = steps;
        if (b.moving && !b.inHole) moving = true;
      }
      if (!moving) break;
    }
  } finally {
    Ball.prototype.update = save;
    Game.sound = savedSound;
    Game.policy.updateTurnOutcome = savedPolicyUpdate;
  }
  return {white: idxWhite, paths: paths, inhole: inhole, steps: steps, started: started, whitePos: whitePos,
          colors: balls.map(b => b.color === Color.white ? 'white' : b.color === Color.black ? 'black' : (b.color === Color.red ? 'red' : 'yellow'))};
}
"""

LAYOUT_JS = r"""
(args) => {
  const W = Game.gameWorld;
  const balls = W.balls;
  for (let i = 0; i < balls.length; i++) {
    const b = balls[i];
    const p = args.positions[i];
    b.position = new Vector2(p[0], p[1]);
    b.initPos = new Vector2(p[0], p[1]);
    b.velocity = Vector2.zero; b.moving = false;
    const on = p[2] !== false;
    b.inHole = !on; b.visible = on;
  }
  const s = W.stick;
  s.trackMouse = args.track;
  s.rotation = args.rotation;
  s.position = W.whiteBall.position;
  s.visible = true; s.shooting = false; s.power = 0; s.origin = new Vector2(970, 11);
  Game.policy.turnPlayed = false; Game.policy.foul = false;
  Game.policy.updateTurnOutcome = function () {};
  return balls.length;
}
"""

STATE_JS = r"""
() => {
  const W = Game.gameWorld;
  const c = Canvas2D._canvas.getBoundingClientRect();
  return {
    dpr: window.devicePixelRatio, canvas: [c.left, c.top, c.width, c.height],
    scale: [Canvas2D.scale.x, Canvas2D.scale.y], offset: [Canvas2D.offset.x, Canvas2D.offset.y],
    inner: [window.innerWidth, window.innerHeight], screen: [window.screenX, window.screenY],
    balls: W.balls.map(b => ({x: b.position.x, y: b.position.y, visible: b.visible && !b.inHole,
      color: b.color === Color.white ? 'white' : b.color === Color.black ? 'black' : (b.color === Color.red ? 'red' : 'yellow')})),
    stick: {rotation: W.stick.rotation, visible: W.stick.visible},
    mouse: [Mouse.position.x, Mouse.position.y]
  };
}
"""


class _Server:
    def __init__(self, root: str):
        handler = functools.partial(_QuietHandler, directory=root)
        self.httpd = socketserver.ThreadingTCPServer(("127.0.0.1", 0), handler)
        self.httpd.handle_error = lambda *a: None
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


class ClassicPool:
    def __init__(self, headless: bool = True, viewport=(1500, 825), dpr: float = 1.0, window_pos=None,
                 app_mode: bool = False, window_size=None):
        from playwright.sync_api import sync_playwright

        if not os.path.isdir(GAME_DIR):
            raise SystemExit("game missing: python -m bench.fetch_testbeds")
        self.server = _Server(GAME_DIR)
        self.pw = sync_playwright().start()
        args = ["--autoplay-policy=no-user-gesture-required", "--mute-audio"]
        if window_pos is not None:
            args.append(f"--window-position={window_pos[0]},{window_pos[1]}")
        if window_size is not None:
            args.append(f"--window-size={window_size[0]},{window_size[1]}")
        if app_mode:
            args.append(f"--app=http://127.0.0.1:{self.server.port}/index.html")
        try:
            self.browser = self.pw.chromium.launch(headless=headless, args=args)
        except Exception:
            # bundled build unusable: fall back to installed Chrome, separate throwaway profile
            self.browser = self.pw.chromium.launch(headless=headless, args=args, channel="chrome")
        if headless:
            self.ctx = self.browser.new_context(viewport={"width": viewport[0], "height": viewport[1]},
                                               device_scale_factor=dpr)
        else:
            self.ctx = self.browser.new_context(no_viewport=True)
        self.page = self.ctx.new_page()
        self.page.goto(f"http://127.0.0.1:{self.server.port}/index.html")
        self.page.wait_for_function("typeof Game !== 'undefined' && Game.gameWorld !== undefined", timeout=30000)
        self.page.evaluate("() => { AI_ON = false; Game.sound = false; SOUND_ON = false;"
                           " Game.mainMenu.active = false; GAME_STOPPED = false; Game.startNewGame(); }")
        time.sleep(5.8)  # the game shows its controls card for 5 s
        self.page.evaluate("() => { Game.policy.updateTurnOutcome = function () {}; }")
        self.sprite_off = {c: _sprite_offset(f) for c, f in
                           (("white", "spr_ball2.png"), ("red", "spr_redBall2.png"), ("yellow", "spr_yellowBall2.png"),
                            ("black", "spr_blackBall2.png"))}

    def close(self):
        try:
            self.browser.close()
            self.pw.stop()
        finally:
            self.server.close()

    # ---------------------------------------------------------- control
    def set_layout(self, positions, rotation: float, track_mouse: bool = False) -> None:
        self.page.evaluate(LAYOUT_JS, {"positions": [list(p) for p in positions], "rotation": rotation,
                                       "track": track_mouse})
        self.page.wait_for_timeout(80)  # a couple of frames

    def state(self) -> dict:
        return self.page.evaluate(STATE_JS)

    def simulate(self, power: float, rotation: float, substeps: int = 20, max_steps: int = 200000) -> dict:
        return self.page.evaluate(SIM_JS, {"power": power, "rotation": rotation, "substeps": substeps,
                                           "maxSteps": max_steps})

    def screenshot(self) -> np.ndarray:
        png = self.page.screenshot(type="png")
        return cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)

    # ---------------------------------------------------------- mapping
    @staticmethod
    def to_px(st: dict, pts) -> np.ndarray:
        """game units -> screenshot pixels (viewport px * DPR)."""
        p = np.asarray(pts, float)
        dpr = st["dpr"]
        return (np.asarray(st["offset"]) + p * np.asarray(st["scale"])) * dpr

    def random_layout(self, rng: np.random.Generator, n_obj: int | None = None):
        """16 entries in the game's ball order (last = white)."""
        n_total = 16
        n_obj = int(rng.integers(1, 16)) if n_obj is None else n_obj
        lo = np.array([BORDER + 19 + 1, BORDER + 19 + 1])
        hi = np.array([GAME_W - BORDER - 19 - 1, GAME_H - BORDER - 19 - 1])
        placed = []
        for _ in range(4000):
            if len(placed) == n_obj + 1:
                break
            p = rng.uniform(lo, hi)
            if any(math.dist(p, h) < HOLE_R[k] + 22 for k, h in HOLES.items()):
                continue
            if any(math.dist(p, q) < BALL_D + 1.0 for q in placed):
                continue
            placed.append(p)
        white = placed[0]
        objs = placed[1:]
        positions = []
        on_ids = set(rng.choice(15, len(objs), replace=False).tolist())
        it = iter(objs)
        for i in range(15):
            positions.append((*next(it), True) if i in on_ids else (-500.0, -500.0, False))
        positions.append((*white, True))
        return positions
