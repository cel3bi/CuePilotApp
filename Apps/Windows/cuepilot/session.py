"""One running overlay.

capture -> board thread (table, balls, best shots)  \\
        -> aim thread   (exact cue angle per frame)  -> overlay loop (display rate)

The aim thread never waits for the board thread: it keeps using the last
board until a newer one is ready.
"""
from __future__ import annotations

import json
import math
import threading
import time
import traceback
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import winapi
from .advisor import choose, find_shots, judge, legal_targets
from .aimline import tilt_from
from .calibrate import Profile, ShotObserver, apply_profile, load_profiles, save_profiles
from .capture import Capture, Target
from .geometry import predict_shot
from .overlay import Overlay
from .render import build_guidance, draw_advice, draw_guidance
from .tracking import CursorAimLearner, SnapAngle
from .vision import Analyzer

MOD_ALT, MOD_CONTROL, MOD_NOREPEAT = 0x1, 0x2, 0x4000
KEYS = {1: ("H", "show"), 2: ("Q", "quit"), 3: ("1", "open"), 4: ("2", "solids"), 5: ("3", "stripes"), 6: ("4", "any"),
        7: ("B", "best"), 8: ("T", "pin")}


@dataclass
class Options:
    side: str = "open"              # open | solids | stripes | any
    lines: bool = True              # draw the shot being aimed
    best: bool = True               # draw the best shot
    banks: bool = False             # consider one-rail banks too
    show: bool = True
    always: bool = False            # draw even when the game isn't in front
    cursor: bool = True             # let the mouse drive the aim once it's proven to
    learn: bool = True
    cue_bounces: int = 3
    object_bounces: int = 2
    thickness: int = 0              # 0 = by ball size
    marks: bool = False
    pin: tuple | None = None        # screen px of a ball to aim at


@dataclass
class Plan:
    """What the board thread worked out for one board."""
    legal: list = field(default_factory=list)     # indices into scene.balls
    left: dict = field(default_factory=dict)
    shots: list = field(default_factory=list)     # Shot, target = index into scene.balls
    paths: list = field(default_factory=list)     # object-ball path per shot, table units


@dataclass
class Published:
    seq: int
    scene: object
    plan: Plan
    R: float
    origin: tuple
    t_capture: float
    t_done: float


@dataclass
class Status:
    """For the panel."""
    head: str = "Starting"
    line: str = ""
    good: bool | None = None        # True on target, False foul ahead
    foot: str = ""
    names: dict = field(default_factory=dict)
    error: str | None = None
    running: bool = True


def _qpc_to_perf(qpc: int) -> float:
    return time.perf_counter() - (winapi.qpc_100ns() - qpc) / 1e7


def pocket_name(table, pid) -> str:
    """Where a pocket is on screen, in words."""
    p = np.array([table.to_img(k.center) for k in table.pockets])
    c = p[[k.id for k in table.pockets].index(pid)]
    x, y = (c - p.min(0)) / np.maximum(np.ptp(p, axis=0), 1)
    v = "top" if y < 0.3 else "bottom" if y > 0.7 else "middle"
    h = "left" if x < 0.3 else "right" if x > 0.7 else "middle"
    return f"{v} {h}"


class Session(threading.Thread):
    def __init__(self, target: Target, options: Options | None = None, analyzer: Analyzer | None = None,
                 stats: str | None = None, seconds: float = 0, on_change=None):
        super().__init__(daemon=True)
        self.target, self.opt = target, options or Options()
        self.an = analyzer or Analyzer()
        self.status = Status()
        self.quit = False
        self.stats_path, self.seconds, self.on_change = stats, seconds, on_change
        self.latest: Published | None = None
        self.plan = Plan()
        self._board = None                     # (board, plan, cue patch)
        self._stale = threading.Event()
        self._shot_key = None
        self.frames = 0
        self.key = target.key if self.opt.learn else None
        self.saved = bool(target.hwnd)          # a screen or box can show any game: learn, but don't keep it
        self.profiles = load_profiles() if self.key and self.saved else {}
        if self.key in self.profiles:
            self.an.leans = [tuple(v) for v in self.profiles[self.key].lean]
            self.an.tilt = tilt_from(self.an.leans)

    # ---------------------------------------------------------- board
    def _make_plan(self, board) -> Plan:
        o, t = self.opt, board.table
        ids = [i for i in range(len(board.balls)) if i != board.cue]
        kinds = [board.kinds[i] for i in ids]
        legal, left = legal_targets(kinds, o.side)
        plan = Plan([ids[k] for k in legal], left)
        if board.cue is None:
            return plan
        c = t.to_table(board.balls[board.cue].center)
        pts = [t.to_table(board.balls[i].center) for i in ids]
        want = legal
        if o.pin is not None:
            fb = self.target.bounds() or (0, 0)
            d = [float(np.hypot(*(board.balls[i].center - (np.array(o.pin, float) - fb[:2])))) for i in ids]
            k = int(np.argmin(d)) if d else -1
            if k >= 0 and d[k] < 1.5 * board.R:
                want = [k]
        key = (o.side, o.banks, tuple(want), t.bounce_inset, t.contact, t.rebound,
               tuple(np.round(np.array([c, *pts]) / t.R * 12).astype(int).ravel().tolist()))
        if key == self._shot_key:
            plan.shots, plan.paths = self.plan.shots, self.plan.paths
            return plan
        self._shot_key = key
        for s in find_shots(t, c, pts, want, o.banks):
            pr = predict_shot(t, c, (math.cos(s.angle), math.sin(s.angle)), pts, object_bounces=1)
            s.target = ids[s.target]
            plan.shots.append(s)
            plan.paths.append(pr.object_path.points if pr.object_path else [])
        return plan

    def _board_loop(self, cap):
        last = 0
        while not self.quit and not cap.closed:
            self._stale.wait(0.12)
            self._stale.clear()
            f = cap.latest
            if f is None or f.seq == last:
                if self._board is not None and self._board[0] is not None:       # options may have changed
                    b = self._board[0]
                    self.plan = self._make_plan(b)
                    self._board = (b, self.plan, self._board[2])
                continue
            last = f.seq
            try:
                b = self.an.read_board(f.image)
                if b is None:
                    self._board = (None, Plan(), None)
                    continue
                if self.key:
                    apply_profile(b.table, self.profiles.get(self.key))
                self.plan = self._make_plan(b)
                self._board = (b, self.plan, self.an.patch(f.image, b) if b.cue is not None else None)
            except Exception:                       # one bad frame must not end the session
                self.status.error = traceback.format_exc()
                self._board = None
                self.an.reset()

    # ------------------------------------------------------------ aim
    def _aim_loop(self, cap):
        seq, hint, hinted, seen = 0, None, None, None
        observer = ShotObserver() if self.key else None
        while not self.quit and not cap.closed:
            f = cap.wait(seq, 0.25)
            if f is None:
                continue
            seq = f.seq
            t0 = time.perf_counter()
            cur = self._board
            if cur is None or cur[0] is None or cur[0].shape != f.image.shape:
                self._stale.set()
                if cur is not None and cur[0] is None:
                    self._publish(f, None, Plan(), None, t0)
                continue
            b, plan, patch = cur
            aim = None
            if b.cue is not None:
                if self.an.moved(self.an.patch(f.image, b), patch):
                    self._stale.set()                                # the cue ball is moving: new board first
                    hint = None
                else:
                    if hint is not None:
                        aim = self.an.read_aim(f.image, b, hint, 9.0)
                        if aim is not None and aim.confidence < 0.6:
                            aim = None
                    fresh = b is not hinted and b.hint is not None
                    if aim is not None and fresh and b.sure and math.cos(b.hint - aim.angle) < 0.97:
                        aim = None                                   # following the wrong line
                    if aim is None and b.hint is not None and (fresh or hint is not None):
                        aim = self.an.find_aim(f.image, b)           # once per board, then wait for a new one
                    if aim is None and hint is not None:
                        self._stale.set()
                    hinted = b
                    self.an.lost = aim is None or aim.confidence < 0.8 or (
                        b.hint is not None and math.cos(b.hint - aim.angle) < 0.97)    # 14 degrees off the board's own idea
                    hint = aim.angle if aim is not None else None
            self._publish(f, b, plan, aim, t0)
            if observer is not None and b is not seen:
                seen = b
                self._learn(observer, b, aim)

    def _publish(self, f, board, plan, aim, t0):
        self.frames += 1
        now = time.perf_counter()
        ms = {"total": (now - t0) * 1000}
        sc = self.an.scene(board, aim, ms) if board is not None else None
        self.latest = Published(f.seq, sc, plan, board.R if board else 0.0, f.origin, _qpc_to_perf(f.qpc), now)

    def _learn(self, observer, b, aim):
        objs = [x.center for i, x in enumerate(b.balls) if i != b.cue]
        cue = b.balls[b.cue].center if b.cue is not None else None
        got = observer.feed(b.table, cue, objs, aim.angle if aim else None, b.R, aim.stick if aim else None)
        if got and any(got.values()):
            p = self.profiles.setdefault(self.key, Profile())
            p.bounce_inset.extend(got["bounce_inset"])
            p.contact.extend(got["contact"])
            p.rebound.extend(got["rebound"])
            self.an.leans = self.an.leans[-59:] + got["lean"]
            self.an.tilt = tilt_from(self.an.leans) or self.an.tilt
            p.lean = list(self.an.leans)
            try:
                if self.saved:
                    save_profiles(self.profiles)
            except OSError:
                pass

    # -------------------------------------------------------- overlay
    def _hotkey(self, ident):
        what, o = KEYS[ident][1], self.opt
        if what == "quit":
            self.quit = True
        elif what in ("show", "best"):
            setattr(o, what, not getattr(o, what))
        elif what == "pin":
            p = winapi.cursor_pos()
            o.pin = None if o.pin is not None and math.hypot(p[0] - o.pin[0], p[1] - o.pin[1]) < 12 else p
        else:
            o.side, o.pin = what, None
        self._stale.set()
        if self.on_change:
            self.on_change()

    def changed(self):
        """Tell the board thread that an option changed."""
        self._stale.set()

    def run(self):
        try:
            self._run()
        except Exception:
            self.status.error = traceback.format_exc()
        finally:
            self.quit = True
            self.status.running = False

    def _run(self):
        o = self.opt
        cap = self.cap = Capture(self.target)
        cap.start()
        threads = [threading.Thread(target=f, args=(cap,), daemon=True) for f in (self._board_loop, self._aim_loop)]
        for t in threads:
            t.start()
        ov = Overlay(exclude_from_capture=not self.target.hwnd)
        ov.on_hotkey(self._hotkey)
        for i, (k, _) in KEYS.items():
            ov.register_hotkey(i, MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, ord(k))
        smooth, learner = SnapAngle(), CursorAimLearner()
        stats = open(self.stats_path, "w") if self.stats_path else None
        seen, last_aim, angle, src, drawn, shift = 0, 0.0, None, None, 0, 0
        t_start = t_fps = time.perf_counter()
        n_fps, fps, last_top = 0, 0, 0.0
        try:
            while not self.quit and ov.pump():
                now = time.perf_counter()
                if self.seconds and now - t_start > self.seconds:
                    break
                if cap.closed or not self.target.alive():
                    self.status.head, self.status.line = "Game closed", ""
                    break
                if now - t_fps > 1:
                    fps, n_fps, t_fps = (self.frames - n_fps) / (now - t_fps), self.frames, now
                cur = winapi.cursor_pos()
                learner.add_cursor(now, *cur)
                pub, fb = self.latest, self.target.bounds()
                sc = pub.scene if pub is not None else None
                if sc is None or sc.table is None or sc.cue_ball is None or fb is None:
                    if pub is not None:
                        self._say("No table found" if sc is None or sc.table is None else "Can't see the cue ball", "", None, "")
                    ov.hide()
                    winapi.dwm_flush()
                    continue
                origin = np.array(fb[:2], float)
                cue_img = sc.cue_ball.center
                cue_scr = cue_img + origin
                if pub.seq != seen:
                    seen = pub.seq
                    if sc.aim is not None:
                        last_aim = pub.t_capture
                        if o.cursor:
                            learner.observe(pub.t_capture, cue_scr, sc.aim.angle, 3 * pub.R)
                        angle, src = smooth(sc.aim.angle, pub.t_capture), sc.aim.source
                        shift = 0 if sc.aim.shift is None else sc.aim.shift
                ang, by, start = None, src, cue_img
                if o.cursor and learner.mode is not None and math.hypot(cur[0] - cue_scr[0], cur[1] - cue_scr[1]) > 2 * pub.R:
                    ang, by = learner.angle(cue_scr, cur), "cursor-" + learner.mode
                if ang is None and angle is not None and now - last_aim < 0.35:
                    ang, start = angle, cue_img + shift
                plan, t = pub.plan, sc.table
                ids = [i for i in range(len(sc.balls)) if i != sc.cue_index]
                g = verdict = shot = turn = None
                if ang is not None:
                    g = build_guidance(t, start, ang, [sc.balls[i].center for i in ids], pub.R, o.cue_bounces, o.object_bounces)
                    verdict = judge(g.prediction, [ids.index(i) for i in plan.legal])
                    tip = t.to_table(start + 10 * np.array([math.cos(ang), math.sin(ang)])) - t.to_table(start)
                    shot, turn = choose(plan.shots, tip)
                elif plan.shots:
                    shot = plan.shots[0]
                left = "  ".join(f"{plan.left[k]} {sc.names[k].lower()}" for k in ("solids", "stripes") if plan.left.get(k))
                self._report(sc, g, ids, verdict, shot, turn, f"{left}   {fps:.0f}/s   {(pub.t_done - pub.t_capture) * 1000:.0f} ms")
                if not o.show or not (o.always or self.target.in_front()) or not (o.lines or o.best):
                    ov.hide()
                    winapi.dwm_flush()
                    continue
                q = t.corners_px
                pad = 3.5 * pub.R + 8
                x0, y0 = np.floor(q.min(axis=0) - pad).astype(int)
                x1, y1 = np.ceil(q.max(axis=0) + pad).astype(int)
                canvas = ov.canvas(origin[0] + x0, origin[1] + y0, x1 - x0, y1 - y0)
                thick = o.thickness or max(1, int(round(pub.R / 7)))
                hit = ids[g.prediction.target] if g is not None and g.prediction.target is not None else None
                if o.best:
                    path = plan.paths[plan.shots.index(shot)] if shot is not None else None
                    done = verdict == "pot" and shot is not None and hit == shot.target
                    draw_advice(canvas, t, sc, plan.legal, None if done else shot, path, pub.R, (x0, y0), thick)
                if o.lines and g is not None:
                    draw_guidance(canvas, g, (x0, y0), thick, verdict=verdict)
                if o.marks:
                    for b in sc.balls:
                        c = np.round((b.center - (x0, y0)) * 16).astype(int)
                        for dx, dy in ((96, 0), (0, 96)):
                            cv2.line(canvas, (c[0] - dx, c[1] - dy), (c[0] + dx, c[1] + dy), (255, 0, 255, 255), 1, cv2.LINE_AA, 4)
                ov.present()
                if now - last_top > 2:                 # some games push themselves on top
                    ov.keep_on_top()
                    last_top = now
                done_t = time.perf_counter()
                drawn += 1
                if stats:
                    stats.write(json.dumps({
                        "t": round(done_t - t_start, 4), "seq": pub.seq, "src": by, "verdict": verdict,
                        "capture_to_analysis_ms": round((pub.t_done - pub.t_capture) * 1000, 2),
                        "capture_to_present_ms": round((done_t - pub.t_capture) * 1000, 2),
                        "analysis_ms": round(sc.timings.get("total", 0), 2),
                        "angle_deg": round(math.degrees(ang), 3) if ang is not None else None,
                        **({"origin": [int(origin[0]), int(origin[1])], "balls": [[round(float(v), 2) for v in b.center] for b in sc.balls],
                            "cue": [round(float(v), 2) for v in cue_img]} if o.marks else {}),
                    }) + "\n")
                winapi.dwm_flush()
        finally:
            self.quit = True
            self._stale.set()
            cap.stop()
            ov.close()
            if stats:
                stats.close()

    def _say(self, head, line, good, foot):
        st = self.status
        st.head, st.line, st.good, st.foot = head, line, good, foot

    def _report(self, sc, g, ids, verdict, shot, turn, foot):
        self.status.names = sc.names or {}
        t = sc.table
        word = {"solid": sc.names["solids"].lower().rstrip("s"), "stripe": sc.names["stripes"].lower().rstrip("s"), "eight": "8 ball"}
        if sc.names["solids"] != "Solids":
            word.update(solid=sc.names["solids"].lower() + " ball", stripe=sc.names["stripes"].lower() + " ball")
        name = lambda i: word.get(sc.kinds[i], "ball")
        tip = f"{name(shot.target)} to {pocket_name(t, shot.pocket)}{', one rail' if shot.rail else ''}" if shot else "No clear pot"
        if verdict is None:
            return self._say(tip.capitalize(), f"±{shot.margin:.1f}°" if shot else "", None, foot)
        if verdict == "scratch":
            return self._say("Scratch", "Easiest: " + tip if shot else tip, False, foot)
        if verdict == "wrong ball":
            return self._say("Wrong ball first", "Easiest: " + tip if shot else tip, False, foot)
        if verdict == "pot":
            p = g.prediction
            return self._say("On target", f"{name(ids[p.target])} to {pocket_name(t, p.object_path.pocket)}", True, foot)
        if shot is None:
            return self._say("No clear pot", "", None, foot)
        self._say(f"Turn {'↻' if turn > 0 else '↺'} {abs(turn):.1f}°", tip, None, foot)
