"""Shared parts of the per-game test beds in this folder.

A test bed serves a cloned open-source game from a local folder, opens it in
headless Chromium, puts balls where we want them, reads the positions and the
aim back from the game's own state and writes PNG + JSON in the label format
of bench/synth/README.md (the "real game" variant of make_classic_set.py).

Nothing here imports the detector.
"""
from __future__ import annotations

import atexit
import functools
import http.server
import json
import math
import os
import re
import socketserver
import threading

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "data")
TESTBEDS = os.path.join(DATA, "testbeds")
SEEN, MISSING = 0.35, 0.34     # a ball counts as drawn above SEEN; more than MISSING of them undrawn = wrong picture
OUT = os.path.join(DATA, "games")

# viewport width, height, device pixel ratio
CONFIGS = [(1280, 720, 1.0), (1600, 900, 1.0), (1920, 1080, 1.0), (1366, 768, 1.25), (1100, 700, 2.0)]


# ------------------------------------------------------------------ hosting
class _Quiet(http.server.SimpleHTTPRequestHandler):
    patches: dict = {}

    def log_message(self, *a):
        pass

    def do_GET(self):
        path = self.path.split("?")[0].lstrip("/") or "index.html"
        subs = self.patches.get(path)
        if subs is None:
            return super().do_GET()
        with open(os.path.join(self.directory, path), encoding="utf-8") as f:
            text = f.read()
        for old, new in subs:
            if old not in text:
                raise SystemExit(f"patch target missing in {path}: {old[:60]!r}")
            text = text.replace(old, new, 1)
        body = text.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", self.guess_type(path))
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class Server:
    """Local static server. `patches` = {path: [(old, new), ...]} edits files on the way out, never on disk."""

    def __init__(self, root: str, patches: dict | None = None):
        handler = type("H", (_Quiet,), {"patches": patches or {}})
        self.httpd = socketserver.ThreadingTCPServer(("127.0.0.1", 0), functools.partial(handler, directory=root))
        self.httpd.daemon_threads = True
        self.httpd.handle_error = lambda *a: None
        self.port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}/"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()


_polite = None


def be_polite() -> None:
    """Keep a run out of the way of everything else on the PC. Called before any browser starts.

    Below-normal priority for this process, one run at a time (a second one waits), and a job object that holds every
    child at the same priority: Chromium raises its own graphics process above normal, so inheriting is not enough.
    The job also ends the browser with this process, however the run stops."""
    global _polite
    if _polite is not None or os.name != "nt":
        return
    import ctypes
    from ctypes import wintypes as w

    class Basic(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", w.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", w.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", w.DWORD), ("SchedulingClass", w.DWORD)]

    class Extended(ctypes.Structure):
        _fields_ = [("Basic", Basic), ("Io", ctypes.c_uint64 * 6), ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t)]

    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetCurrentProcess.restype = w.HANDLE
    k.SetPriorityClass.argtypes = [w.HANDLE, w.DWORD]
    k.CreateMutexW.argtypes, k.CreateMutexW.restype = [w.LPVOID, w.BOOL, w.LPCWSTR], w.HANDLE
    k.WaitForSingleObject.argtypes = [w.HANDLE, w.DWORD]
    k.CreateJobObjectW.argtypes, k.CreateJobObjectW.restype = [w.LPVOID, w.LPCWSTR], w.HANDLE
    k.SetInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int, w.LPVOID, w.DWORD]
    k.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]

    BELOW_NORMAL, KILL_ON_CLOSE, LIMIT_PRIORITY, WAIT_TIMEOUT = 0x4000, 0x2000, 0x20, 0x102
    me = k.GetCurrentProcess()
    k.SetPriorityClass(me, BELOW_NORMAL)
    lock = k.CreateMutexW(None, False, "Local\\cuepilot-bench-games")
    if k.WaitForSingleObject(lock, 0) == WAIT_TIMEOUT:
        print("another bench.games run is active, waiting for it", flush=True)
        k.WaitForSingleObject(lock, 0xFFFFFFFF)
    job = k.CreateJobObjectW(None, None)
    info = Extended()
    info.Basic.LimitFlags, info.Basic.PriorityClass = KILL_ON_CLOSE | LIMIT_PRIORITY, BELOW_NORMAL
    if not (k.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
            and k.AssignProcessToJobObject(job, me)):
        print("warning: could not hold the browser at low priority, error", ctypes.get_last_error(), flush=True)
    _polite = (lock, job)       # both stay open until the process ends


_browsers: dict = {}


def browser(gl: bool):
    """The browser of this run: started once, shared by every window size, gone when the process ends."""
    b = _browsers.get(gl)
    if b is not None and b.is_connected():
        return b
    be_polite()
    from playwright.sync_api import sync_playwright

    if "pw" not in _browsers:
        _browsers["pw"] = sync_playwright().start()
        atexit.register(close_browsers)
    args, how = ["--mute-audio", "--autoplay-policy=no-user-gesture-required"], {}
    if gl and os.environ.get("BENCH_SOFTWARE_GL") == "1":       # only for a PC without a usable graphics card
        args += ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]
    elif gl:        # the graphics card needs the full Chromium; the small headless shell only draws in software
        args += ["--use-angle=d3d11", "--ignore-gpu-blocklist"]
        how["channel"] = "chromium"
    b = _browsers[gl] = _browsers["pw"].chromium.launch(headless=True, args=args, timeout=600000, **how)
    return b


def close_browsers() -> None:
    for key in [k for k in _browsers if k != "pw"] + ["pw"]:
        b = _browsers.pop(key, None)
        try:
            if b is not None:
                b.stop() if key == "pw" else b.close()
        except Exception:
            pass


class Bed:
    """One game in one headless window. Everything outside localhost is blocked."""

    name = ""           # folder under bench/data/games
    folder = ""         # folder under bench/data/testbeds
    entry = "index.html"
    patches: dict = {}
    extra_files: dict = {}   # url regex -> local file, for libraries the game loads from a CDN
    gl = False

    def __init__(self, viewport=(1280, 720), dpr: float = 1.0, **kw):
        root = os.path.join(TESTBEDS, self.folder)
        if not os.path.isdir(root):
            raise SystemExit(f"{self.folder} missing: python -m bench.games.fetch")
        self.viewport, self.dpr, self.opts = viewport, dpr, kw
        self.server = Server(root, self.patches)
        self.browser = browser(self.gl)
        self.ctx = self.browser.new_context(viewport={"width": viewport[0], "height": viewport[1]},
                                            device_scale_factor=dpr)
        self.page = self.ctx.new_page()
        self.page.set_default_timeout(600000)       # a busy PC can take minutes to load a page at low priority
        self.errors: list[str] = []
        self.page.on("pageerror", lambda e: self.errors.append(str(e)[:200]))
        self.page.route("**/*", self._route)
        try:
            self.start()
        except Exception:
            self.close()
            raise

    def _route(self, route):
        u = route.request.url
        if u.startswith((self.server.url, "data:", "blob:")):
            return route.continue_()
        for pat, local in self.extra_files.items():
            if re.search(pat, u):
                return route.fulfill(path=os.path.join(TESTBEDS, local))
        return route.abort()

    def start(self):
        self.page.goto(self.server.url + self.entry)

    def close(self):
        for stop in (self.ctx.close, self.server.close):
            try:
                stop()
            except Exception:
                pass

    def js(self, code: str, arg=None):
        return self.page.evaluate(code, arg)

    def shot(self) -> np.ndarray:
        # two animation frames: the game has then drawn what was set before this call
        self.js("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(() => r())))")
        png = self.page.screenshot(type="png")
        return cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)

    # each game fills these in
    def configs(self):
        return CONFIGS

    def sample(self, rng) -> tuple[np.ndarray, dict] | None:
        raise NotImplementedError


# ------------------------------------------------------------------ geometry
def ball(kind: str, number: int, center_px) -> dict:
    """`number` doubles as `game_index`, so both label readers find the ball."""
    return {"kind": kind, "number": int(number), "game_index": int(number),
            "center_px": [round(float(center_px[0]), 3), round(float(center_px[1]), 3)]}


def pool_kind(n: int) -> str:
    return "cue" if n == 0 else "eight" if n == 8 else "solid" if n < 8 else "stripe"


def random_points(rng, n: int, lo, hi, min_dist: float, avoid=(), edge_bias: float = 0.12):
    """Up to n points in the rectangle lo..hi, at least min_dist apart, outside the `avoid` circles (x, y, r)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    pts: list[np.ndarray] = []
    for _ in range(6000):
        if len(pts) == n:
            break
        p = rng.uniform(lo, hi)
        if rng.random() < edge_bias:         # some balls frozen on a cushion
            k = int(rng.integers(2))
            p[k] = lo[k] if rng.random() < 0.5 else hi[k]
        elif pts and rng.random() < 0.10:    # some balls touching another one
            q = pts[int(rng.integers(len(pts)))]
            t = rng.uniform(0, 2 * math.pi)
            p = q + (min_dist * 1.002) * np.array([math.cos(t), math.sin(t)])
            if np.any(p < lo) or np.any(p > hi):
                continue
        if any(math.hypot(p[0] - a[0], p[1] - a[1]) < a[2] for a in avoid):
            continue
        if any(np.linalg.norm(p - q) < min_dist for q in pts):
            continue
        pts.append(p)
    return pts


def random_aim(rng, cue, objs, contact: float, p_ball: float = 0.65) -> float:
    """An angle (table units, y as given): mostly into an object ball at a random cut, else anywhere."""
    if len(objs) and rng.random() < p_ball:
        v = np.asarray(objs[int(rng.integers(len(objs)))]) - cue
        d = float(np.linalg.norm(v))
        half = math.asin(min(1.0, 0.95 * contact / max(d, contact)))
        return math.atan2(v[1], v[0]) + rng.uniform(-half, half)
    return float(rng.uniform(-math.pi, math.pi))


def trace(cue, angle: float, objs, contact: float, lo, hi, pockets=(), max_bounces: int = 2,
          min_t: float = 1e-9) -> dict:
    """Straight-line shot in the game's own units.

    objs: list of (id, x, y). lo/hi: where the ball CENTRE turns round at the cushions. pockets: (x, y, r) circles
    that swallow a ball centre. Returns the polyline of the cue ball up to its first ball, pocket or bounce number
    max_bounces + 1, and the object ball's line.
    """
    p = np.asarray(cue, float)
    d = np.array([math.cos(angle), math.sin(angle)])
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    path, bounces = [p.copy()], []

    def circle(p, d, c, r):
        f = p - np.asarray(c, float)
        b, c0 = f @ d, f @ f - r * r
        disc = b * b - c0
        if disc < 0:
            return None
        t = -b - math.sqrt(disc)
        if t > min_t:
            return t
        # already touching and moving in: contact now
        return 0.0 if c0 <= 1e-6 * r * r and b < 0 else None

    def wall(p, d):
        best = None
        for k in range(2):
            if abs(d[k]) < 1e-12:
                continue
            t = ((hi[k] if d[k] > 0 else lo[k]) - p[k]) / d[k]
            t = max(t, 0.0)
            if best is None or t < best[0]:
                best = (t, k)
        return best

    def pocket(p, d):
        best = None
        for i, (x, y, r) in enumerate(pockets):
            t = circle(p, d, (x, y), r)
            if t is not None and (best is None or t < best[0]):
                best = (t, i)
        return best

    out = {"first_hit": None, "ghost": None, "object_path": None, "cue_end": None, "bounces": bounces}
    for _ in range(max_bounces + 1):
        tw, k = wall(p, d)
        tp = pocket(p, d)
        hits = [(t, i, o) for i, o in enumerate(objs) if (t := circle(p, d, o[1:3], contact)) is not None]
        tb = min(hits, key=lambda h: h[0]) if hits else None
        if tb and tb[0] <= tw and (tp is None or tb[0] <= tp[0]):
            g = p + tb[0] * d
            path.append(g)
            o = np.array(tb[2][1:3], float)
            n = (o - g) / np.linalg.norm(o - g)
            tw2, _ = wall(o, n)
            tp2 = pocket(o, n)
            end = o + min(tw2, tp2[0] if tp2 else 1e18) * n
            out.update(first_hit=int(tb[2][0]), ghost=g, object_dir=n, object_path=[o, end], cue_end="ball",
                       object_end="pocket" if tp2 and tp2[0] < tw2 else "cushion")
            break
        if tp is not None and tp[0] <= tw:
            path.append(p + tp[0] * d)
            out["cue_end"] = "pocket"
            break
        p = p + tw * d
        path.append(p.copy())
        if len(bounces) == max_bounces:
            out["cue_end"] = "cushion"
            break
        bounces.append(p.copy())
        d = d.copy()
        d[k] = -d[k]
    out["path"] = path
    return out


def truth_px(tr: dict, to_px, **extra) -> dict:
    """The trace as the `truth` label block, mapped with to_px (points -> pixels)."""
    f = lambda pts: np.asarray(to_px(np.asarray(pts, float).reshape(-1, 2))).round(3).tolist()
    t = {"cue_path_px": f(tr["path"]), "cue_end": tr["cue_end"], "first_hit": tr["first_hit"],
         "ghost_px": f([tr["ghost"]])[0] if tr["ghost"] is not None else None,
         "pre_bounces_px": f(tr["bounces"]) if tr["bounces"] else [],
         "object_dir": None, "object_path_px": None, "white_pocketed": tr["cue_end"] == "pocket"}
    if tr["object_path"] is not None:
        op = f(tr["object_path"])
        v = np.subtract(op[1], op[0])
        n = float(np.linalg.norm(v))
        t.update(object_path_px=op, object_end=tr.get("object_end"),
                 object_dir=(v / n).round(6).tolist() if n > 1e-6 else None)
    t.update(extra)
    return t


def write(out_dir: str, name: str, img: np.ndarray, rec: dict) -> None:
    os.makedirs(out_dir, exist_ok=True)
    cv2.imwrite(os.path.join(out_dir, name + ".png"), img)
    rec = {"source": rec.pop("source"), "image": name + ".png", "width": img.shape[1], "height": img.shape[0], **rec}
    with open(os.path.join(out_dir, name + ".json"), "w") as f:
        json.dump(rec, f, indent=0)


def run(cls, argv=None):
    """Command line shared by every game: python -m bench.games.<name> [--per-config N] [--seed S]"""
    import argparse

    ap = argparse.ArgumentParser(description=cls.__doc__)
    ap.add_argument("--out", default=os.path.join(OUT, cls.name))
    ap.add_argument("--per-config", type=int, default=12)
    ap.add_argument("--seed", type=int, default=77)
    a = ap.parse_args(argv)
    if os.path.isdir(a.out):
        for f in os.listdir(a.out):
            if re.fullmatch(r"\d{5}\.(png|json)", f):
                os.remove(os.path.join(a.out, f))
    rng = np.random.default_rng(a.seed)
    n = 0
    for cfg in cls.configs(cls):
        vw, vh, dpr, *kw = cfg
        made = tries = crashes = bad = 0
        last = None
        while made < a.per_config and tries < a.per_config * 4:
            bed = None
            try:
                bed = cls(viewport=(vw, vh), dpr=dpr, **(kw[0] if kw else {}))
                while made < a.per_config and tries < a.per_config * 4:
                    tries += 1
                    r = bed.sample(rng)
                    if r is None:
                        continue
                    img, rec = r
                    why = stale(img, rec, last)
                    if why:
                        bad += 1
                        print("rejected:", why, flush=True)
                        if bad % 3 == 0:
                            raise RuntimeError("the page does not draw what it was given")
                        continue
                    last = img
                    rec.setdefault("source", cls.name)
                    rec.update(dpi_scale=dpr, viewport=[vw, vh])
                    write(a.out, f"{n:05d}", img, rec)
                    n += 1
                    made += 1
            except Exception as e:      # a page can die when the PC is short of memory: open a new one
                crashes += 1
                print("reopening after:", str(e).splitlines()[0][:120], flush=True)
                if crashes > 4:
                    raise
            finally:
                if bed is not None:
                    bed.close()
        print(f"{cls.name} {vw}x{vh}@{dpr} {kw[0] if kw else ''}: {made} frames ({n} total, {tries - made} rejected)",
              flush=True)


# ------------------------------------------------------------------ checking
def seen_balls(img: np.ndarray, lab: dict, tol: float = 26.0) -> np.ndarray:
    """For each labelled ball: share of its disc that does not look like the cloth right around it (0..1).

    A ball that is not in the picture scores near 0. The cloth colour is the median of a ring outside the ball, leaving
    out whatever other labelled balls cover."""
    im = img.astype(np.float32)
    h, w = im.shape[:2]
    r = float(lab["ball_radius_px"])
    ctr = np.array([b["center_px"] for b in lab["balls"]], float)
    k = int(math.ceil(2.4 * r))
    out = []
    for i, (x, y) in enumerate(ctr):
        x0, y0 = int(round(x)) - k, int(round(y)) - k
        ys, xs = np.mgrid[max(y0, 0):min(y0 + 2 * k + 1, h), max(x0, 0):min(x0 + 2 * k + 1, w)]
        if xs.size == 0:
            out.append(0.0)
            continue
        d = np.hypot(xs - x, ys - y)
        ring = (d > 1.5 * r) & (d < 2.3 * r)
        for j, (u, v) in enumerate(ctr):
            if j != i and math.hypot(u - x, v - y) < 4 * r:
                ring &= np.hypot(xs - u, ys - v) > 1.3 * r
        disc = d < 0.8 * r
        px = im[ys, xs]
        if not disc.any() or ring.sum() < 12:
            out.append(1.0)         # boxed in by other balls: nothing to compare with
            continue
        out.append(float((np.abs(px[disc] - np.median(px[ring], axis=0)).max(axis=1) > tol).mean()))
    return np.array(out)


def stale(img: np.ndarray, lab: dict, before: np.ndarray | None = None) -> str:
    """Why the picture cannot belong to the label, or "" if it does.

    Catches a screenshot taken before the game drew the new layout: labelled balls are missing from the picture, or the
    picture is the previous one again."""
    if before is not None and before.shape == img.shape:
        changed = (np.abs(img.astype(np.int16) - before.astype(np.int16)).max(axis=2) > 24).sum()
        if changed < math.pi * lab["ball_radius_px"] ** 2:
            return "same picture as the frame before"
    s = seen_balls(img, lab)
    if (s < SEEN).mean() > MISSING:
        return f"{int((s < SEEN).sum())} of {len(s)} labelled balls are not in the picture"
    return ""


def draw(img: np.ndarray, lab: dict) -> np.ndarray:
    """Labels on top of the frame, thin lines so an offset shows."""
    o = img.copy()
    S = 16
    P = lambda p: tuple(int(round(v * S)) for v in p)
    col = {"cue": (255, 0, 255), "eight": (0, 165, 255), "solid": (0, 255, 255), "stripe": (255, 255, 0)}
    c = np.array(lab["table"]["cushion_corners_px"], float)
    cv2.polylines(o, [np.round(c * S).astype(int)], True, (0, 0, 255), 1, cv2.LINE_AA, 4)
    b = lab["table"].get("bounce_corners_px")
    if b:
        cv2.polylines(o, [np.round(np.array(b) * S).astype(int)], True, (255, 160, 0), 1, cv2.LINE_AA, 4)
    for q in lab["balls"]:
        r = q.get("radius_px") or lab["ball_radius_px"]
        cv2.circle(o, P(q["center_px"]), int(round(r * S)), col.get(q["kind"], (0, 255, 0)), 1, cv2.LINE_AA, 4)
        cv2.circle(o, P(q["center_px"]), 1 * S, (0, 0, 255), -1, cv2.LINE_AA, 4)
        if q.get("uncertain"):
            cv2.putText(o, "?", tuple(int(v) for v in q["center_px"]), 0, 0.6, (0, 0, 255), 2)
    t = lab.get("truth") or {}
    if t.get("cue_path_px"):
        cv2.polylines(o, [np.round(np.array(t["cue_path_px"]) * S).astype(int)], False, (255, 255, 255), 1, cv2.LINE_AA, 4)
    if t.get("ghost_px"):
        cv2.circle(o, P(t["ghost_px"]), int(round(lab["ball_radius_px"] * S)), (255, 255, 255), 1, cv2.LINE_AA, 4)
    if t.get("object_path_px"):
        cv2.polylines(o, [np.round(np.array(t["object_path_px"]) * S).astype(int)], False, (0, 255, 0), 1, cv2.LINE_AA, 4)
    cue = lab.get("cue")
    k = next((q for q in lab["balls"] if q["kind"] == "cue"), None)
    if cue and k and cue.get("angle_px") is not None:
        a, L = cue["angle_px"], 4 * lab["ball_radius_px"]
        e = (k["center_px"][0] + L * math.cos(a), k["center_px"][1] + L * math.sin(a))
        cv2.line(o, P(k["center_px"]), P(e), (255, 0, 255), 1, cv2.LINE_AA, 4)
    return o


def blob(before: np.ndarray, after: np.ndarray, near, r: float, thr: int = 40):
    """Centre and radius of what changed near a point between two frames (a ball present / absent)."""
    d = np.abs(before.astype(int) - after.astype(int)).max(axis=2)
    x0, y0 = int(max(near[0] - 3 * r, 0)), int(max(near[1] - 3 * r, 0))
    w = d[y0:int(near[1] + 3 * r) + 1, x0:int(near[0] + 3 * r) + 1]
    m = (w > thr).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n < 2:
        return None
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    cs, _ = cv2.findContours((lab == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=len)
    hull = np.zeros_like(m)
    cv2.drawContours(hull, [c], -1, 1, -1)
    ys, xs = np.nonzero(hull)
    return (x0 + xs.mean(), y0 + ys.mean(), math.sqrt(len(xs) / math.pi),
            (xs.max() - xs.min() + 1) / 2, (ys.max() - ys.min() + 1) / 2)


def check_pixels(bed: "Bed", place, spots, to_px, r_px: float, thr: int = 40) -> np.ndarray:
    """Measure the drawn ball at several spots against the label mapping.

    place(xy or None) puts a single object ball at xy (table units) or takes it away. Returns rows of
    (dx, dy, r_area, r_w, r_h) in screenshot pixels, drawn minus labelled.
    """
    place(None)
    empty = bed.shot()
    rows = []
    for s in spots:
        place(s)
        img = bed.shot()
        q = np.asarray(to_px(np.asarray([s], float)))[0]
        b = blob(empty, img, q, r_px, thr)
        rows.append([np.nan] * 5 if b is None else [b[0] - q[0], b[1] - q[1], b[2], b[3], b[4]])
    return np.array(rows)


def played(sim: dict, start, contact: float, to_px, max_pre: int = 3) -> dict:
    """Truth block from a shot the game's own engine played.

    sim: path (cue ball centre per step, index 0 = before the first step), hit (step of the first ball contact or
    None), obj (id), obj_at (its centre), obj_path (its centre from the hit step on), obj_next (step of its next
    event or None), cush (steps of the cue ball's cushion hits), pot (step or None). Units: the game's own.
    `ghost_px` is the exact touching position on the run in (engines stop up to one step away from it);
    `object_dir` is what the engine did, `object_dir_ideal` the line of centres.
    """
    f = lambda pts: np.asarray(to_px(np.asarray(pts, float).reshape(-1, 2)))[:, :2]
    path = np.array(sim["path"], float)
    hit, pot = sim.get("hit"), sim.get("pot")
    last = hit if hit is not None else pot if pot is not None else len(path) - 1
    cush = [s for s in sim["cush"] if s < last or (hit is None and s <= last)]
    pre = [path[s] for s in cush][:max_pre]
    t = {"cue_path_px": None, "cue_end": "ball" if hit is not None else "pocket" if pot is not None else "rest",
         "first_hit": None, "ghost_px": None, "pre_bounces_px": f(pre).round(3).tolist() if pre else [],
         "object_dir": None, "object_path_px": None, "white_pocketed": hit is None and pot is not None}
    end = path[min(last, len(path) - 1)]
    if hit is not None:
        obj = np.array(sim["obj_at"], float)
        b = path[max(hit - 1, 0)]
        a = path[max(hit - 40, cush[-1] if cush else 0, 0)]
        g, L = b, float(np.linalg.norm(b - a))
        if L > 1e-9 * contact:
            d = (b - a) / L
            w = a - obj
            q = w @ d
            disc = q * q - (w @ w - contact * contact)
            if disc >= 0:
                g = a + (-q - math.sqrt(disc)) * d
        op = np.array(sim["obj_path"], float)
        nxt = sim.get("obj_next")
        e = min(nxt - hit if nxt is not None else len(op) - 1, len(op) - 1)
        moved = np.linalg.norm(op[: e + 1] - obj, axis=1)
        far = np.nonzero(moved > 0.15 * contact)[0]
        v = np.subtract(*f([obj, g]))
        ideal = v / np.linalg.norm(v)
        t.update(first_hit=int(sim["obj"]), ghost_px=f([g])[0].round(3).tolist(), object_dir_ideal=ideal.round(6).tolist())
        o = f([obj])[0]
        went = np.subtract(*f([op[far[0]], obj])) if len(far) else np.zeros(2)
        went = went / (np.linalg.norm(went) or 1.0)
        # Friction between balls turns the object ball by 8 degrees at most. More than 10, or no free run at all, means it
        # was frozen against a rail or another ball: then the line of centres is the only fair answer.
        if len(far) and float(went @ ideal) > math.cos(math.radians(10)):
            t["object_dir"] = went.round(6).tolist()
            t["object_path_px"] = [o.round(3).tolist(), f([op[e]])[0].round(3).tolist()]
        else:
            t.update(object_blocked=True, object_dir=ideal.round(6).tolist(),
                     object_path_px=[o.round(3).tolist(), (o + 3 * ideal).round(3).tolist()])
        end = g
    t["cue_path_px"] = f([path[0], *pre, end]).round(3).tolist()
    return t


# For engines without events: watch every ball's velocity from step to step. Evaluated in the page as a function of
# {read, step, cue, max}; read() returns [{x, y, vx, vy, on}, ...]. Gives the dict that played() takes.
TRACK = r"""
(o) => {
  const ci = o.cue; let k = 0, hit = null, obj = null, next = null, pot = null, s = o.read();
  const at = s.map(b => [b.x, b.y]), cush = [], path = [[s[ci].x, s[ci].y]], op = [];
  while (k < o.max) {
    k++; o.step(); const n = o.read(), a = s[ci], c = n[ci];
    if (hit === null) { const h = n.findIndex((b, i) => i !== ci && b.on && (b.vx || b.vy) && !(s[i].vx || s[i].vy)); if (h >= 0) { hit = k; obj = h; } }
    if (pot === null && !c.on) pot = k;
    if (c.on && hit !== k && (c.vx * a.vx < 0 || c.vy * a.vy < 0)) cush.push(k);
    if (hit !== null) {
      op.push([n[obj].x, n[obj].y]);
      if (k > hit && next === null) { const p = s[obj], q = n[obj], cr = Math.abs(p.vx * q.vy - p.vy * q.vx) / (Math.hypot(p.vx, p.vy) * Math.hypot(q.vx, q.vy) + 1e-30);
        if (!q.on || cr > 1e-6 || p.vx * q.vx + p.vy * q.vy < 0) next = k; }
    }
    path.push([c.x, c.y]); s = n;
    if (next !== null || pot !== null || !n.some(b => b.on && (b.vx || b.vy))) break;
  }
  return {path, hit, obj, obj_at: obj === null ? null : at[obj], obj_path: op, obj_next: next, cush, pot};
}
"""


def sample_layout(rng, n: int, cue: int, lo, hi, contact: float, pockets, others=None):
    """Random board: list of (x, y, on) for n balls (index `cue` always on), and an aim angle."""
    r = contact / 2
    others = [i for i in range(n) if i != cue] if others is None else others
    on = set(rng.choice(others, int(rng.integers(1, len(others) + 1)), replace=False).tolist()) | {cue}
    pts = random_points(rng, len(on), lo, hi, 1.01 * contact, [(x, y, q + 0.4 * r) for x, y, q in pockets])
    if len(pts) < len(on):
        return None
    it = iter(pts[j] for j in rng.permutation(len(pts)))
    pos = [(*map(float, next(it)), 1) if i in on else (0.0, 0.0, 0) for i in range(n)]
    ang = random_aim(rng, np.array(pos[cue][:2]), [np.array(p[:2]) for i, p in enumerate(pos) if p[2] and i != cue], contact)
    return pos, ang


def table_block(f, scale: float, nose, bounce, contact: float, pockets) -> dict:
    """nose, bounce: (x0, y0, x1, y1) in game units; the drawn cushion edge and where ball centres turn round."""
    rect = lambda q: [[q[0], q[1]], [q[2], q[1]], [q[2], q[3]], [q[0], q[3]]]
    return {"cushion_corners_px": f(rect(nose)).round(3).tolist(), "bounce_corners_px": f(rect(bounce)).round(3).tolist(),
            "physics_bounce_inset_px": (bounce[0] - nose[0]) * scale, "contact_distance_px": contact * scale,
            "pockets_px": [[*f([p[:2]])[0].round(2).tolist(), round(p[2] * scale, 2)] for p in pockets]}
