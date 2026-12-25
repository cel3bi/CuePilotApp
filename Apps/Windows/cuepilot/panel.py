"""The control window: what to watch, which side you're on, what to draw."""
from __future__ import annotations

import ctypes
import json
import os
import threading
import tkinter as tk
from tkinter import font as tkfont

from . import winapi
from .capture import Target, find_game
from .session import Options, Session

BG, LINE, FACE, HOT, ON, ACC = "#14201b", "#2f4a3e", "#22352c", "#2b4438", "#1f7a48", "#35e07a"
TEXT, SOFT, DIM, BAD = "#eef1ee", "#a9bdb2", "#7f958a", "#ff7a7a"
SETTINGS = os.path.join(os.environ.get("APPDATA", os.path.expanduser("~")), "CuePilot", "settings.json")
SAVED = ("side", "lines", "best", "banks", "always")


class Flat(tk.Label):
    """A flat button. on=None: plain button; True/False: a switch."""

    def __init__(self, parent, text, cmd, on=None, **kw):
        super().__init__(parent, text=text, bg=FACE, fg=TEXT, padx=8, pady=5, cursor="hand2", takefocus=1,
                         highlightthickness=1, highlightbackground=LINE, highlightcolor=ACC, **kw)
        self.cmd, self.on, self.hot, self.off = cmd, on, False, False
        self.bind("<Button-1>", self._go)
        self.bind("<Return>", self._go)
        self.bind("<space>", self._go)
        self.bind("<Enter>", lambda e: self._hot(True))
        self.bind("<Leave>", lambda e: self._hot(False))

    def _go(self, _):
        if not self.off:
            self.cmd()

    def _hot(self, v):
        self.hot = v
        self.paint()

    def set(self, on):
        self.on = on
        self.paint()

    def enable(self, v):
        self.off = not v
        self.configure(fg=TEXT if v else DIM, cursor="hand2" if v else "arrow")

    def paint(self):
        self.configure(bg=ON if self.on else HOT if self.hot and not self.off else FACE, highlightbackground=ACC if self.on else LINE)


class Panel:
    def __init__(self, target: Target | None = None, options: Options | None = None):
        self.opt = options or Options()
        self._load()
        self.session: Session | None = None
        self.analyzer = None
        self.finding = False
        r = self.root = tk.Tk()
        r.withdraw()
        r.title("CuePilot")
        r.configure(bg=BG)
        r.resizable(False, False)
        r.attributes("-topmost", True)
        self.scale = winapi.dpi_for_window(r.winfo_id()) / 96
        r.tk.call("tk", "scaling", self.scale * 96 / 72)
        base = tkfont.nametofont("TkDefaultFont")
        base.configure(family="Segoe UI", size=9)
        self.big = tkfont.Font(family="Segoe UI Semibold", size=14)
        self._icon()
        self._build()
        r.protocol("WM_DELETE_WINDOW", self.close)
        r.update_idletasks()
        h = ctypes.windll.user32.GetParent(r.winfo_id())
        winapi.exclude_from_capture(h)            # a screen capture mustn't read our own panel
        try:                                      # dark title bar
            v = ctypes.c_int(1)
            ctypes.windll.dwmapi.DwmSetWindowAttribute(h, 20, ctypes.byref(v), 4)
        except OSError:
            pass
        r.deiconify()
        self.sync()
        if target is not None:
            self.start(target)
        else:
            r.after(200, self.auto)
        r.after(100, self._tick)

    def _icon(self):
        n, c = 32, 15.5
        im = self.icon = tk.PhotoImage(width=n, height=n)
        for y in range(n):
            for x in range(n):
                d = ((x - c) ** 2 + (y - c) ** 2) ** 0.5
                if d < 15:
                    im.put("#ffffff" if d < 5 else ACC if d > 12.5 else BG, (x, y))
        self.root.iconphoto(True, im)

    # ------------------------------------------------------------ layout
    def _px(self, v):
        return int(round(v * self.scale))

    def _row(self, parent, items, cols=None):
        f = tk.Frame(parent, bg=BG)
        out = []
        for i, (text, cmd, on) in enumerate(items):
            b = Flat(f, text, cmd, on)
            b.grid(row=0, column=i, sticky="ew", padx=(0 if i == 0 else self._px(4), 0))
            f.columnconfigure(i, weight=1, uniform="a")
            out.append(b)
        f.pack(fill="x", pady=(self._px(6), 0))
        return out

    def _build(self):
        p = self._px
        w = tk.Frame(self.root, bg=BG, padx=p(12), pady=p(10))
        w.pack()
        tk.Frame(w, bg=BG, width=p(290), height=0).pack()
        self.head = tk.Label(w, text="", font=self.big, bg=BG, fg=TEXT, anchor="w")
        self.head.pack(fill="x")
        self.line = tk.Label(w, text="", bg=BG, fg=SOFT, anchor="w")
        self.line.pack(fill="x", pady=(0, p(4)))
        self.sides = dict(zip(("open", "solids", "stripes", "any"), self._row(w, [
            ("Open", lambda: self.side("open"), False), ("Solids", lambda: self.side("solids"), False),
            ("Stripes", lambda: self.side("stripes"), False), ("Any", lambda: self.side("any"), False)])))
        self.flags = dict(zip(("lines", "best", "banks"), self._row(w, [
            ("Lines", lambda: self.flag("lines"), False), ("Best shot", lambda: self.flag("best"), False),
            ("Banks", lambda: self.flag("banks"), False)])))
        tk.Frame(w, bg=LINE, height=1).pack(fill="x", pady=(p(10), p(4)))
        self.src = tk.Label(w, text="", bg=BG, fg=SOFT, anchor="w")
        self.src.pack(fill="x")
        self.b_find, self.b_win, self.b_scr, self.b_box = self._row(w, [
            ("Find", self.auto, None), ("Window", self.menu_windows, None), ("Screen", self.menu_screens, None), ("Box", self.draw_box, None)])
        self.foot = tk.Label(w, text="", bg=BG, fg=DIM, anchor="w")
        self.foot.pack(fill="x", pady=(p(8), 0))

    # ------------------------------------------------------------ options
    def _load(self):
        try:
            d = json.load(open(SETTINGS, encoding="utf-8"))
            for k in SAVED:
                if k in d and isinstance(d[k], type(getattr(self.opt, k))):
                    setattr(self.opt, k, d[k])
        except (OSError, ValueError):
            pass

    def _save(self):
        try:
            os.makedirs(os.path.dirname(SETTINGS), exist_ok=True)
            with open(SETTINGS, "w", encoding="utf-8") as f:
                json.dump({k: getattr(self.opt, k) for k in SAVED}, f)
        except OSError:
            pass

    def side(self, v):
        self.opt.side, self.opt.pin = v, None
        self.sync()

    def flag(self, k):
        setattr(self.opt, k, not getattr(self.opt, k))
        self.sync()

    def sync(self):
        for k, b in self.sides.items():
            b.set(self.opt.side == k)
        for k, b in self.flags.items():
            b.set(getattr(self.opt, k))
        if self.session:
            self.session.changed()
        self._save()

    # ------------------------------------------------------------ source
    def start(self, target: Target):
        self.stop()
        self.src.configure(text=self._short(target.name))
        self._say("Starting", "")
        if self.analyzer is None:
            from .vision import Analyzer
            self.analyzer = Analyzer()
        self.analyzer.reset()
        self.session = Session(target, self.opt, self.analyzer, on_change=lambda: self.root.after(0, self.sync))
        self.session.start()

    def stop(self):
        if self.session:
            self.session.quit = True
            self.session.join(3)
            self.session = None

    @staticmethod
    def _short(s, n=44):
        return s if len(s) <= n else s[:n - 1] + "…"

    def auto(self):
        if self.finding:
            return
        self.stop()
        self.finding = True
        self.b_find.enable(False)
        self.src.configure(text="")
        self._say("Looking for a table", "")

        def work():
            try:
                res = find_game(self.analyzer.net if self.analyzer else None)
            except Exception as e:
                res = e
            self.root.after(0, lambda: self._found(res))
        threading.Thread(target=work, daemon=True).start()

    def _found(self, res):
        self.finding = False
        self.b_find.enable(True)
        if isinstance(res, Target):
            self.start(res)
        elif res is None:
            self._say("No table on screen", "Open your game, then press Find")
        else:
            self._say("Couldn't look", self._short(str(res)))

    def _menu(self, button, items):
        m = tk.Menu(self.root, tearoff=0, bg=FACE, fg=TEXT, activebackground=ON, activeforeground=TEXT, bd=0)
        for text, t in items:
            m.add_command(label=self._short(text, 60), command=lambda t=t: self.start(t))
        m.tk_popup(button.winfo_rootx(), button.winfo_rooty() + button.winfo_height())

    def menu_windows(self):
        me = os.getpid()
        self._menu(self.b_win, [(t, Target.window(h)) for h, t, _ in winapi.list_windows() if winapi.window_pid(h) != me])

    def menu_screens(self):
        self._menu(self.b_scr, [(f"Screen {i}   {r[2] - r[0]} × {r[3] - r[1]}", Target.screen(i))
                                for i, (_, r, _d) in enumerate(winapi.monitors(), 1)])

    def draw_box(self):
        """Drag a box around the table, on any screen."""
        ms = [m[1] for m in winapi.monitors()]
        x0, y0, x1, y1 = min(m[0] for m in ms), min(m[1] for m in ms), max(m[2] for m in ms), max(m[3] for m in ms)
        t = tk.Toplevel(self.root, bg="black", cursor="crosshair")
        t.overrideredirect(True)
        t.attributes("-topmost", True, "-alpha", 0.35)
        t.geometry(f"{x1 - x0}x{y1 - y0}+{x0}+{y0}")
        c = tk.Canvas(t, bg="black", highlightthickness=0)
        c.pack(fill="both", expand=True)
        s = {}

        def down(e):
            s.update(x=e.x_root, y=e.y_root, r=c.create_rectangle(0, 0, 0, 0, outline=ACC, width=3, fill="#3a5a4a"))

        def move(e):
            if s:
                c.coords(s["r"], s["x"] - x0, s["y"] - y0, e.x_root - x0, e.y_root - y0)

        def up(e):
            t.destroy()
            if not s:
                return
            try:
                self.start(Target.region(min(s["x"], e.x_root), min(s["y"], e.y_root), max(s["x"], e.x_root), max(s["y"], e.y_root)))
            except ValueError as err:
                self._say("Try again", str(err).capitalize())
        c.bind("<Button-1>", down)
        c.bind("<B1-Motion>", move)
        c.bind("<ButtonRelease-1>", up)
        t.bind("<Escape>", lambda e: t.destroy())
        t.focus_force()

    # ------------------------------------------------------------ status
    def _say(self, head, line, good=None, foot=""):
        self.head.configure(text=head, fg=ACC if good else BAD if good is False else TEXT)
        self.line.configure(text=line)
        self.foot.configure(text=foot)

    def _tick(self):
        s = self.session
        if s is not None:
            st = s.status
            if st.error:
                print(st.error)
                self._say("Error", self._short(st.error.strip().splitlines()[-1]), False)
                st.error = None
            elif st.running:
                self._say(st.head, st.line, st.good, st.foot)
                for k in ("solids", "stripes"):
                    self.sides[k].configure(text=st.names.get(k, k.capitalize()))
            else:
                if s.quit and st.head != "Game closed":      # quit hotkey
                    return self.close()
                self._say(st.head, "Press Find when it's open again")
                self.session = None
        self.root.after(100, self._tick)

    def close(self):
        self.stop()
        self._save()
        self.root.destroy()

    def run(self):
        self.root.mainloop()
