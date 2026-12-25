"""Thin ctypes layer over the Win32 calls CuePilot needs.

The process runs Per-Monitor-v2 DPI aware, so every coordinate here is a
physical pixel. That keeps the captured frame, the window rectangles, the
cursor and the overlay on one coordinate system on mixed-DPI desktops.
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt

user32 = ctypes.WinDLL("user32", use_last_error=True)
gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
dwmapi = ctypes.WinDLL("dwmapi")
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
shcore = ctypes.WinDLL("shcore")

LRESULT = ctypes.c_ssize_t
WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM)

DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = ctypes.c_void_p(-4)
DWMWA_EXTENDED_FRAME_BOUNDS = 9
DWMWA_CLOAKED = 14
GA_ROOT = 2
GWL_EXSTYLE = -20
WS_EX_TOOLWINDOW = 0x80

user32.DefWindowProcW.argtypes = [wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM]
user32.DefWindowProcW.restype = LRESULT
user32.GetAncestor.argtypes = [wt.HWND, wt.UINT]
user32.GetAncestor.restype = wt.HWND
user32.WindowFromPoint.argtypes = [wt.POINT]
user32.WindowFromPoint.restype = wt.HWND
user32.GetForegroundWindow.restype = wt.HWND
user32.GetWindowLongPtrW.argtypes = [wt.HWND, ctypes.c_int]
user32.GetWindowLongPtrW.restype = ctypes.c_ssize_t
user32.GetDpiForWindow.argtypes = [wt.HWND]
user32.GetDpiForWindow.restype = wt.UINT
dwmapi.DwmGetWindowAttribute.argtypes = [wt.HWND, wt.DWORD, ctypes.c_void_p, wt.DWORD]


def stay_responsive() -> None:
    """A notch above normal priority, so a busy PC doesn't make the lines lag."""
    k = ctypes.windll.kernel32
    k.GetCurrentProcess.restype = ctypes.c_void_p
    k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x8000)


def enable_per_monitor_dpi() -> str:
    """Must run before any window is created. Returns the mode in effect."""
    try:
        if user32.SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2):
            return "per-monitor-v2"
    except AttributeError:
        pass
    try:
        shcore.SetProcessDpiAwareness(2)
        return "per-monitor"
    except OSError:
        return "unaware"


def frame_bounds(hwnd: int) -> tuple[int, int, int, int] | None:
    """Visible window bounds (no invisible resize border), physical px."""
    r = wt.RECT()
    if dwmapi.DwmGetWindowAttribute(hwnd, DWMWA_EXTENDED_FRAME_BOUNDS, ctypes.byref(r), ctypes.sizeof(r)) != 0:
        if not user32.GetWindowRect(hwnd, ctypes.byref(r)):
            return None
    return r.left, r.top, r.right, r.bottom


def client_bounds(hwnd: int) -> tuple[int, int, int, int] | None:
    r = wt.RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(r)):
        return None
    p = wt.POINT(0, 0)
    user32.ClientToScreen(hwnd, ctypes.byref(p))
    return p.x, p.y, p.x + r.right, p.y + r.bottom


def title(hwnd: int) -> str:
    n = user32.GetWindowTextLengthW(hwnd)
    buf = ctypes.create_unicode_buffer(n + 1)
    user32.GetWindowTextW(hwnd, buf, n + 1)
    return buf.value


def is_cloaked(hwnd: int) -> bool:
    v = ctypes.c_int(0)
    dwmapi.DwmGetWindowAttribute(hwnd, DWMWA_CLOAKED, ctypes.byref(v), ctypes.sizeof(v))
    return v.value != 0


def list_windows():
    out = []

    @ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
    def cb(hwnd, _):
        if not user32.IsWindowVisible(hwnd) or is_cloaked(hwnd):
            return True
        if user32.GetWindowLongPtrW(hwnd, GWL_EXSTYLE) & WS_EX_TOOLWINDOW:
            return True
        t = title(hwnd)
        b = frame_bounds(hwnd)
        if t and b and b[2] - b[0] > 100 and b[3] - b[1] > 100:
            out.append((int(hwnd), t, b))
        return True

    user32.EnumWindows(cb, 0)
    return out


def find_window(part: str) -> int | None:
    part = part.lower()
    for hwnd, t, _ in list_windows():
        if part in t.lower():
            return hwnd
    return None


def cursor_pos() -> tuple[int, int]:
    p = wt.POINT()
    user32.GetCursorPos(ctypes.byref(p))
    return p.x, p.y


def window_under_cursor() -> int:
    x, y = cursor_pos()
    h = user32.WindowFromPoint(wt.POINT(x, y))
    return int(user32.GetAncestor(h, GA_ROOT) or 0)


def foreground_root() -> int:
    h = user32.GetForegroundWindow()
    return int(user32.GetAncestor(h, GA_ROOT) or 0) if h else 0


def is_window(hwnd: int) -> bool:
    return bool(user32.IsWindow(hwnd))


def is_minimized(hwnd: int) -> bool:
    return bool(user32.IsIconic(hwnd))


def dpi_for_window(hwnd: int) -> int:
    try:
        return int(user32.GetDpiForWindow(hwnd))
    except AttributeError:
        return 96


def monitors():
    """[(device, (l, t, r, b), dpi)] in physical px."""
    out = []
    MONITORENUMPROC = ctypes.WINFUNCTYPE(wt.BOOL, wt.HMONITOR, wt.HDC, ctypes.POINTER(wt.RECT), wt.LPARAM)

    class MONITORINFOEXW(ctypes.Structure):
        _fields_ = [("cbSize", wt.DWORD), ("rcMonitor", wt.RECT), ("rcWork", wt.RECT), ("dwFlags", wt.DWORD),
                    ("szDevice", wt.WCHAR * 32)]

    def cb(hmon, hdc, rect, lp):
        mi = MONITORINFOEXW()
        mi.cbSize = ctypes.sizeof(mi)
        user32.GetMonitorInfoW(hmon, ctypes.byref(mi))
        dx, dy = wt.UINT(), wt.UINT()
        shcore.GetDpiForMonitor(hmon, 0, ctypes.byref(dx), ctypes.byref(dy))
        r = mi.rcMonitor
        out.append((mi.szDevice, (r.left, r.top, r.right, r.bottom), dx.value))
        return True

    user32.EnumDisplayMonitors(None, None, MONITORENUMPROC(cb), 0)
    return out


def dwm_flush() -> None:
    """Block until the next desktop composition (vsync-ish pacing)."""
    dwmapi.DwmFlush()


def qpc_100ns() -> int:
    """QueryPerformanceCounter in 100 ns units (same clock as WGC SystemRelativeTime)."""
    c = ctypes.c_int64()
    f = ctypes.c_int64()
    kernel32.QueryPerformanceCounter(ctypes.byref(c))
    kernel32.QueryPerformanceFrequency(ctypes.byref(f))
    return c.value * 10_000_000 // f.value


def grab_screen(rect) -> "object":
    """One BGR picture of a desktop rectangle (physical px), as shown right now."""
    import numpy as np
    x, y, w, h = rect[0], rect[1], rect[2] - rect[0], rect[3] - rect[1]

    class BMI(ctypes.Structure):
        _fields_ = [("biSize", wt.DWORD), ("biWidth", ctypes.c_long), ("biHeight", ctypes.c_long), ("biPlanes", wt.WORD),
                    ("biBitCount", wt.WORD), ("biCompression", wt.DWORD), ("rest", wt.DWORD * 5)]
    g, u = ctypes.WinDLL("gdi32"), ctypes.WinDLL("user32")
    for f in (u.GetDC, g.CreateCompatibleDC, g.CreateCompatibleBitmap, g.SelectObject):
        f.restype = ctypes.c_void_p
    P = ctypes.c_void_p
    u.GetDC.argtypes, u.ReleaseDC.argtypes = [P], [P, P]
    g.CreateCompatibleDC.argtypes, g.CreateCompatibleBitmap.argtypes = [P], [P, ctypes.c_int, ctypes.c_int]
    g.SelectObject.argtypes, g.DeleteObject.argtypes, g.DeleteDC.argtypes = [P, P], [P], [P]
    g.BitBlt.argtypes = [P, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, P, ctypes.c_int, ctypes.c_int, wt.DWORD]
    g.GetDIBits.argtypes = [P, P, wt.UINT, wt.UINT, P, P, wt.UINT]
    dc = u.GetDC(None)
    mem = g.CreateCompatibleDC(dc)
    bmp = g.CreateCompatibleBitmap(dc, w, h)
    old = g.SelectObject(mem, bmp)
    try:
        g.BitBlt(mem, 0, 0, w, h, dc, x, y, 0x00CC0020)
        bi = BMI(ctypes.sizeof(BMI), w, -h, 1, 32, 0)
        out = np.empty((h, w, 4), np.uint8)
        g.SelectObject(mem, old)
        g.GetDIBits(dc, bmp, 0, h, out.ctypes.data_as(P), ctypes.byref(bi), 0)
    finally:
        g.DeleteObject(bmp)
        g.DeleteDC(mem)
        u.ReleaseDC(None, dc)
    return out[:, :, :3].copy()


def window_pid(hwnd: int) -> int:
    pid = wt.DWORD()
    user32.GetWindowThreadProcessId(wt.HWND(hwnd), ctypes.byref(pid))
    return pid.value


def window_at(x: int, y: int) -> int:
    h = user32.WindowFromPoint(wt.POINT(int(x), int(y)))
    return int(user32.GetAncestor(h, GA_ROOT) or 0) if h else 0


def exclude_from_capture(hwnd: int) -> bool:
    """Hide a window from screen capture (it still shows on the monitor)."""
    user32.SetWindowDisplayAffinity.argtypes = [wt.HWND, wt.DWORD]
    return bool(user32.SetWindowDisplayAffinity(hwnd, 0x11))
