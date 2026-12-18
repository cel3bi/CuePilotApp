"""Click-through, per-pixel-alpha overlay window.

A WS_EX_LAYERED | WS_EX_TRANSPARENT top-most popup that never takes focus.
Pixels are written into a top-down 32-bit DIB that numpy views directly,
then pushed with UpdateLayeredWindow. Position and size are physical pixels
(the process is Per-Monitor-v2 aware), so it lands exactly on the captured
pixels on any monitor and any scale.
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt

import numpy as np

from .winapi import WNDPROC, gdi32, kernel32, user32

WS_POPUP = 0x80000000
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOPMOST = 0x00000008
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_NOACTIVATE = 0x08000000
SW_HIDE = 0
SW_SHOWNOACTIVATE = 4
ULW_ALPHA = 2
AC_SRC_OVER = 0
AC_SRC_ALPHA = 1
WM_NCHITTEST = 0x0084
WM_DPICHANGED = 0x02E0
WM_CLOSE = 0x0010
WM_HOTKEY = 0x0312
HTTRANSPARENT = -1
PM_REMOVE = 1
WDA_EXCLUDEFROMCAPTURE = 0x11
HWND_TOPMOST = wt.HWND(-1)
SWP_NOMOVE, SWP_NOSIZE, SWP_NOACTIVATE = 0x2, 0x1, 0x10


class WNDCLASSEXW(ctypes.Structure):
    _fields_ = [("cbSize", wt.UINT), ("style", wt.UINT), ("lpfnWndProc", WNDPROC), ("cbClsExtra", ctypes.c_int),
                ("cbWndExtra", ctypes.c_int), ("hInstance", wt.HINSTANCE), ("hIcon", wt.HICON),
                ("hCursor", wt.HANDLE), ("hbrBackground", wt.HBRUSH), ("lpszMenuName", wt.LPCWSTR),
                ("lpszClassName", wt.LPCWSTR), ("hIconSm", wt.HICON)]


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [("biSize", wt.DWORD), ("biWidth", ctypes.c_long), ("biHeight", ctypes.c_long),
                ("biPlanes", wt.WORD), ("biBitCount", wt.WORD), ("biCompression", wt.DWORD),
                ("biSizeImage", wt.DWORD), ("biXPelsPerMeter", ctypes.c_long), ("biYPelsPerMeter", ctypes.c_long),
                ("biClrUsed", wt.DWORD), ("biClrImportant", wt.DWORD)]


class BLENDFUNCTION(ctypes.Structure):
    _fields_ = [("BlendOp", ctypes.c_ubyte), ("BlendFlags", ctypes.c_ubyte), ("SourceConstantAlpha", ctypes.c_ubyte),
                ("AlphaFormat", ctypes.c_ubyte)]


class MSG(ctypes.Structure):
    _fields_ = [("hwnd", wt.HWND), ("message", wt.UINT), ("wParam", wt.WPARAM), ("lParam", wt.LPARAM),
                ("time", wt.DWORD), ("pt", wt.POINT), ("lPrivate", wt.DWORD)]


user32.CreateWindowExW.restype = wt.HWND
user32.CreateWindowExW.argtypes = [wt.DWORD, wt.LPCWSTR, wt.LPCWSTR, wt.DWORD, ctypes.c_int, ctypes.c_int,
                                   ctypes.c_int, ctypes.c_int, wt.HWND, wt.HMENU, wt.HINSTANCE, wt.LPVOID]
user32.UpdateLayeredWindow.argtypes = [wt.HWND, wt.HDC, ctypes.POINTER(wt.POINT), ctypes.POINTER(wt.SIZE), wt.HDC,
                                       ctypes.POINTER(wt.POINT), wt.COLORREF, ctypes.POINTER(BLENDFUNCTION), wt.DWORD]
user32.SetWindowPos.argtypes = [wt.HWND, wt.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wt.UINT]
user32.PeekMessageW.argtypes = [ctypes.POINTER(MSG), wt.HWND, wt.UINT, wt.UINT, wt.UINT]
user32.SetWindowDisplayAffinity.argtypes = [wt.HWND, wt.DWORD]
gdi32.CreateDIBSection.restype = wt.HBITMAP
gdi32.CreateDIBSection.argtypes = [wt.HDC, ctypes.POINTER(BITMAPINFOHEADER), wt.UINT, ctypes.POINTER(ctypes.c_void_p),
                                   wt.HANDLE, wt.DWORD]
gdi32.CreateCompatibleDC.restype = wt.HDC
gdi32.CreateCompatibleDC.argtypes = [wt.HDC]
gdi32.SelectObject.restype = wt.HGDIOBJ
gdi32.SelectObject.argtypes = [wt.HDC, wt.HGDIOBJ]
gdi32.DeleteObject.argtypes = [wt.HGDIOBJ]
gdi32.DeleteDC.argtypes = [wt.HDC]
kernel32.GetModuleHandleW.restype = wt.HMODULE

_CLASS = "CuePilotOverlay"
_registered = False
_proc_ref = None
_hotkey_handler = None


def _wndproc(hwnd, msg, wparam, lparam):
    if msg == WM_NCHITTEST:
        return HTTRANSPARENT
    if msg == WM_DPICHANGED:
        return 0  # we size in physical px ourselves; ignore the suggested rect
    if msg == WM_HOTKEY and _hotkey_handler is not None:
        _hotkey_handler(int(wparam))
        return 0
    return user32.DefWindowProcW(hwnd, msg, wparam, lparam)


class Overlay:
    def __init__(self, exclude_from_capture: bool = False):
        global _registered, _proc_ref
        hinst = kernel32.GetModuleHandleW(None)
        if not _registered:
            _proc_ref = WNDPROC(_wndproc)
            wc = WNDCLASSEXW()
            wc.cbSize = ctypes.sizeof(WNDCLASSEXW)
            wc.lpfnWndProc = _proc_ref
            wc.hInstance = hinst
            wc.lpszClassName = _CLASS
            if not user32.RegisterClassExW(ctypes.byref(wc)):
                raise ctypes.WinError(ctypes.get_last_error())
            _registered = True
        ex = WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE
        self.hwnd = user32.CreateWindowExW(ex, _CLASS, "CuePilot", WS_POPUP, 0, 0, 1, 1, None, None, hinst, None)
        if not self.hwnd:
            raise ctypes.WinError(ctypes.get_last_error())
        if exclude_from_capture:
            user32.SetWindowDisplayAffinity(self.hwnd, WDA_EXCLUDEFROMCAPTURE)
        self.memdc = gdi32.CreateCompatibleDC(None)
        self.hbmp = None
        self.old = None
        self.buf: np.ndarray | None = None
        self.size = (0, 0)
        self.pos = (0, 0)
        self.visible = False

    def _alloc(self, w: int, h: int) -> None:
        if self.hbmp:
            gdi32.SelectObject(self.memdc, self.old)
            gdi32.DeleteObject(self.hbmp)
        bi = BITMAPINFOHEADER()
        bi.biSize = ctypes.sizeof(bi)
        bi.biWidth, bi.biHeight = w, -h  # top-down
        bi.biPlanes, bi.biBitCount = 1, 32
        bits = ctypes.c_void_p()
        self.hbmp = gdi32.CreateDIBSection(None, ctypes.byref(bi), 0, ctypes.byref(bits), None, 0)
        if not self.hbmp:
            raise ctypes.WinError(ctypes.get_last_error())
        self.old = gdi32.SelectObject(self.memdc, self.hbmp)
        arr = (ctypes.c_uint8 * (w * h * 4)).from_address(bits.value)
        self.buf = np.frombuffer(arr, np.uint8).reshape(h, w, 4)
        self.size = (w, h)

    def canvas(self, x: int, y: int, w: int, h: int) -> np.ndarray:
        """Cleared BGRA (premultiplied) canvas for a region at screen (x, y)."""
        w, h = max(1, int(w)), max(1, int(h))
        if (w, h) != self.size:
            self._alloc(w, h)
        self.pos = (int(x), int(y))
        self.buf[:] = 0
        return self.buf

    def present(self) -> None:
        pt = wt.POINT(*self.pos)
        sz = wt.SIZE(*self.size)
        src = wt.POINT(0, 0)
        bf = BLENDFUNCTION(AC_SRC_OVER, 0, 255, AC_SRC_ALPHA)
        user32.UpdateLayeredWindow(self.hwnd, None, ctypes.byref(pt), ctypes.byref(sz), self.memdc,
                                   ctypes.byref(src), 0, ctypes.byref(bf), ULW_ALPHA)
        if not self.visible:
            user32.ShowWindow(self.hwnd, SW_SHOWNOACTIVATE)
            user32.SetWindowPos(self.hwnd, HWND_TOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE)
            self.visible = True

    def hide(self) -> None:
        if self.visible:
            user32.ShowWindow(self.hwnd, SW_HIDE)
            self.visible = False

    def keep_on_top(self) -> None:
        user32.SetWindowPos(self.hwnd, HWND_TOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE)

    def register_hotkey(self, ident: int, mods: int, vk: int) -> bool:
        return bool(user32.RegisterHotKey(self.hwnd, ident, mods, vk))

    def on_hotkey(self, fn) -> None:
        global _hotkey_handler
        _hotkey_handler = fn

    def pump(self) -> bool:
        msg = MSG()
        while user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, PM_REMOVE):
            if msg.message == 0x0012:  # WM_QUIT
                return False
            user32.TranslateMessage(ctypes.byref(msg))
            user32.DispatchMessageW(ctypes.byref(msg))
        return True

    def close(self) -> None:
        self.hide()
        if self.hbmp:
            gdi32.SelectObject(self.memdc, self.old)
            gdi32.DeleteObject(self.hbmp)
            self.hbmp = None
        gdi32.DeleteDC(self.memdc)
        user32.DestroyWindow(self.hwnd)
