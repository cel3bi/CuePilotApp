"""Runs the browser script's engine (Apps/Userscript) on image files, so it can
be scored with the same tests as the Windows app."""
from __future__ import annotations

import json
import os
import struct
import subprocess

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SERVE = os.path.join(HERE, "..", "..", "Userscript", "test", "serve.mjs")


class Engine:
    def __init__(self):
        self.p = subprocess.Popen(["node", SERVE], stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def __call__(self, bgr: np.ndarray) -> dict:
        h, w = bgr.shape[:2]
        self.p.stdin.write(struct.pack("<II", w, h) + cv2.cvtColor(bgr, cv2.COLOR_BGR2RGBA).tobytes())
        self.p.stdin.flush()
        r = json.loads(self.p.stdout.readline())
        if "error" in r:
            raise RuntimeError(r["error"])
        return r

    def close(self):
        self.p.stdin.close()
        self.p.wait(10)
