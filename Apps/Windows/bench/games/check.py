"""Check finished sets: is every labelled ball in its picture, and is no picture there twice?

  python -m bench.games.check [name ...]      # default: every folder in bench/data/games
"""
from __future__ import annotations

import glob
import json
import os
import sys

import cv2

from . import common as c


def main():
    names = sys.argv[1:] or sorted(d for d in os.listdir(c.OUT) if os.path.isdir(os.path.join(c.OUT, d)))
    failed = 0
    for name in names:
        before, bad, files = None, [], sorted(glob.glob(os.path.join(c.OUT, name, "*.json")))
        for f in files:
            with open(f) as h:
                lab = json.load(h)
            img = cv2.imread(f[:-5] + ".png")
            why = "no picture" if img is None else c.stale(img, lab, before)
            if why:
                bad.append(f"  {os.path.basename(f)[:-5]}: {why}")
            before = img
        print(f"{name}: {len(files)} frames, {len(bad)} bad", *bad, sep="\n", flush=True)
        failed += len(bad)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
