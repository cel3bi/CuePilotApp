"""Pre-render training frames: python make_data.py OUT --wild 14000 --bench 5000 --phone 2500

Seeds never overlap the scored sets (bench seeds are below 10000), and no
real game is included, so every real game stays an independent test.
"""
import argparse
import json
import multiprocessing as mp
import os
import sys

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "Apps", "Windows"))
MAX_SIDE = 1400


def from_bench(img, lab):
    cue = lab.get("cue")
    seen = cue and (cue.get("stick") or cue.get("guideline"))
    t = lab.get("truth") or {}
    return dict(w=img.shape[1], h=img.shape[0], corners=lab["table"]["cushion_corners_px"],
                balls=[dict(c=b["center_px"], r=b["radius_px"], kind=b["kind"]) for b in lab["balls"]],
                pockets=[p["center_px"] for p in lab["pockets"]], angle=cue["angle_px"] if seen else None,
                ghost=t.get("ghost_px") if cue and cue.get("guideline") else None)


def one(job):
    kind, seed, out = job
    cv2.setNumThreads(1)
    if kind == "wild":
        import wild
        img, lab = wild.render(seed)
    elif kind == "bench":
        from bench.synth.render import render_frame
        img, lab = render_frame(seed)
        lab = from_bench(img, lab)
    else:
        from bench.synth.phone8 import render_phone
        img, lab = render_phone(seed)
        lab = from_bench(img, lab)
    s = min(1.0, MAX_SIDE / max(img.shape[:2]))
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        if lab:
            sc = lambda p: [p[0] * s, p[1] * s]
            lab.update(w=img.shape[1], h=img.shape[0], corners=[sc(p) for p in lab["corners"]], pockets=[sc(p) for p in lab["pockets"]],
                       balls=[dict(c=sc(b["c"]), r=b["r"] * s, kind=b["kind"]) for b in lab["balls"]],
                       ghost=sc(lab["ghost"]) if lab["ghost"] else None)
    name = f"{kind}_{seed}.jpg"
    cv2.imwrite(os.path.join(out, name), img, [cv2.IMWRITE_JPEG_QUALITY, 93])
    return json.dumps(dict(image=name, lab=lab), default=float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--wild", type=int, default=14000)
    ap.add_argument("--bench", type=int, default=5000)
    ap.add_argument("--phone", type=int, default=2500)
    ap.add_argument("--first-seed", type=int, default=1_000_000)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = [(k, a.first_seed + i, a.out) for k, n in (("wild", a.wild), ("bench", a.bench), ("phone", a.phone)) for i in range(n)]
    with mp.Pool(a.workers) as pool, open(os.path.join(a.out, "labels.jsonl"), "w") as f:
        for i, row in enumerate(pool.imap_unordered(one, jobs, chunksize=8)):
            f.write(row + "\n")
            if i % 2000 == 0:
                print(i, "/", len(jobs), flush=True)


if __name__ == "__main__":
    main()
