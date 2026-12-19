# Accuracy

Measured on 2026-12-18 on a Windows 11 PC (i9-14900K) with three monitors:
2560x1440 at 100%, 1440x2560 portrait at 100%, 2160x4096 portrait at 125%.

## Why the old code didn't work

- The app was iPhone and Mac only (ReplayKit, ScreenCaptureKit, iPhone
  Mirroring), so nothing ran on Windows.
- Its vision code, built unchanged on Windows (`bench/legacy_swift`), only
  accepts green cloth and takes the table corners from the cloth's
  bounding rows. That puts them inside the pocket cut-outs (66 px off on
  the real game).
- It fixes the ball radius at table width / 45 instead of measuring it.
- It only sees a cue drawn in yellow/orange, the colour of its own test
  fixture.
- It reads every pixel in a Swift loop (about 46 ms per 1080p frame for
  detection alone).

## Test sets

| Set | Frames | What it is | Answer key |
| --- | --- | --- | --- |
| Real game | 360 | [Classic Pool Game](https://github.com/henshmi/Classic-Pool-Game) in Chromium, random layouts and aims, 6 window sizes and scales (100–200%) | The game's own ball positions and cue angle; its physics run at 20x its step for the ideal path |
| Real game, as played | 120 | Same game, the game's real frame step, shot power 10–22, 100% and 125% | What the game actually did with the shot |
| Phone style | 200 | Simulator matched to public screenshots of the iMessage 8-ball game: portrait table, teal cloth, shadowed cushions, thin cue, the game's white guide; iPhone screens mirrored at 900–2000 px tall, 60% with mirror blur and compression | Exact geometry |
| Phone screenshot | 1 | A public how-to screenshot of the iMessage 8-ball game, mid-aim | The game's own drawn guide (ghost ring, object-ball line) |
| Synthetic | 600 | Independent renderer: 7 cloth colours, wood/metal rails, rotated tables, mild perspective, racks, guide lines, balls 5–43 px, JPEG and noise, HUD clutter | Exact geometry |
| Live | 64 | Real game window + CuePilot overlay on two monitors, read back with desktop duplication | The game's state mapped to the screen |

## Before and after

### Real game (360 frames)

| | Old code | New |
| --- | --- | --- |
| Table found | 100% | 100% |
| Cushion line error (median / p95) | 66 / 71 px | 0.55 / 1.0 px |
| Balls found | 4.2% | 99.85% |
| False balls | 9.1% | 0% |
| Ball centre error (median / p95) | 13.5 / 21.7 px | 0.21 / 0.74 px |
| Cue ball found | 0% | 99.2% |
| Aim found | 0% | 98.6% |
| Aim error (median / p95 / max) | – | 0.03° / 0.11° / 1.8° |
| First ball hit predicted right | – | 92.4% |
| Ghost ball error (median) | – | 1.0 px |
| Object ball direction (median) | – | 1.3° |
| First rail bounce (median / p95), before learning | – | 7.6 / 21 px |
| First rail bounce (median / p95), after learning | – | 1.5 / 5.4 px |
| Direction after the bounce (median) | – | 0.07° |

The 7.6 px bounce error isn't a vision error. This game bounces a ball 25
units from the rail while drawing it with a radius of about 18.5. CuePilot
learns that from your shots (below).

### Real game as played (120 frames)

| | Without learning | With learned values |
| --- | --- | --- |
| Ghost ball (median / p95) | 6.0 / 18.6 px | 3.9 / 10.7 px |
| Object ball direction (median / p95) | 3.8° / 22.5° | 1.8° / 8.0° |
| First rail bounce (median / p95) | 9.4 / 21.7 px | 2.2 / 6.4 px |
| First ball hit predicted right | 87% | 82% |

At real speeds this game registers a hit up to one frame early, so where
the cue ball "touches" depends on shot power. That's the remaining spread.

### Synthetic (600 frames)

| | Old code | New |
| --- | --- | --- |
| Table found | 59% (corners 502 px off) | 97.0% |
| Cushion line error (median / p95) | 502 / 1144 px | 1.8 / 3.5 px |
| Balls found | 6.2% | 86.5% |
| False balls | 92% | 1.3% |
| Ball centre error (median / p95) | 4.0 / 18.7 px | 0.11 / 1.6 px |
| Cue ball found | 0.5% | 88.5% |
| Aim found | 0.2% | 89.1% |
| Aim error (median / p95) | – | 0.048° / 1.5° |
| Ghost ball error (median) | – | 1.6 px |

The misses are mostly balls the same colour as the cloth sitting in
clusters, and cues that run along a rail.

### Phone style (200 frames)

| | Old code | New |
| --- | --- | --- |
| Table found | 0% | 100% |
| Cushion line error (median / p95) | – | 0.34 / 13.7 px |
| Balls found | 0% | 91.3% |
| False balls | – | 0.4% |
| Ball centre error (median / p95) | – | 0.17 / 0.84 px |
| Cue ball found | 0% | 95.0% |
| Aim found | 0% | 95.9% |
| Aim error (median / p95) | – | 0.011° / 0.39° |
| Ghost ball error (median) | – | 1.0 px |
| Object ball direction (median) | – | 1.1° |
| First rail bounce (median) | – | 0.32 px |

The old code only accepts green cloth, and this game's cloth is teal. The
cushion tail comes from small mirror windows (under 500 px wide), where
the cushion's shadow band and edge blur into one.

### Phone screenshot

On a real screenshot of the iMessage game mid-aim, scored against what the
game itself drew:

| | Error |
| --- | --- |
| Ghost ball vs the game's ghost ring | 0.64 px |
| Object-ball direction vs the game's line | 0.22° |
| Aim from the cue alone vs the game's guide | 0.04° |

The last row matters on Hard, where the game hides its guide.

## Live, on screen

The real game in its own browser window, CuePilot running on it, and the
monitor read back with desktop duplication. 32 shots per monitor.

| | 100% monitor | 125% monitor |
| --- | --- | --- |
| Overlay placed vs where CuePilot computed (median / max) | 0.19 / 0.59 px | 0.20 / 0.55 px |
| Ball marks vs the game's true centres (median / max) | 0.43 / 0.96 px | 0.27 / 0.64 px * |
| Drawn aim line angle (median / max) | 0.031° / 1.2° | 0.039° / 1.2° |
| Drawn aim line offset (median) | 0.21 px | 1.7 px raw * |
| Game moves the cue → line follows (median / p95) | 22 / 50 ms | – ** |
| Captured frame → line drawn (median / p95) | 19 / 49 ms | 25 / 61 ms |
| Overlay frame rate | 227 fps | 163 fps |
| Analysis frame rate | 55 fps | 46 fps |

\* At 125% the raw ball-mark figure is 1.34 px median (2.1 px max) over the
32 shots. A separate 4-shot run that kept the direction of each error found
it is a constant (0.00, +1.28) px shift: the browser draws its page one CSS
pixel lower than the window handle reports, which is in the answer key, not
in CuePilot (the overlay itself is placed within 0.2 px). With that
constant removed the error was 0.27 px median, 0.64 px max. The raw aim-line
offset at 125% carries the same shift.

\** The cue-move probe gave unreliable readings at 125% (half the samples
landed in the same desktop frame as the game's own redraw).

The overlay is placed from `DWMWA_EXTENDED_FRAME_BOUNDS` in a
Per-Monitor-v2 process; the captured frame sits at offset (0, 0) from those
bounds on both monitors.

## Learning from shots

40 live shots in the real game, CuePilot watching:

| | Learned | Game's true value |
| --- | --- | --- |
| Bounce line (from the drawn cushion) | 1.336 R | 1.324 R |
| Contact distance | 2.22 R | 2.05 R in its code, larger in play (see above) |

## Speed

| Step | Time |
| --- | --- |
| Aim, every frame | 8–10 ms |
| Ball refresh (every 120 ms, or when the cue ball moves) | 22–31 ms |
| First look at a new table | about 0.3 s |
| Old code, detection only, 1080p | 46 ms |

## Not covered yet

- Mouse-follow mode (the overlay tracking the cursor directly) is covered by
  unit tests only. The live tests drive the game with page-level mouse
  events, which don't move the Windows cursor.
- Only one real game was tested end to end. The phone game was tested on
  a simulator and one public screenshot, not live: it needs the phone
  mirrored to the PC (any AirPlay receiver).
- Small mirror windows (under 500 px wide) place the cushion line less
  reliably in the phone style.

## Reproduce

```powershell
cd Apps\Windows
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m playwright install chromium
.venv\Scripts\python -m bench.fetch_testbeds
.venv\Scripts\python -m bench.synth.render --out bench\data\synth_v1 --count 600 --seed 1000
.venv\Scripts\python -m bench.synth.phone8 --out bench\data\phone8_v1 --count 200 --seed 5000
.venv\Scripts\python -m bench.make_classic_set --out bench\data\classic_v1 --per-config 60 --seed 2026
.venv\Scripts\python -m bench.make_classic_set --out bench\data\classic_played --per-config 60 --seed 77 --substeps 1 --power 10,22 --configs 0,3
.venv\Scripts\python -m bench.evaluate bench\data\classic_v1
.venv\Scripts\python -m bench.evaluate bench\data\classic_played --profile "Classic Pool Game"
.venv\Scripts\python -m bench.learn_test --shots 40
.venv\Scripts\python -m bench.live_test --pos=-1400,200 --size 1300,820 --layouts 8 --aims 4
```

For the old code: build `bench\legacy_swift` (needs the Swift toolchain),
run `run_legacy.py` over a set, then
`python -m bench.evaluate <set> --legacy <out.jsonl>`.
