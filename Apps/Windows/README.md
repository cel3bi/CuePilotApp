# CuePilot for Windows

Reads a pool game from the screen and draws the shot on top of it: aim
line, ghost ball, object-ball path, cue-ball tangent line and cushion
bounces. It follows your aim live.

![Live overlay on a 125% monitor](docs/live-125-cut-two-rails.jpg)

It only captures the game window and draws a click-through overlay. It
doesn't read game memory, inject code, install drivers or services, or
move the mouse for you.

## Setup

Windows 10 2004 or later (Windows 11 recommended), Python 3.12.

```powershell
cd Apps\Windows
.\setup.ps1
```

## Run

```powershell
.\CuePilot.cmd
```

Hover the game window when asked. Lines show while the game window is in
front.

| Key | Action |
| --- | --- |
| Ctrl+Alt+H | Show or hide the lines |
| Ctrl+Alt+Q | Quit |

Other ways to start:

```powershell
.venv\Scripts\python -m cuepilot windows                    # list windows
.venv\Scripts\python -m cuepilot live --window "8 Ball"     # by title
.venv\Scripts\python -m cuepilot analyze shot.png --out out  # one screenshot
```

Options for `live`: `--cue-bounces N` and `--object-bounces N` (rail
bounces drawn), `--thickness`, `--always` (draw even when the game isn't
in front), `--no-learn`, `--no-cursor`.

## Phone games

For a game on your phone, mirror the phone to the PC (any AirPlay
receiver), then pick the mirror window. You play on the phone; the lines
sit on the PC copy of the table.

## How it works

1. **Capture.** Windows Graphics Capture grabs the game window itself, so
   the overlay never ends up in the frame it analyses.
2. **Table.** Finds the cloth by colour, then fits the four cushion noses
   from hundreds of edge profiles with RANSAC. Works with any cloth colour,
   rotated tables and mild perspective.
3. **Pockets.** Dark holes near the corners and side rails.
4. **Balls.** A cloth-difference map finds balls at reduced scale; each
   ball is then fitted at full resolution to sub-pixel accuracy. A
   colour-blind circle pass catches balls the same colour as the cloth.
   The cue ball is the whitest one.
5. **Aim.** Line segments near the cue ball, then cross-sections along the
   whole cue (cloth, rail and frame) give a sub-pixel axis. A game's own
   guide line is told apart from the cue by colour, width, taper and where
   it ends, and is used when present.
6. **Lines.** Straight cue path, mirror bounces off the cushions, ghost
   ball, object ball along the line of centres, cue ball along the tangent,
   pockets. Up to 3 cue bounces and 2 object bounces by default.
7. **Overlay.** A layered, click-through, top-most window drawn with
   per-pixel alpha at the display's refresh rate.
8. **Follow input.** Aim is re-read on every captured frame (about 50 per
   second). If the game points the cue at the mouse, CuePilot detects that
   and then follows the mouse directly at the display rate.

### Alignment across monitors and scaling

The process is Per-Monitor-v2 DPI aware, so the captured frame, window
bounds, cursor and overlay are all in physical pixels. The overlay is
placed from `DWMWA_EXTENDED_FRAME_BOUNDS`, which matches the captured
frame exactly (measured offset: 0, 0 on a 125% portrait monitor). Windows
are tracked every frame, so moving the game, or dragging it to a monitor
with a different scale, keeps the lines on it.

### Learning a game's physics

Some games bounce a ball before it visually touches the cushion, or use a
slightly bigger collision size than they draw. CuePilot watches your shots
and learns both values per game (bounce line and contact distance, in ball
radii). They're stored in `%APPDATA%\CuePilot\profiles.json`; delete that
file to start over, or run with `--no-learn`.

## Accuracy

See [ACCURACY.md](ACCURACY.md) for the full numbers and how to reproduce
them.

## Tests

```powershell
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m pytest -q tests
```

Benchmarks (need the data sets, see ACCURACY.md):

```powershell
.venv\Scripts\python -m bench.synth.render --out bench\data\synth_v1 --count 600 --seed 1000
.venv\Scripts\python -m bench.fetch_testbeds
.venv\Scripts\python -m bench.make_classic_set --out bench\data\classic_v1
.venv\Scripts\python -m bench.evaluate bench\data\classic_v1
.venv\Scripts\python -m bench.live_test           # opens a game window on screen
.venv\Scripts\python -m bench.learn_test --shots 40
```

`bench/legacy_swift` builds the original Swift detector on Windows so the
old code can be scored on the same frames.

## Limits

- 2D or near top-down tables. Strong 3D perspective isn't supported.
- Lines follow a stun shot (no spin, no throw). Spin, swerve and jump
  aren't modelled.
- If a game draws something ball-shaped on the cloth (big round icons),
  it may be read as a ball.

## Credits

No third-party code is copied into CuePilot. These projects informed the
approach:

- [22ABLE22/snooker-assist](https://github.com/22ABLE22/snooker-assist)
  (MIT): edge-point circle fits, cushion reflection inset by the ball
  radius.
- [lwtyr/qq-billiard-aim](https://github.com/lwtyr/qq-billiard-aim):
  latest-frame capture thread feeding a separate analysis thread;
  premultiplied-alpha layered overlay.
- [mahmoud2003alabsi-art/pool-vision-trainer](https://github.com/mahmoud2003alabsi-art/pool-vision-trainer)
  (MIT): reading the aim from the cue and the game's guide line.
- [kaigiii/8-Ball-Pool-Aim-Assist-for-macOS](https://github.com/kaigiii/8-Ball-Pool-Aim-Assist-for-macOS):
  extending the game's own guide line.

The test bed is [Classic Pool Game](https://github.com/henshmi/Classic-Pool-Game)
by Chen Shmilovich (MIT). It's downloaded by `bench/fetch_testbeds.py` and
not included in this repository.
