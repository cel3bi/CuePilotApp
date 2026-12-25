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

Open your game, then:

```powershell
.\CuePilot.cmd
```

It looks over your windows and screens for a pool table and starts on the
one it finds. The small panel is the only thing you need:

| Panel | |
| --- | --- |
| Open / Solids / Stripes / Any | Your side. In red-and-yellow games the buttons show those colours instead. |
| Lines | The shot you're aiming now |
| Best shot | The easiest pot for your side, in dashed green, and how far to turn to get there |
| Banks | Consider one-rail banks too |
| Find | Look for a table again |
| Window / Screen / Box | Choose what to watch yourself: one window, a whole screen, or a box you draw |

White and yellow lines are your shot. They turn green when the ball will
drop, and red when you'd hit the wrong ball first or scratch. Lines get
fainter after each cushion, because that's where spin and speed start to
matter and a picture can't show either.

| Key | Action |
| --- | --- |
| Ctrl+Alt+1 / 2 / 3 / 4 | Open / solids / stripes / any |
| Ctrl+Alt+T | Aim for the ball under the mouse; press again there to clear |
| Ctrl+Alt+B | Best shot on or off |
| Ctrl+Alt+H | Show or hide everything |
| Ctrl+Alt+Q | Quit |

Without the panel:

```powershell
.venv\Scripts\python -m cuepilot windows                          # list windows and screens
.venv\Scripts\python -m cuepilot live --window "8 Ball"           # by title
.venv\Scripts\python -m cuepilot live --screen 2 --side stripes   # a whole screen
.venv\Scripts\python -m cuepilot live --region 100,100,1500,900   # a box
.venv\Scripts\python -m cuepilot analyze shot.png --out out        # one screenshot
```

`live --help` lists the rest.

For a game in the browser there's also a
[userscript](../Userscript/README.md) that needs no install beyond
Tampermonkey.

## Phone games

For a game on your phone, mirror the phone to the PC (any AirPlay
receiver), then pick the mirror window. You play on the phone; the lines
sit on the PC copy of the table.

## How it works

1. **Capture.** Windows Graphics Capture grabs the window, screen or box.
   The overlay and the panel are left out of what it captures.
2. **Recognise.** Two small neural networks find the table, straighten it
   and say what's on it: cushions, pockets, balls and their kinds, the cue
   ball, the game's ghost ball, and roughly where the cue points. They were
   trained only on generated pictures ([Recognition](../../Recognition/README.md)).
3. **Measure.** Everything is then measured on the full-resolution pixels:
   cushion noses, every ball's outline, where the cushions end at each
   pocket, and the exact axis of the cue or the game's own guide line. If
   the networks' rough aim has no line under it, CuePilot searches all the
   way round the cue ball. If it finds no line it draws no aim.
4. **Lines.** Straight cue path, bounces off the cushions, ghost ball,
   object ball along the line of centres, cue ball along the tangent. A
   ball drops when it passes between a pocket's two cushion ends with room
   on both sides.
5. **Shots.** Every pot for your side is ranked by how many degrees you can
   be off and still make it, and each one is checked against the line model
   first. Thin cuts and balls almost touching the cue ball rank lower,
   because there a hair's difference in position changes the shot.
6. **Overlay.** A layered, click-through, top-most window drawn with
   per-pixel alpha at the display's refresh rate.
7. **Follow input.** Aim is re-read on every captured frame. If the game
   points the cue at the mouse, CuePilot notices and follows the mouse
   directly.

### Alignment across monitors and scaling

The process is Per-Monitor-v2 DPI aware, so the captured frame, window
bounds, cursor and overlay are all in physical pixels. The overlay is
placed from `DWMWA_EXTENDED_FRAME_BOUNDS`, which matches the captured
frame exactly (measured offset: 0, 0 on a 125% portrait monitor). Windows
are tracked every frame, so moving the game, or dragging it to a monitor
with a different scale, keeps the lines on it.

### Learning a game's physics

Some games bounce a ball before it visually touches the cushion, send it
off the cushion flatter than it came in, use a slightly bigger collision
size than they draw, or show a raised cue at a small angle to the real
shot. CuePilot watches your shots and learns all four per game; a few
shots off a cushion are enough. Where shots disagree with each other,
because spin or speed decides, it leaves that value alone. It also checks whether the game's own
guide line starts at the ball's centre, and if so uses it to place the cue
ball. The learned values are stored in `%APPDATA%\CuePilot\profiles.json`;
delete that file to start over, or run with `--no-learn`. When you watch a
screen or a box it learns too, but doesn't save it, since the game there
can change.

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
.venv\Scripts\python -m bench.board                 # every set, one line each
.venv\Scripts\python -m bench.board --userscript    # the same with the browser version
.venv\Scripts\python -m bench.live_test             # opens a game window on screen
.venv\Scripts\python -m bench.pots                  # which shots drop, against each game's own rule
.venv\Scripts\python -m bench.learned               # what learning a game's bounce is worth
.venv\Scripts\python -m bench.live_modes            # auto-find, window, screen and box
.venv\Scripts\python -m bench.learn_test --shots 40
```

`bench/legacy_swift` builds the original Swift detector on Windows so the
old code can be scored on the same frames.

## Limits

- Tables seen from above, straight on or slightly tilted. A strong 3D view
  from behind the cue isn't supported.
- Lines follow a stun shot (no spin, no throw). Spin, swerve and jump
  aren't modelled. Many games don't bounce balls like a mirror, so lines
  after a cushion are less exact than lines before it.
- When a ball touches the cue ball and the game shows only its guide line,
  there's nothing left to read the aim from, so CuePilot draws no line.
- In a nearly black room, where the cushions can't be seen, the cushion
  lines can be off by a ball's width until it has watched a few shots.
- Many online games don't allow aiming tools against other players and may
  ban accounts for it. Use it in practice and against the computer.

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

It's tested against these open-source games. The benchmark scripts download
them; nothing from them is in this repository:

- [henshmi/Classic-Pool-Game](https://github.com/henshmi/Classic-Pool-Game)
  and [Classic-8-Ball-Pool](https://github.com/henshmi/Classic-8-Ball-Pool)
  by Chen Shmilovich (MIT)
- [tailuge/billiards](https://github.com/tailuge/billiards) (GPL-3.0; only
  run, never copied from)
- [pepperonas/billard](https://github.com/pepperonas/billard) (MIT)
- [DiveWind/billiards](https://github.com/DiveWind/billiards) (MIT)
- [mcj8089/8-ball-billiards](https://github.com/mcj8089/8-ball-billiards)
  by PipyGames (MIT)
- [manish2007-hue/8pool](https://github.com/manish2007-hue/8pool) (MIT)
- [Vhndaree/snooker](https://github.com/Vhndaree/snooker) (MIT)
