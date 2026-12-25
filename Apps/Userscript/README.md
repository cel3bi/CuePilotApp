# CuePilot browser script

Runs inside a browser pool game. It reads the picture of the table, draws
your shot on top, and shows the best pot for your side.

It only looks at the picture. It doesn't read the game's variables, change
the page's code, send anything anywhere, or move the mouse.
![CuePilot in a browser game](docs/in-browser.jpg)

The game in the picture is [DiveWind/billiards](https://github.com/DiveWind/billiards) (MIT).


## Install

1. Install [Tampermonkey](https://www.tampermonkey.net/) (or Violentmonkey).
2. Open [cuepilot.user.js](https://raw.githubusercontent.com/cel3bi/CuePilotApp/main/Apps/Userscript/cuepilot.user.js)
   and press **Install**.

In Chrome and Edge you may also have to turn on **Allow User Scripts** for
Tampermonkey in the browser's extension page.

## Use

Open the game and press **Alt+C**, or pick **Start / stop** in the
Tampermonkey menu. If nothing happens, click the game once and try again:
games are often in a frame of their own.

| Panel | |
| --- | --- |
| Open / Solid / Stripe / Any | Your side. In red-and-yellow games these become the two colours. |
| Lines | The shot you're aiming now |
| Best shot | The easiest pot for your side, in dashed green |
| Banks | Consider one-rail banks too |

**Alt+click** a ball to get shots for that ball only. Alt+click the cloth to
go back.

White and yellow lines are your shot. They turn green when the ball will
drop, and red when you'd hit the wrong ball first or scratch. Lines get
fainter after each cushion, where spin and speed start to matter.

### It learns the game

Games differ in how a ball comes off a cushion and how far apart two balls
touch. The script watches your shots and corrects its lines after about
three. What it learned is kept in Tampermonkey's storage, per game.

### If it says "This game blocks reading"

Some games load pictures from another site, and browsers then forbid scripts
from reading the canvas. Press **Alt+Shift+C** and share the tab when the
browser asks. This needs a recent Chrome or Edge. Otherwise use the
[Windows app](../Windows/README.md), which reads the screen instead.

### Where to use it

Practice, against the computer, or on a table you share. Many online games
don't allow aiming tools against other players and may ban accounts for it.

## Build and test

```powershell
node build.mjs            # writes cuepilot.user.js
node test/shots.mjs       # line model and shot picks against the Windows app
node test/learn.mjs       # learning a game's bounce from made-up shots
```

From `Apps/Windows`, with its test data in place:

```powershell
.venv\Scripts\python -m bench.evaluate bench\data\classic_v1 --userscript
.venv\Scripts\python -m bench.live_userscript pipy divewind
```

| File | |
| --- | --- |
| `src/kernel.c`, `kernel.wasm` | The network's four operations, in WebAssembly |
| `src/boardnet.js` | Finds the table and reads it with the trained model |
| `src/vision.js` | Sub-pixel cushions, balls, pockets and cue angle |
| `src/shots.js`, `teams.js` | Line model, shot picks, sides |
| `src/learn.js` | How this game's cushions and balls behave, from your shots |
| `src/engine.js`, `page.js` | One frame in, lines out; page, panel and drawing |

`kernel.wasm` is built with
`zig cc -target wasm32-freestanding -mcpu=generic+simd128 -O3 -nostdlib -Wl,--no-entry -Wl,--import-memory -Wl,--global-base=1024 -Wl,-z,stack-size=1024 -o src/kernel.wasm src/kernel.c`.
