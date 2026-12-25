# Accuracy

Measured on 25 December 2026 on a Windows 11 PC (i9-14900K) with three
monitors: 2560x1440 at 100%, 1440x2560 portrait at 100% and 2160x4096
portrait at 125%.

## In short

| | Original code | 18 December | Now |
| --- | --- | --- | --- |
| Table found, real game | 100%, corners 66 px off | 100% | 100% |
| Table found, seven more games | – | 0–100% depending on the game | 100% in all of them |
| Balls found, real game | 4% | 99.9% | 100% |
| Balls found, phone style | 0% | 91% | 100% |
| Aim found, phone style | 0% | 96% | 97% |
| Aim error, phone style (median / worst 5%) | – | 0.010° / 0.33° | 0.006° / 0.07° |
| Right first ball, phone style | – | 70% | 90% |

- The line up to the first ball or cushion is right to a few hundredths of a
  degree. In a free online game it was a median 0.04° off over 34 filmed
  shots.
- After one cushion it's about right once it has learned the game. After two
  it's a guide, not a promise. The lines get fainter to show that.
- 15 of 17 suggested pots dropped in the online game.
- The browser version scores about the same as the app.

## Test sets

Every frame has a known answer. For the games it comes from the game's own
state and physics; for the drawn sets it's exact geometry.

| Set | Frames | What it is |
| --- | --- | --- |
| Classic Pool Game | 360 | [henshmi/Classic-Pool-Game](https://github.com/henshmi/Classic-Pool-Game), random layouts and aims, 6 window sizes, 100–200% scaling |
| Classic Pool Game, as played | 120 | Same, at the game's real frame step and shot power |
| Phone style (simulated) | 200 | Drawn to match public screenshots of the iMessage 8-ball game, mirrored at 900–2000 px tall, 60% with blur and compression |
| Random tables (drawn) | 600 | 7 cloth colours, rotated and slightly tilted tables, racks, clutter, noise; balls 5–43 px |
| Seven more open-source games | 12–60 each | [bench/games](bench/games/README.md): flat and 3D, pool and snooker |

The networks were never trained on a real game. The measuring rules after
them were tuned while looking at misses on these sets, so the scores flatter
them a little. The one fair first look is
[further down](#a-game-it-had-never-seen).

## 18 December against now

Same frames, both versions run again for this page.

| Set | Table | Balls | Cue ball | Aim found | Aim within 0.1° | First ball right |
| --- | --- | --- | --- | --- | --- | --- |
| Classic Pool Game | 100% → 100% | 99.9% → 100% | 99.2% → 100% | 98.6% → 100% | 93% → 98% | 91.1% → 90.8% |
| Classic Pool Game, as played | 100% → 100% | 100% → 99.8% | 100% → 100% | 99.2% → 100% | 94% → 95% | 86.7% → 85.8% |
| Phone style (simulated) | 100% → 100% | 91.3% → 100% | 98.0% → 99.5% | 96.4% → 97.4% | 91% → 97% | 70.5% → 90.2% |
| Random tables (drawn) | 97.0% → 100% | 86.5% → 99.6% | 91.2% → 98.5% | 89.1% → 98.0% | 67% → 68% | 56.6% → 91.7% |
| billard3d (3D view) | 78.0% → 100% | 63.4% → 97.0% | 55.9% → 100% | 52.5% → 100% | 71% → 69% | 20.3% → 69.5% |
| Classic 8-ball, small windows | 100% → 100% | 97.3% → 100% | 91.7% → 100% | 41.7% → 91.7% | 80% → 100% | 41.7% → 83.3% |
| DiveWind | 20.0% → 100% | 12.9% → 99.0% | 20.0% → 100% | 20.0% → 98.3% | 92% → 100% | 0.0% → 85.0% |
| eightballplay | 86.7% → 100% | 73.7% → 100% | 75.0% → 100% | 75.0% → 100% | 78% → 98% | 33.3% → 91.7% |
| PipyGames | 0.0% → 100% | 0.0% → 100% | 0.0% → 100% | 0.0% → 100% | – → 100% | 0.0% → 85.0% |
| snooker2019 | 0.0% → 100% | 0.0% → 100% | 0.0% → 98.3% | 0.0% → 98.3% | – → 86% | 0.0% → 95.0% |
| tailuge (3D) | 100% → 100% | 93.1% → 99.8% | 88.3% → 100% | 80.0% → 100% | 10% → 10% | 55.0% → 80.0% |

"First ball right" also depends on the game's physics: whether a ball clips a
pocket corner, how it comes off a cushion, how it spins.

## Now, every set

Two numbers in a cell are the median and the 95th percentile. Object-ball
direction leaves out balls that were touching another ball, since their first
move says nothing about the aim.

### Windows app

| Set | Frames | Table | Cushion line, px | Balls | False balls | Ball centre, px | Cue ball |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Classic Pool Game | 360 | 100% | 0.5 / 0.7 | 100% | 0.1% | 0.13 / 0.29 | 100% |
| Classic Pool Game, as played | 120 | 100% | 0.6 / 0.7 | 99.8% | 0.1% | 0.11 / 0.25 | 100% |
| Phone style (simulated) | 200 | 100% | 0.2 / 0.5 | 100% | 0.0% | 0.23 / 1.28 | 99.5% |
| Random tables (drawn) | 600 | 100% | 1.0 / 5.1 | 99.6% | 0.2% | 0.14 / 1.91 | 98.5% |
| billard3d (3D view) | 59 | 100% | 1.8 / 30.8 | 97.0% | 2.8% | 0.15 / 0.92 | 100% |
| Classic 8-ball, small windows | 12 | 100% | 0.5 / 0.6 | 100% | 0.0% | 0.11 / 0.17 | 100% |
| DiveWind | 60 | 100% | 1.0 / 1.5 | 99.0% | 0.0% | 0.16 / 0.87 | 100% |
| eightballplay | 60 | 100% | 1.1 / 6.0 | 100% | 0.0% | 0.36 / 0.46 | 100% |
| PipyGames | 60 | 100% | 0.1 / 0.7 | 100% | 0.0% | 0.06 / 0.66 | 100% |
| snooker2019 | 60 | 100% | 1.4 / 1.7 | 100% | 0.0% | 0.19 / 0.48 | 98.3% |
| tailuge (3D) | 60 | 100% | 1.0 / 1.3 | 99.8% | 0.0% | 0.12 / 0.43 | 100% |

| Set | Aim found | Aim, degrees | Aim within 0.1° | First ball right | Ghost ball, px | Object ball, degrees |
| --- | --- | --- | --- | --- | --- | --- |
| Classic Pool Game | 100% | 0.024 / 0.056 | 98% | 90.8% | 3.0 / 13.3 | 2.8 / 24.0 |
| Classic Pool Game, as played | 100% | 0.024 / 0.072 | 95% | 85.8% | 8.4 / 21.5 | 5.5 / 24.8 |
| Phone style (simulated) | 97.4% | 0.006 / 0.073 | 97% | 90.2% | 0.7 / 2.6 | 1.1 / 5.6 |
| Random tables (drawn) | 98.0% | 0.039 / 0.358 | 68% | 91.7% | 1.0 / 4.1 | 0.9 / 5.3 |
| billard3d (3D view) | 100% | 0.009 / 7.141 | 69% | 69.5% | 0.7 / 11.0 | 2.7 / 79.8 |
| Classic 8-ball, small windows | 91.7% | 0.021 / 0.048 | 100% | 83.3% | 2.4 / 4.2 | 1.4 / 5.5 |
| DiveWind | 98.3% | 0.004 / 0.016 | 100% | 85.0% | 0.4 / 3.0 | 2.3 / 4.6 |
| eightballplay | 100% | 0.007 / 0.033 | 98% | 91.7% | 0.4 / 22.3 | 0.2 / 27.8 |
| PipyGames | 100% | 0.004 / 0.022 | 100% | 85.0% | 0.5 / 1.3 | 0.3 / 1.5 |
| snooker2019 | 98.3% | 0.012 / 0.210 | 86% | 95.0% | 0.5 / 4.9 | 0.8 / 5.9 |
| tailuge (3D) | 100% | 0.469 / 1.356 | 10% | 80.0% | 3.3 / 9.5 | 6.5 / 15.5 |

### Browser script

| Set | Frames | Table | Cushion line, px | Balls | False balls | Ball centre, px | Cue ball |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Classic Pool Game | 360 | 100% | 0.3 / 0.5 | 100% | 0.5% | 0.15 / 0.33 | 100% |
| Classic Pool Game, as played | 120 | 100% | 0.3 / 0.4 | 99.8% | 0.4% | 0.13 / 0.28 | 100% |
| Phone style (simulated) | 200 | 100% | 0.2 / 0.5 | 99.9% | 0.0% | 0.21 / 1.20 | 99.5% |
| Random tables (drawn) | 600 | 100% | 1.0 / 5.1 | 99.6% | 0.1% | 0.13 / 1.94 | 98.2% |
| billard3d (3D view) | 59 | 100% | 1.2 / 30.0 | 98.2% | 3.8% | 0.14 / 0.86 | 100% |
| Classic 8-ball, small windows | 12 | 100% | 0.2 / 0.2 | 100% | 0.0% | 0.12 / 0.18 | 100% |
| DiveWind | 60 | 100% | 1.0 / 1.5 | 98.5% | 0.2% | 0.17 / 1.64 | 98.3% |
| eightballplay | 60 | 100% | 1.1 / 4.2 | 99.8% | 0.0% | 0.36 / 0.46 | 100% |
| PipyGames | 60 | 100% | 0.1 / 0.7 | 99.8% | 0.0% | 0.06 / 0.65 | 100% |
| snooker2019 | 60 | 100% | 1.2 / 1.7 | 99.9% | 0.0% | 0.19 / 0.47 | 98.3% |
| tailuge (3D) | 60 | 100% | 1.0 / 1.3 | 99.6% | 0.2% | 0.12 / 0.43 | 96.7% |

| Set | Aim found | Aim, degrees | Aim within 0.1° | First ball right | Ghost ball, px | Object ball, degrees |
| --- | --- | --- | --- | --- | --- | --- |
| Classic Pool Game | 99.7% | 0.023 / 0.052 | 98% | 91.4% | 3.3 / 13.8 | 3.1 / 24.5 |
| Classic Pool Game, as played | 99.2% | 0.024 / 0.063 | 99% | 85.0% | 8.6 / 22.0 | 5.8 / 26.6 |
| Phone style (simulated) | 97.4% | 0.007 / 0.061 | 97% | 90.2% | 0.6 / 2.2 | 0.9 / 4.5 |
| Random tables (drawn) | 97.8% | 0.034 / 0.372 | 68% | 92.5% | 0.9 / 4.3 | 0.9 / 8.0 |
| billard3d (3D view) | 100% | 0.010 / 7.145 | 69% | 72.9% | 0.6 / 11.1 | 2.8 / 69.9 |
| Classic 8-ball, small windows | 91.7% | 0.013 / 0.079 | 91% | 83.3% | 2.5 / 3.8 | 1.4 / 3.9 |
| DiveWind | 98.3% | 0.006 / 0.018 | 98% | 83.3% | 0.6 / 2.5 | 2.0 / 7.3 |
| eightballplay | 100% | 0.007 / 0.036 | 98% | 93.3% | 0.4 / 22.1 | 0.2 / 27.4 |
| PipyGames | 100% | 0.005 / 0.021 | 100% | 85.0% | 0.5 / 1.9 | 0.2 / 3.4 |
| snooker2019 | 98.3% | 0.012 / 0.148 | 93% | 95.0% | 0.4 / 4.9 | 0.6 / 5.8 |
| tailuge (3D) | 96.7% | 0.368 / 1.360 | 17% | 78.3% | 3.0 / 9.5 | 6.2 / 15.7 |

- **Classic Pool Game's** ghost ball reads 3 px off because its balls bounce
  apart before they visibly touch. CuePilot learns that from your shots: after
  40 live ones the ghost ball was 1.9 px off, and 3.0 instead of 8.4 in the
  as-played set. The first bounce was 1.5 px off instead of 9.2.
- **billard3d** has two rooms with black cloth and no visible cushion, which
  is where the 30 px comes from. It also draws a raised cue that points up to
  26° away from the shot when it lies over a rail.
- **tailuge** shows only a raised cue in 3D, so its aim is read less exactly.

## A game it had never seen

`snooker2019` was kept back until the end. First 40 frames, before anything
was changed for it, then the same set now (60 frames):

| | First look, app | First look, browser | Now, app | Now, browser |
| --- | --- | --- | --- | --- |
| Table found | 100% | 100% | 100% | 100% |
| Balls found | 99.6% | 99.2% | 100% | 99.9% |
| Cue ball | 90.0% | 87.5% | 98.3% | 98.3% |
| Aim found | 82.5% | 82.5% | 98.3% | 98.3% |
| Aim error, median | 0.055° | 0.038° | 0.012° | 0.012° |
| Aim error, worst 5% | 72° | 180° | 0.2° | 0.15° |
| First ball right | 70.0% | 67.5% | 95.0% | 95.0% |

Expect the first-look column on a game nobody has tried.

## Does the pot drop?

Thousands of made-up shots per set, judged by CuePilot and by the game's own
pocket rule. "Best shot drops" plays the shot CuePilot would suggest first,
with the ball exactly where the game has it.

| Set | App: agrees with the game | Finds shots that drop | Calls a drop that misses | App: best shot drops | Browser: best shot drops |
| --- | --- | --- | --- | --- | --- |
| Phone style (simulated) | 86.0% | 77.9% | 20.0% | 91% of 46 | 82% of 49 |
| Random tables (drawn) | 85.5% | 72.3% | 15.5% | 81% of 42 | 81% of 42 |
| Classic 8-ball, small windows | 82.7% | 83.3% | 21.3% | 100% of 11 | 92% of 12 |
| DiveWind | 90.4% | 80.7% | 8.2% | 91% of 54 | 86% of 51 |
| eightballplay | 85.6% | 71.4% | 17.8% | 94% of 54 | 96% of 54 |
| PipyGames | 73.0% | 53.7% | 0.2% | 100% of 53 | 100% of 53 |
| snooker2019 | 78.5% | 92.8% | 54.0% | 74% of 55 | 74% of 55 |
| tailuge (3D) | 88.0% | 89.8% | 21.3% | 100% of 45 | 94% of 46 |

On 18 December there were no suggestions, and it called few pots: it found 0%
of the ones that drop in three of the games, 15% in phone style and 16–76% in
the rest.

snooker2019 has more misses because its balls move up to 35 px between
checks, so a shot that should drop can skip past the pocket.

## What learning is worth

Values learned from every other frame, checked on the rest:

| Set | Turns at, ball radii | Keeps | First ball right | Bounce point, px | Angle after the cushion |
| --- | --- | --- | --- | --- | --- |
| Phone style (simulated) | 1.00 | 1.00 | 92% → 92% | 0.74 → 0.74 | 0.01° → 0.01° |
| Random tables (drawn) | 1.00 | 1.00 | 95% → 95% | 0.99 → 0.99 | 0.07° → 0.07° |
| billard3d (3D view) | 1.09 | 1.46 | 79% → 76% | 15.64 → 14.38 | 5.04° → 1.40° |
| Classic 8-ball, small windows | 1.00 | 1.00 | 100% → 100% | 1.03 → 1.03 | 0.23° → 0.23° |
| DiveWind | 1.00 | 1.00 | 83% → 83% | 0.82 → 0.82 | 1.13° → 1.13° |
| eightballplay | 1.00 | 0.82 | 97% → 100% | 1.27 → 1.27 | 4.80° → 0.01° |
| PipyGames | 1.00 | 0.80 | 93% → 93% | 0.27 → 0.27 | 4.33° → 0.00° |
| snooker2019 | 0.93 | 1.00 | 100% → 100% | 2.08 → 1.65 | 0.09° → 0.02° |
| tailuge (3D) | 1.01 | 1.00 | 83% → 83% | 2.82 → 2.89 | 2.45° → 2.45° |

In DiveWind and tailuge the angle off a cushion depends on spin and speed.
Shots there disagree too much for one number to help, so CuePilot leaves the
value alone. In billard3d the angle got better, but one shot fewer of 29 had
the right first ball.

Learning live, on a busy PC, from 40 shots in Classic Pool Game: it put the
cushion turn at 1.42 ball radii (really 1.32) and the touch at 2.18 (really
2.05). Before today's rewrite the same test failed, with 0.63 and nothing:
the learner needed more readings per shot than a busy PC gives it.

## A free online game

8 Ball Billiards Classic on CrazyGames, with the browser script, in the
game's local two-player mode. Shots were filmed and the balls tracked
afterwards. Distances are in px on a 1600 px wide picture.

| | |
| --- | --- |
| Filmed / went off cleanly | 60 / 39 (the other 21 never left the spot) |
| Direction to the first contact, off by | 0.04° median, 0.15° for 9 in 10, 1.27° worst (34 shots) |
| Distance from the line before a cushion | 0.1–0.2 px median, 9 px worst |
| After one cushion, nothing learned | 12–14 px median |
| After one cushion, learned from the other shots | 1–2 px median, 14 px worst |
| After two cushions, learned or not | 23–49 px median, spin decides |
| First ball right | 23 of 30 |
| Suggested pots that dropped | 15 of 17 |

This game sends balls off the cushion much flatter than a mirror would (it
keeps 0.58 of the speed into the cushion) and touches at 1.9 ball radii.
CuePilot learned both. The pocket rules were changed after looking at the
first film of this game, so it isn't a blind test. How shots are ranked was
changed after the last film.

The script also ran live in six of the open-source games: the table
and cue ball were found on all 120 checks and the aim on 119, at 30–67
readings a second. The aim was a median 0.01–0.09° off; billard3d's raised cue
put its worst at 4.4°.

## Live on screen

The real game in its own window, CuePilot running over it. The two window
rows are the final version. The other three need the PC unlocked and were
checked earlier the same day, before the last changes to aim reading and
learning.

| How it watches | Balls off by | Aim off by, median / max |
| --- | --- | --- |
| Finds the game itself | right window, 0.2 s | |
| Window, 100% screen | 0.49 px | 0.03° / 0.13° |
| Window, 125% screen | 0.81 px | 0.03° / 0.13° |
| Whole screen, 100% | 0.41 px | 0.03° / 0.12° |
| Box, 100% | 0.41 px | 0.03° / 0.12° |

CuePilot's own lines never showed up in what it captures. At 125% the
browser rounds the window's position by up to a pixel, which is in the answer
key, not in the overlay.

Speed, old against new, in turn on the same busy PC (every core near 99% from
other programs):

| | 18 December | Now |
| --- | --- | --- |
| Captured frame to line drawn, median | 58–73 ms | 46–47 ms |
| Same, 95th percentile | 192–225 ms | 109–110 ms |
| Table readings a second | 25–31 | 43–44 |
| Overlay frames a second | 117–129 | 82–84 |

On an idle PC on 18 December it was 22 ms from moving the cue to the line
following, 50 ms at the 95th percentile. That hasn't been measured again on
an idle PC.

## Corrections to the 18 December page

- **Phone style, first ball.** That page left out how often the first ball was
  right: 73% in phone style and 64% on the drawn tables, against 92% in the
  real game.
- **Phone style, test pictures.** 25 of the 200 frames were drawn wrong: when
  a shot took a cushion first, the guide went straight to the ball instead of
  to the cushion. They've been redrawn and every phone-style number here,
  old and new, uses the corrected set.
- **Ball size.** That version read balls about 2% too big. In Classic Pool
  Game that cancelled out the game's early contact, which made its ghost ball
  look better (1.0 px) than its reading was.
- **Pockets and touching balls** weren't scored then. Both had faults.

## Known limits

- Spin, throw and running out of speed aren't modelled.
- When a ball touches the cue ball and the game shows only a guide line, no
  aim is drawn.
- The phone game itself hasn't been tested live. It was tested on simulated
  pictures and on ten public screenshots, all of which it read. On the one
  with a clear aim, its ghost ball was 0.64 px from the game's own ring and
  its object line 0.2° from the game's.
- Strong 3D views from behind the cue aren't supported.

## Reproduce

```powershell
cd Apps\Windows
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m playwright install chromium
.venv\Scripts\python -m bench.fetch_testbeds
.venv\Scripts\python -m bench.games.fetch
.venv\Scripts\python -m bench.synth.render --out bench\data\synth_v1 --count 600 --seed 1000
.venv\Scripts\python -m bench.synth.phone8 --out bench\data\phone8_v1 --count 200 --seed 5000
.venv\Scripts\python -m bench.make_classic_set --out bench\data\classic_v1 --per-config 60 --seed 2026
.venv\Scripts\python -m bench.make_classic_set --out bench\data\classic_played --per-config 60 --seed 77 --substeps 1 --power 10,22 --configs 0,3
.venv\Scripts\python -m bench.games.pipy                  # and the other six
.venv\Scripts\python -m bench.board --out app.json        # add --userscript for the browser version
.venv\Scripts\python -m bench.tables app.json             # the tables above
.venv\Scripts\python -m bench.pots --limit 60
.venv\Scripts\python -m bench.learned
.venv\Scripts\python -m bench.live_modes --pos=-1400,200 --size 1300,820
.venv\Scripts\python -m bench.live_userscript pipy divewind
```

For the original code: build `bench\legacy_swift` (needs the Swift
toolchain), run `run_legacy.py` over a set, then
`python -m bench.evaluate <set> --legacy <out.jsonl>`.
