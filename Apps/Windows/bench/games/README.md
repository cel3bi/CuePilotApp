# bench/games: pool games the detector has never seen

Data lives in `bench/data/` (gitignored); the code that makes it is here. The networks have never been trained on any of
these games. The measuring rules after them were adjusted after looking at misses on every set here, so later scores
flatter them. `snooker2019` was kept back the longest: its first score, before anything was changed for it, is in
[ACCURACY.md](../../ACCURACY.md) next to the later one.

## Open-source games, exact labels (`bench/data/games/<name>/`)

Each game runs from a local copy in a headless browser. The script sets a random layout and aim, takes a screenshot and
reads the true positions from the game's own state.

```
cd Apps/Windows
.venv/Scripts/python -m bench.games.fetch            # clone (pinned commits) and build into bench/data/testbeds/
.venv/Scripts/python -m bench.games.tailuge          # one set; also --per-config 12 --seed 77 --out DIR
```

| set | game | licence | look |
|---|---|---|---|
| `tailuge` | tailuge/billiards | GPL-3.0 | 3D from above; 8-ball, 9-ball, snooker, three-cushion (no pockets) |
| `billard3d` | pepperonas/billard | MIT | 3D from above, three rooms with their own cloth and light; pool and snooker |
| `divewind` | DiveWind/billiards | MIT | flat, shaded balls; Chinese 8-ball, US pool and snooker tables, five cloths, one portrait size |
| `pipy` | mcj8089/8-ball-billiards | MIT, asks for credit to PipyGames | dark teal table, dashed guide line |
| `eightballplay` | manish2007-hue/8pool | MIT | flat green table, page around it |
| `classic8` | henshmi/Classic-8-Ball-Pool | MIT | same art as `classic_pool.py`, other physics; a control |
| `snooker2019` | Vhndaree/snooker | MIT | flat snooker, fixed 1366x768 canvas |

The GPL game is only run, never copied from. No code or art from these projects is in this
repository, apart from one screenshot of DiveWind's table in the userscript README.

`common.py` holds the shared parts. Every run lowers itself to below-normal priority, waits if another run is active and
closes its browser when it ends. The two 3D games draw on the graphics card; `BENCH_SOFTWARE_GL=1` draws them in
software, which is slow and uses every core.

### Labels

Same JSON as `bench/synth/README.md`, with these additions:

- `table.cushion_corners_px`: where the cushion is drawn to end (its nose). `table.bounce_corners_px`: where ball
  centres turn round. In an ideal game the two are one ball radius apart; the table below shows where they are not.
- `table.contact_distance_px`, `table.pockets_px`: the engine's own numbers.
- `truth`: the shot played in the game's own engine at a finer time step. `first_hit`, `ghost_px` (cue ball at contact),
  `object_dir` (where the object ball really went), `object_dir_ideal` (line of centres).
- `truth.object_blocked`: the object ball was touching something, so its first direction says nothing about aim.
- `physics`: the time step and shot speed used for `truth`.

### How the engines differ from ideal geometry

R is the ball radius in the game's units. "Turn line" is the distance from the drawn nose to the ball centre at a bounce.

| game | R | contact | turn line | cushion | pocket takes a ball when | aim, other |
|---|---|---|---|---|---|---|
| classic-pool (older set) | 19, drawn 18.5 | 38 | 25: ball stops about 6 units short | mirror | see `classic_pool.py` | stick only |
| classic8 | 19, drawn 18.5 | 38 | 19 | mirror, 1.8 % speed loss | centre within 48 of the pocket | up to 50 units per frame and no sweep, so real contacts are coarse |
| tailuge | 0.03275 m | 2R | R | spin and friction, not a mirror | corner 2.2R circle, middle 1.8R, set back behind the turn line; round jaws | throw between balls; 1/512 s steps |
| billard3d | 0.028575 m, snooker 0.02625 | 2R | R | spin and friction, not a mirror | corner 0.058 m, middle 0.065; snooker 0.0445, 0.0525; straight jaws | throw; one room has hollows in the cloth and dead rails; its own ghost ball is drawn a few px off (camera parallax) |
| divewind | same real sizes | 2R | R | bounce 0.78 and lower with speed, friction 0.26, spin | circles per table; round or straight jaws | throw 0.055; 1 ms steps |
| pipy | 13.5 | 27 | R | across x0.80, along kept: comes off flatter | centre within 27; no cushion within 53.5 of a pocket | 4 steps per frame, up to 7.7 units each |
| eightballplay | 13.5 | 27 | R | across x0.82, along kept: comes off flatter | centre within 25.5; no cushion near a pocket | 4 steps per frame, up to 6 units each |
| snooker2019 | 15 | 30 | about R, but its rectangle and the painted nose disagree by 1-2 px | mirror, no loss | centre within 35 | up to 35 units per frame, no sweep; dashed line ends at the mouse |

What this means for an aim overlay:

- Contact distance is 2R everywhere, and the turn line is one radius from the drawn nose in all but classic-pool.
- A first bounce as a perfect mirror is right for three of the eight. The others come off flatter, or turn with spin.
- Pocket size varies most: from 1.7R to 2.5R, measured from different centres.
- The object ball leaves within a few tenths of a degree of the line of centres in the simple engines, and up to a few
  degrees off it in the three with throw.
