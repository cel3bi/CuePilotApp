# bench/synth: synthetic pool frames with exact ground truth

Standalone generator (numpy + opencv only). It does not import or know about the detector.

```
cd Apps/Windows
.venv/Scripts/python -m bench.synth.truth                       # model self-checks
.venv/Scripts/python -m bench.synth.render --out bench/data/synth_v1 --count 600 --seed 1000
.venv/Scripts/python -m bench.synth.render --out bench/synth --count 0 --seed 1000 --preview
```

Frame `i` uses seed `S+i` and is written as `DIR/{i:06d}.png` + `.json`. `--no-perspective` forces
top-down frames, `--workers K` sets the process count (default min(8, cores/4)), and `--preview` writes
`preview.png` and `preview_truth.png` (first 16 frames, truth drawn on top). From Python:
`img, labels = render_frame(seed, **overrides)`, where the overrides are `size, dpi, rotated, perspective, rack,
n_balls, cue_ball, stick, guideline, degrade, felt, frame`.

## Coordinates

- **px**: image pixels, x right, y down, OpenCV convention (pixel centres at integer coordinates).
- **table**: the cushion-nose rectangle is `[0,L]x[0,W]` with `L = 100` (units are 1 % of the
  nose-to-nose length) and `W = L / U(1.9, 2.1)`. A ball centre lives in `[R, L-R] x [R, W-R]`.
- `H_table_to_image` maps table to px (full precision). Every `*_px` value is `H` applied to the
  `*_table` value.
- **Rotation**: in non-rotated frames, table +x is image right and table +y is image down, so table `(0,0)` (pocket
  `tl`) is at the image top-left. In rotated frames (~15 %, mostly portrait windows) the table is turned
  +90 degrees: table +x is image down and table +y is image left, so `tl` is at the image **top-right** and `tr` at the
  bottom-right. `cushion_corners_px` and pocket ids always follow table order (TL,TR,BR,BL = table
  (0,0),(L,0),(L,W),(0,W)). A detector cannot tell the two long rails or the two ends apart, so compare in px,
  or match pockets by nearest `center_px` and take the best of the 4 table symmetries.
- **Perspective** (~15 %): the table layer (felt, balls, cue, guideline) is warped by a homography from a camera
  tilted by at most about 6 degrees. HUD stays flat. Balls are warped flat discs, so `center_px = H*center_table`
  exactly. `radius_px` is `R*sqrt(|det J_H|)` at the centre, and `ball_radius_px` is the median over the balls
  (exactly `scale_px*R` when top-down).
- **dpi_scale**: `width/height` are physical pixels. The dpi factor multiplies every UI size (bars, fonts, line widths,
  margins, guideline width), so the table gets less room. Only combinations with `min(w,h)/dpi >= 540` occur.

## Labels (`NNNNNN.json`)

```
image, seed, width, height, dpi_scale, perspective, rotated, H_table_to_image (3x3)
table: cushion_corners_px [TL,TR,BR,BL], length L, width W, ball_radius R, scale_px (top-down px per unit)
ball_radius_px
pockets[6]: id tl|tc|tr|bl|bc|br, center_table, center_px, capture_radius, hole_radius   (table units)
balls[]:    kind cue|eight|solid|stripe, number 0-15, center_table, center_px, radius_px
cue:        null | {stick, guideline, angle_table, angle_px, tip_px (null without stick), tip_gap}
truth:      null | {cue_path_table/px, cue_end, cue_pocket, first_hit, ghost_table/px,
                    object_path_table/px, object_end, object_hit, object_pocket, cue_after_dir_table}
distractors[]: {kind hud_ball|tray_ball|spin|round_button, number, center_px, radius_px}
degrade: {blur sigma, noise sigma, jpeg quality} (null = not applied);  style: {felt, frame, rack}
```

`cue` and `truth` are null when there is no cue ball or nothing shows the aim (no stick and no guideline).
`angle_*` is the aim direction (cue ball travel). `tip_px` is the centre of the tip face, `(R + tip_gap)` behind the
cue-ball centre along the aim. The stick is drawn in the table plane, so it is warped with the table in perspective frames.

## Pockets

Corner pocket centre: the cushion corner moved outward along the diagonal by a setback of 0 to 0.8R. Side pocket centre:
the long-rail midpoint moved outward (perpendicular) by 0 to 0.7R. Each cushion nose ends at a **jaw tip**:
1.5R-2.3R from the corner, or 1.4R-2.0R from the rail midpoint.

- `hole_radius`: the drawn dark disc. It passes exactly through the jaw tips.
- `capture_radius`: distance from the pocket centre to a ball centre resting against a jaw tip, i.e. the
  point `(tip_x, R)` for the top rail. So on the ball-centre line (`y=R` etc.) the capture circle's chord is
  exactly the mouth between the jaw tips. `capture_radius > hole_radius` always.

No ball is ever placed within `capture_radius + 0.05R` of a pocket centre.

## Reference shot model (`truth.py`, table space, exact)

The cue-ball centre moves from the cue ball along the aim ray. Of all possible events, the earliest wins (ties go to
ball, then pocket, then cushion):

1. **Ball**: centre distance to an object ball reaches `2R`. The cue centre at that moment is the **ghost**. The object ball
   then moves along `(object - ghost)/2R`. The cue ball's after-contact direction is the tangent
   `aim - (aim.n)n`, normalised, or null for a dead-straight hit. The cue path ends at the ghost.
2. **Pocket**: the centre enters a pocket's capture circle. The path ends at the entry point on the circle, and the
   pocket id is recorded (`cue_pocket` / `object_pocket`).
3. **Cushion**: the centre reaches `x=R`, `x=L-R`, `y=R` or `y=W-R` and mirrors (both components at an exact corner).
   Inside a pocket mouth the capture circle is always reached first, so there is no special case.

Limits: the cue path reflects at most 4 times and the object path at most 3. The next cushion contact after that ends the path
(`*_end = "cushion"`). Total travel is capped at `3L` (`*_end = "length"`). The object path ignores the cue ball and
stops at the first other ball it would touch (`object_hit`, `object_end = "ball"`).

## Scene variety

Window sizes 1280x720, 1600x900, 1920x1080, 2560x1440 and 1080x1920. HUD bars with avatars, names, potted-ball icons,
buttons, round icon buttons, a spin selector (a white disc with a red dot), a power bar, and a white tray with balls
(35 %). Wood or metal frame, diamonds, pocket liners. Felt colours: green, blue, teal, red, purple, grey and dark green,
with a vignette, fine noise and mottling. Balls: `R = L*U(0.009, 0.022)`, 1-16 per frame, cue ball in 95 %, a full
rack in 10 %, otherwise a mix of free, touching, frozen-on-cushion and near-pocket spots. Stick in 80 % (tip gap 0-3R),
guideline in 50 %. The aim goes at a ball (60 %, 15 % of those dead straight), at a pocket (15 %) or anywhere.
Degradations: blur 20 %, noise 25 %, JPEG q60-95 30 %.
