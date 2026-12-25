# Recognition model

Two small networks (126,000 weights each) shared by the Windows app and the
browser script.

| | Input | Output |
| --- | --- | --- |
| `find` | whole window, 384 × 384 | where the table is |
| `read` | the table, straightened to 576 × 320 | cushion lines, balls and their kinds, pockets, the game's ghost ball, rough aim |

They say what everything is. Exact positions and angles are then measured on
the full-resolution pixels.

`model/` holds the trained weights: `find.onnx` and `read.onnx` for OpenCV,
`boardnet.bin` and `boardnet.json` for the browser.

## Training

They've only ever seen generated pictures: random tables, cloths, rails,
pockets, ball sets, cues, guide lines, camera tilts and screen clutter from
`train/wild.py`, plus the two generators in `Apps/Windows/bench/synth`. No
real game is in the training data. The measuring code after the networks was
adjusted while looking at mistakes on the test games.
[ACCURACY.md](../Apps/Windows/ACCURACY.md) says which scores were taken
before a game had been looked at; those are the fair ones.

```powershell
python make_data.py D:\frames                 # draw the pictures
python pack.py D:\pack D:\frames              # decode them once
python train.py D:\pack D:\run --mode find --steps 9000
python train.py D:\pack D:\run --mode read --steps 30000
python export.py D:\run ..\model
```

Needs PyTorch with CUDA, OpenCV, numpy and onnx.
