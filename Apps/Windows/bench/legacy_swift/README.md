# legacy_swift: the original Swift vision code, built on Windows

This builds the repo's existing `Sources/CueVision` code (plus `CueGeometry` and
`CueDiagnostics`) unchanged, so the "before" accuracy comes from the old code
itself and not from a port.

## Layout

| File | Purpose |
| --- | --- |
| `Package.swift` | Standalone SwiftPM package (tools 6.0, Swift 6 mode like the root package) |
| `build.ps1` | Copies the three modules from `../../../../Sources` into `_src/`, then runs `swift build` |
| `Sources/legacy-detect/main.swift` | CLI: raw RGBA in, JSON out |
| `png_to_rgba.py` | PNG/JPG to raw RGBA (Pillow) |
| `run_legacy.py` | Runs a folder of PNGs and writes JSONL |

SwiftPM won't accept target paths outside the package root, so `build.ps1`
copies the sources into `_src/` (gitignored) on every build and writes
`_src/SOURCE_REV.txt` with the commit and any uncommitted changes in those
modules. Don't edit `_src/`, because the next build overwrites it.

No shims were needed: the modules compile as-is with Swift 6.4.2 on Windows.

## Build

Requires the Swift toolchain for Windows (swift.org, or `winget install Swift.Toolchain`).

```powershell
powershell -ExecutionPolicy Bypass -File build.ps1            # release (default)
powershell -ExecutionPolicy Bypass -File build.ps1 -Configuration debug
```

The output is copied to `.build\legacy-detect.exe`. SwiftPM 6.4 puts the real
build under `.build\out\Products\Release-windows-x86_64\`. The warning
`unable to create symbolic link at ...\.build\release` is harmless: Windows
needs Developer Mode for symlinks.

## Run

```powershell
python png_to_rgba.py frame.png frame.rgba
.build\legacy-detect.exe frame.rgba [--repeat N] [--pretty]

python run_legacy.py <dir-of-pngs> <out.jsonl> [--repeat N]
```

Raw format: little-endian `uint32 width`, `uint32 height`, then
`width*height*4` bytes of RGBA8, row-major from the top left.

The exe needs the Swift runtime DLLs from `<install root>\Runtimes\<version>\usr\bin`
on PATH. The installer adds that folder to the user PATH, but a shell opened
before the install won't see it, and the exe then exits with `-1073741515`
(DLL not found). `run_legacy.py` adds the folder itself; set
`SWIFT_INSTALL_ROOT` if Swift isn't under `%LOCALAPPDATA%\Programs\Swift`.

`--repeat N` runs `VisionAnalyzer.analyze` N times, with a fresh analyzer each
time. Without a fresh analyzer, the actor's duplicate-frame cache would skip
detection on repeats.

## Output (one JSON line per image, pixel coordinates)

- `table`: `corners` as `[[x,y]...]` in TL, TR, BR, BL order, plus `confidence`.
  `null` if no table was found.
- `pockets`: `[{id, center, confidence}]`
- `balls`: `[{id, kind, center, radius, confidence, class_confidence, occluded}]`.
  `kind` is one of `cue`, `solid`, `stripe`, `eight` or `unknown`.
- `cue_line`: `{start, end, angle_radians, confidence}` or `null`.
  `start` is the cue-ball centre when a cue ball is found.
- `overall_confidence`
- `elapsed_ms`: time inside `analyze()` only, so file reading and process
  start are excluded. With `--repeat`, the output also has
  `elapsed_ms_runs`, `elapsed_ms_min` and `elapsed_ms_median`.
- `run_legacy.py` adds `image` (the file name). Failures come out as
  `{"image", "error"}`.

`analyze()` also runs `PixelPowerTrackEstimator`, a full-frame scan. Its result
is not printed, but its cost is included in `elapsed_ms`.
