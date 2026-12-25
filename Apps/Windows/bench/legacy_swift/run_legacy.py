"""Run the original Swift CueVision detector over a folder of PNGs.

Usage: python run_legacy.py <dir-of-pngs> <out.jsonl> [--exe PATH] [--repeat N]

Each PNG is converted to raw RGBA (png_to_rgba.py) in a temp dir, passed to
legacy-detect.exe, and its JSON line is written to out.jsonl with an added
"image" field (the PNG file name). Failures are written as
{"image": ..., "error": ...} lines so the output stays one line per input.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from png_to_rgba import convert

HERE = Path(__file__).resolve().parent


def find_exe() -> Path:
    candidate = HERE / ".build" / "legacy-detect.exe"  # copied here by build.ps1
    if candidate.exists():
        return candidate
    sys.exit("legacy-detect.exe not found; run build.ps1 first")


def swift_env() -> dict:
    """Make sure the Swift runtime DLLs are on PATH (a fresh shell has them
    after install; an old one may not)."""
    env = os.environ.copy()
    extra = []
    root = os.environ.get("SWIFT_RUNTIME_BIN")
    if root:
        extra.append(root)
    roots = [Path(p) for p in os.environ.get("SWIFT_INSTALL_ROOT", "").split(os.pathsep) if p]
    for base in roots + [Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Swift"]:
        runtimes = base / "Runtimes"
        if runtimes.is_dir():
            for version in sorted(runtimes.iterdir(), reverse=True):
                bin_dir = version / "usr" / "bin"
                if bin_dir.is_dir():
                    extra.append(str(bin_dir))
                    break
    if extra:
        env["PATH"] = os.pathsep.join(extra + [env.get("PATH", "")])
    return env


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("png_dir")
    parser.add_argument("out_jsonl")
    parser.add_argument("--exe", type=Path, default=None)
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()

    exe = args.exe or find_exe()
    env = swift_env()
    pngs = sorted(p for p in Path(args.png_dir).iterdir() if p.suffix.lower() == ".png")
    if not pngs:
        sys.exit(f"no PNGs in {args.png_dir}")

    ok = 0
    with tempfile.TemporaryDirectory(prefix="legacy_rgba_") as tmp, \
            open(args.out_jsonl, "w", encoding="utf-8") as out:
        for png in pngs:
            raw = Path(tmp) / (png.stem + ".rgba")
            try:
                convert(str(png), str(raw))
                cmd = [str(exe), str(raw)]
                if args.repeat > 1:
                    cmd += ["--repeat", str(args.repeat)]
                proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=600)
                line = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
                record = json.loads(line) if line else {"error": proc.stderr.strip() or f"exit {proc.returncode}"}
            except Exception as exc:  # keep going; one bad frame shouldn't stop a batch
                record = {"error": repr(exc)}
            finally:
                raw.unlink(missing_ok=True)
            record.pop("file", None)
            record = {"image": png.name, **record}
            out.write(json.dumps(record) + "\n")
            if "error" not in record:
                ok += 1
            print(f"{png.name}: " + (f"{record.get('elapsed_ms', 0):.1f} ms, "
                                      f"{len(record.get('balls', []))} balls"
                                      if "error" not in record else f"ERROR {record['error']}"))
    print(f"{ok}/{len(pngs)} ok -> {args.out_jsonl}")


if __name__ == "__main__":
    main()
