"""Convert an image (PNG/JPG/...) to the raw format legacy-detect reads.

Format: little-endian uint32 width, uint32 height, then width*height*4 bytes
RGBA8, row-major, top-left origin.

Usage: python png_to_rgba.py <in.png> <out.rgba>
"""
import struct
import sys

from PIL import Image


def convert(src: str, dst: str) -> tuple[int, int]:
    with Image.open(src) as im:
        rgba = im.convert("RGBA")
        width, height = rgba.size
        with open(dst, "wb") as f:
            f.write(struct.pack("<II", width, height))
            f.write(rgba.tobytes())
    return width, height


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python png_to_rgba.py <in.png> <out.rgba>")
    w, h = convert(sys.argv[1], sys.argv[2])
    print(f"{sys.argv[2]}: {w}x{h}")
