"""Generate a SYNTHETIC phantom NIfTI-1 volume (a noisy head-like ellipsoid with a bright blob).

For testing upload + the MRI viewer without real patient data. It is NOT an MRI and has no clinical meaning.
Usage:  python scripts/make_phantom_nifti.py out.nii.gz [--shift 0.0] [--size 64]
Only needs the standard library + numpy-free pure Python (small volumes only).
"""
import argparse
import gzip
import math
import random
import struct


def build(size: int, shift: float) -> bytes:
    rnd = random.Random(7)
    c = (size - 1) / 2
    data = bytearray()
    for z in range(size):
        for y in range(size):
            for x in range(size):
                r = math.sqrt(((x - c) / (0.42 * size)) ** 2 + ((y - c) / (0.5 * size)) ** 2 + ((z - c) / (0.45 * size)) ** 2)
                v = 400 if r < 1 else 0
                if r < 0.55:
                    v += 200
                d = math.sqrt((x - c - 8 - shift * 4) ** 2 + (y - c + 5) ** 2 + (z - c) ** 2)
                if d < 6 + shift * 3:
                    v += 700
                v = max(0, v + (rnd.randint(-25, 25) if r < 1.2 else 0))
                data += struct.pack("<h", v)
    h = bytearray(352)
    struct.pack_into("<i", h, 0, 348)
    struct.pack_into("<8h", h, 40, 3, size, size, size, 1, 1, 1, 1)
    struct.pack_into("<h", h, 70, 4)   # datatype int16
    struct.pack_into("<h", h, 72, 16)  # bitpix
    struct.pack_into("<8f", h, 76, 1, 1.0, 1.0, 1.0, 0, 0, 0, 0)
    struct.pack_into("<f", h, 108, 352.0)  # vox_offset
    struct.pack_into("<h", h, 254, 1)      # sform_code
    struct.pack_into("<4f", h, 280, 1, 0, 0, -c)
    struct.pack_into("<4f", h, 296, 0, 1, 0, -c)
    struct.pack_into("<4f", h, 312, 0, 0, 1, -c)
    h[344:348] = b"n+1\x00"
    return bytes(h) + bytes(data)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--shift", type=float, default=0.0, help="grows the bright blob (simulates a later timepoint)")
    ap.add_argument("--size", type=int, default=64)
    a = ap.parse_args()
    raw = build(a.size, a.shift)
    open(a.out, "wb").write(gzip.compress(raw) if a.out.endswith(".gz") else raw)
    print(f"wrote {a.out} ({len(raw)} bytes uncompressed) - synthetic phantom, not an MRI")
