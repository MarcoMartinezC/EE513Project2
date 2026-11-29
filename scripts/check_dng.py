"""Check that a converted DNG holds exactly the NEF's raw data, aligned the same way.

    python scripts/check_dng.py data/detail/DSC_2223.NEF data/ios/DSC_2223.dng

Both files go through ``rawio.load_raw`` (rawpy). The app is only "running
your pipeline on your captures" if this prints IDENTICAL: same shape, same
CFA phase, same DN at every site. Also reports the DNG's compression, which
the app needs to be 1 (uncompressed).
"""

import argparse
import struct
import sys

import numpy as np

from isp.rawio import load_raw


def dng_compression(path) -> list[int]:
    """Compression tag of every IFD reachable from IFD0 and its SubIFDs (minimal TIFF walk)."""
    with open(path, "rb") as f:
        data = f.read()
    end = "<" if data[:2] == b"II" else ">"
    u16 = lambda o: struct.unpack_from(end + "H", data, o)[0]  # noqa: E731
    u32 = lambda o: struct.unpack_from(end + "I", data, o)[0]  # noqa: E731
    seen, todo, found = set(), [u32(4)], []
    while todo:
        off = todo.pop()
        if off == 0 or off in seen or off >= len(data):
            continue
        seen.add(off)
        n = u16(off)
        tags = {}
        for k in range(n):
            e = off + 2 + 12 * k
            tag, typ, cnt = u16(e), u16(e + 2), u32(e + 4)
            size = {3: 2, 4: 4, 13: 4}.get(typ, 1) * cnt
            val_off = e + 8 if size <= 4 else u32(e + 8)
            if tag == 330:  # SubIFDs
                todo += [u32(val_off + 4 * i) for i in range(cnt)]
            elif tag in (254, 259, 262):
                tags[tag] = u16(val_off) if typ == 3 else u32(val_off)
        if tags.get(262) == 32803:  # CFA
            found.append(tags.get(259))
        todo.append(u32(off + 2 + 12 * n))
    return found


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("nef")
    ap.add_argument("dng")
    args = ap.parse_args()
    a, b = load_raw(args.nef), load_raw(args.dng)
    comp = dng_compression(args.dng)
    print(f"NEF: {a.mosaic.shape[1]}x{a.mosaic.shape[0]} CFA {a.cfa} offset {a.offset} black {a.black_rggb} white {a.white}")
    print(f"DNG: {b.mosaic.shape[1]}x{b.mosaic.shape[0]} CFA {b.cfa} offset {b.offset} black {b.black_rggb} white {b.white}")
    print(f"DNG raw IFD compression: {comp}  (1 = uncompressed, what the app reads; 7 = lossless JPEG)")
    if a.as_shot_wb is not None and b.as_shot_wb is not None:
        print(f"as-shot WB  NEF {np.round(a.as_shot_wb, 4)}  DNG {np.round(b.as_shot_wb, 4)}")
    ok = a.mosaic.shape == b.mosaic.shape and a.cfa == b.cfa and a.offset == b.offset
    if ok:
        diff = np.abs(a.mosaic.astype(np.float64) - b.mosaic)
        ok = diff.max() == 0
        print(f"max |NEF - DNG| = {diff.max():.0f} DN over {diff.size} sites")
    if comp and comp[0] != 1:
        print("re-convert with compression off (see ios/README.md)")
    print("IDENTICAL" if ok else "DIFFERENT: the app would not be processing the same data")
    sys.exit(0 if ok and comp and comp[0] == 1 else 1)


if __name__ == "__main__":
    main()
