"""Run the Python pipeline on a DNG and save what the iOS app is checked against.

    python scripts/export_ios_reference.py data/ios/DSC_2223.dng
    python scripts/export_ios_reference.py data/ios/DSC_2223.dng --denoise learned --model runs/dncnn_all_30k/model.pt
    python scripts/export_ios_reference.py data/detector/DSC_2300.dng --wb as-shot

Writes, next to --out (default results/ios/):
    <stem>_<denoise>_<wb>.reference.json   stage values at fixed probe pixels + channel means
    <stem>_<denoise>_<wb>.python.png       16-bit output, for compare_ios_output.py

Copy the .reference.json to the phone (Files app) and load it in the app with the DNG.
"""

import json
import time
from pathlib import Path

import numpy as np

from isp import cliutil
from isp import config as C
from isp import pipeline as P
from isp.context import build_context
from isp.ios_export import probe_points, reference_probes
from isp.rawio import load_raw


def iso_from_exif(path) -> int | None:
    try:
        import exifread

        with open(path, "rb") as f:
            tags = exifread.process_file(f, details=False)
        for key in ("EXIF ISOSpeedRatings", "EXIF PhotographicSensitivity", "Image ISOSpeedRatings"):
            if key in tags:
                return int(str(tags[key].values[0]))
    except Exception:  # noqa: BLE001
        return None
    return None


def main():
    ap = cliutil.parser(__doc__)
    ap.add_argument("dng")
    ap.add_argument("--out", default=None)
    ap.add_argument("--iso", type=int, default=None, help="default: from the file's EXIF")
    ap.add_argument("--denoise", choices=["guided", "learned", "none"], default="guided")
    ap.add_argument("--model", default=None, help="checkpoint (.pt) for --denoise learned")
    ap.add_argument("--wb", choices=["config", "as-shot"], default="config")
    args = ap.parse_args()

    cfg, calib = cliutil.load(args)
    frame = load_raw(args.dng, C.black_rggb(cfg), C.white_level(cfg))
    iso = args.iso or iso_from_exif(args.dng) or cliutil.iso_from_path(args.dng)
    if iso is None:
        ap.error("no ISO in the file; pass --iso")
    ctx = build_context(cfg, calib, frame.black_rggb, frame.white, frame.mosaic.shape, "full", iso=iso)
    if ctx.lsc_rgb is None:
        ap.error("no shading map: run scripts/calibrate.py first (the app always applies shading)")
    if args.wb == "as-shot":
        if frame.as_shot_wb is None:
            ap.error("no as-shot white balance in the file")
        ctx.wb_gains = np.asarray(frame.as_shot_wb, dtype=np.float64)

    steps = P.with_params(P.DEFAULT_STEPS, "denoise", method=args.denoise)
    if args.denoise == "learned":
        if not args.model:
            ap.error("--denoise learned needs --model")
        from isp.learned.infer import TorchDenoiser

        ctx.learned_denoiser = TorchDenoiser(args.model, ctx.noise)

    t0 = time.perf_counter()
    res = P.run(frame.mosaic, ctx, steps, keep=True)
    total = time.perf_counter() - t0
    h, w = frame.mosaic.shape
    pts = probe_points(h, w)
    ref = reference_probes(res.intermediates, pts)
    ref.update({
        "format": 1, "dng": Path(args.dng).name, "mosaic_hw": [h, w], "cfa": frame.cfa, "offset": list(frame.offset),
        "iso": iso, "denoise": args.denoise, "wb": args.wb, "wb_gains_rgb": np.asarray(ctx.wb_gains).tolist(),
        "model": args.model, "python_ms": {n: 1e3 * t for n, t in res.timings}, "python_total_ms": 1e3 * total,
    })

    out = Path(args.out or cliutil.results(cfg) / "ios")
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{Path(args.dng).stem}_{args.denoise}_{args.wb.replace('-', '')}"
    (out / f"{stem}.reference.json").write_text(json.dumps(ref))
    cliutil.save_png(out / f"{stem}.python.png", res.image, bits=16)
    print(f"{w}x{h}, CFA {frame.cfa} offset {frame.offset}, ISO {iso}, denoise {args.denoise}, wb {args.wb}")
    print(f"  {len(pts)} probe pixels x {len(ref['stages'])} stages, Python {1e3 * total:.0f} ms")
    print(f"  -> {out / (stem + '.reference.json')}")
    print(f"  -> {out / (stem + '.python.png')}")


if __name__ == "__main__":
    main()
