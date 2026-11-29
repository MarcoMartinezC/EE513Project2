"""Full-frame comparison of the app's 16-bit PNG with the Python pipeline's.

    python scripts/compare_ios_output.py results/ios/DSC_2223_guided_config.python.png ~/Downloads/DSC_2223_guided_config.ios.png

Reports PSNR, largest difference, and the share of pixels that would differ
in an 8-bit image. Writes a difference heat map next to the app's PNG.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from isp.cliutil import load_rgb, save_png


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("python_png")
    ap.add_argument("ios_png")
    args = ap.parse_args()
    a = load_rgb(args.python_png)[..., :3].astype(np.float64)
    b = load_rgb(args.ios_png)[..., :3].astype(np.float64)
    if a.shape != b.shape:
        raise SystemExit(f"shapes differ: {a.shape} vs {b.shape}")
    d = b - a
    mse = float(np.mean(d**2))
    report = {
        "psnr_db": float(10 * np.log10(1.0 / mse)) if mse > 0 else float("inf"),
        "max_abs": float(np.abs(d).max()),
        "mean_abs": float(np.abs(d).mean()),
        "share_differing_8bit": float(np.mean(np.any(np.round(a * 255) != np.round(b * 255), axis=-1))),
        "mean_diff_rgb": d.reshape(-1, 3).mean(axis=0).tolist(),
    }
    for k, v in report.items():
        print(f"{k:22s} {v}")
    heat = np.abs(d).max(axis=-1)
    heat = np.clip(heat / max(heat.max(), 1e-12), 0, 1)
    out = Path(args.ios_png).with_suffix(".diff.png")
    save_png(out, np.repeat(heat[..., None], 3, axis=-1))
    Path(args.ios_png).with_suffix(".compare.json").write_text(json.dumps(report, indent=1))
    print(f"difference map (scaled to its max) -> {out}")


if __name__ == "__main__":
    main()
