"""Export what the iOS app needs: calibration, lookup table, defect list, and (optionally) the denoiser as Core ML.

    python scripts/export_ios_bundle.py
    python scripts/export_ios_bundle.py --model runs/dncnn_all_30k/model.pt [--fp16]

Writes ios/ISPRaw/ISPBundle/ (add to Xcode as a folder reference) and, with
--model, ios/ISPRaw/Models/DnCNN.mlpackage (add to the app target so Xcode
compiles it; a model inside a folder reference is copied but not compiled).

Core ML conversion needs coremltools in the course venv:
    uv pip install --python ../.venv/bin/python coremltools
On macOS the converted model is also run once and compared with PyTorch.
"""

import json
import platform
from pathlib import Path

import numpy as np

from isp import cliutil
from isp.ios_export import build_bundle


def convert_coreml(checkpoint: str, out_dir: Path, fp16: bool, mosaic_hw) -> dict:
    """One 8-channel input (noisy planes, then sigma planes) with exactly the tile shapes
    the app will use (EnumeratedShapes). A flexible range up to 1024 made Core ML size its
    GPU / Neural Engine buffers for the largest shape and ran the iPhone out of memory."""
    import coremltools as ct
    import torch

    from isp.ios_export import tile_shapes
    from isp.learned.export import load_checkpoint

    model = load_checkpoint(checkpoint)
    if not model.noise_map:
        raise SystemExit("the app expects a model with a noise map input (noise_map=True)")
    tile, pad = 512, model.config()["depth"] + 4
    shapes = tile_shapes(mosaic_hw[0] // 2, mosaic_hw[1] // 2, tile, pad)
    c = model.in_ch

    class Joined(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            return self.m(x[:, :c], x[:, c:])

    wrapped = Joined(model).eval()
    traced = torch.jit.trace(wrapped, torch.rand(1, 2 * c, *shapes[-1]) * 0.5)
    full = [(1, 2 * c, h, w) for h, w in shapes]
    largest = max(full, key=lambda s: s[2] * s[3])
    enum = ct.EnumeratedShapes(shapes=full, default=largest) if len(full) > 1 else ct.Shape(shape=full[0])
    precision = ct.precision.FLOAT16 if fp16 else ct.precision.FLOAT32
    ml = ct.convert(traced, inputs=[ct.TensorType(name="x", shape=enum)], outputs=[ct.TensorType(name="denoised")],
                    convert_to="mlprogram", compute_precision=precision, minimum_deployment_target=ct.target.iOS17)
    ml.short_description = f"DnCNN packed-Bayer denoiser from {checkpoint}; input = noisy (4) + sigma (4) planes"
    name = "DnCNN_fp16.mlpackage" if fp16 else "DnCNN.mlpackage"
    ml.save(str(out_dir / name))

    info = {"model": name, "precision": "float16" if fp16 else "float32", "checkpoint": str(checkpoint),
            "tile": tile, "pad": pad, "max_side": max(max(s) for s in shapes), "input": "x", "shapes": shapes,
            "noise_map": True, "config": model.config()}
    if platform.system() == "Darwin":
        rng = np.random.default_rng(0)
        h, w = shapes[0]
        xn = rng.random((1, c, h, w), dtype=np.float32)
        sn = (0.01 + 0.02 * rng.random(xn.shape)).astype(np.float32)
        with torch.no_grad():
            ref = model(torch.from_numpy(xn), torch.from_numpy(sn)).numpy()
        out = ml.predict({"x": np.concatenate([xn, sn], axis=1)})["denoised"]
        info["max_abs_diff_vs_torch_on_mac"] = float(np.abs(out - ref).max())
    return info


def main():
    ap = cliutil.parser(__doc__)
    ap.add_argument("--out", default="ios/ISPRaw/ISPBundle")
    ap.add_argument("--models-out", default="ios/ISPRaw/Models")
    ap.add_argument("--model", default=None, help="checkpoint (.pt) to convert to Core ML")
    ap.add_argument("--fp16", action="store_true", help="also write a float16 model (Neural Engine)")
    args = ap.parse_args()
    cfg, calib = cliutil.load(args)
    out = Path(args.out)

    bundle = build_bundle(cfg, calib, out)
    if args.model:
        models = Path(args.models_out)
        models.mkdir(parents=True, exist_ok=True)
        bundle["learned"] = convert_coreml(args.model, models, fp16=False, mosaic_hw=bundle["mosaic_hw"])
        if args.fp16:
            bundle["learned_fp16"] = convert_coreml(args.model, models, fp16=True, mosaic_hw=bundle["mosaic_hw"])
        (out / "calibration.json").write_text(json.dumps(bundle, indent=1))

    sh = bundle["shading"]
    print(f"bundle -> {out}/")
    print(f"  mosaic {bundle['mosaic_hw'][1]}x{bundle['mosaic_hw'][0]}, black {bundle['black_rggb_dn']}, white {bundle['white_dn']}")
    print(f"  shading: {sh['kind']}" + (f" (degree {sh['degree']}, max relative error {sh['max_relative_error']:.1e})"
                                         if sh["kind"] == "poly" else f" ({sh['note']})"))
    print(f"  defects: {bundle['defects']['count']}, noise ISOs: {[r['iso'] for r in bundle['noise']]}")
    for key in ("learned", "learned_fp16"):
        if key in bundle:
            d = bundle[key]
            extra = f", max |CoreML - torch| {d['max_abs_diff_vs_torch_on_mac']:.1e}" if "max_abs_diff_vs_torch_on_mac" in d else ""
            print(f"  {args.models_out}/{d['model']}: {d['precision']}, tiles {d['tile']} + pad {d['pad']}, "
                  f"{len(d['shapes'])} tile shapes{extra}")


if __name__ == "__main__":
    main()
