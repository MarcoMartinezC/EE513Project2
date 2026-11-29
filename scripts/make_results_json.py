"""Fill results2.json from the course template and the files the scripts wrote.

    python scripts/make_results_json.py                       # defaults below
    python scripts/make_results_json.py --ablation-iso 3200 --denoise-iso 800

Every value is read from a results file; nothing is typed in here except the
fixed descriptions (method names, how agreement is defined). Any measurement
key that cannot be filled is set to null and listed at the end, so no template
placeholder (0.0) survives into the submission. Unknown keys raise.

Choices made here, to state in the report:
* demosaic: the averaged-burst reference at --demosaic-tag (ISO 100), interior
  PSNR; uncertainty = tile-bootstrap std; SSIM has no uncertainty (null).
* ablation: three stages at --ablation-iso; cost = -(variant - full), paired std.
* denoise: --denoise-iso, PSNR/SSIM in the --denoise-domain ("raw": packed
  Bayer, or "display": after the identical downstream pipeline); std over frames.
* noise model values are the ones for --denoise-iso, converted to the
  template's units (DN/e-, e-).
* latency: the learned stage at --latency-size (onnx_report.json); the full
  pipeline from --latency-file (learned denoiser, optimised pipeline).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from isp import cliutil
from isp import config as C
from isp.results import fill_template, pair

ABLATION_STAGES = [  # (variant name in ablation_*.json, template name, template change)
    ("no black level", "black level", "removed"),
    ("no lens shading", "lens shading correction", "removed"),
    ("WB after demosaic", "white balance", "moved after demosaic"),
]


def load(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def lens_model(burst_dir: Path) -> str | None:
    try:
        import exifread
    except ImportError:
        return None
    files = sorted(burst_dir.glob("*.NEF")) + sorted(burst_dir.glob("*.DNG"))
    if not files:
        return None
    with open(files[0], "rb") as fh:
        tags = exifread.process_file(fh, details=False)
    for key in ("EXIF LensModel", "MakerNote LensModel", "Image LensModel"):
        if key in tags:
            return str(tags[key]).strip()
    return None


def main():
    ap = cliutil.parser(__doc__)
    ap.add_argument("--template", default="results2.template.json")
    ap.add_argument("--out", default="results2.json")
    ap.add_argument("--project1-url", default=None, help="URL of the Project 1 repository")
    ap.add_argument("--demosaic-tag", default="iso100")
    ap.add_argument("--ablation-iso", type=int, default=800)
    ap.add_argument("--denoise-iso", type=int, default=3200)
    ap.add_argument("--denoise-domain", choices=["raw", "display"], default="raw")
    ap.add_argument("--learned-label", default="all", help="model label used in eval_denoisers.py")
    ap.add_argument("--run", default="runs/dncnn_all_30k", help="training run of the reported model")
    ap.add_argument("--latency-size", type=int, default=2048, help="sensor px of the square latency test")
    ap.add_argument("--latency-file", default="latency_DSC_2223_learned_optimised.json")
    ap.add_argument("--detector-file", default="detector.json")
    ap.add_argument("--gpu-device", default="Apple Silicon (onnxruntime CoreMLExecutionProvider)")
    args = ap.parse_args()
    cfg, _ = cliutil.load(args)
    res = cliutil.results(cfg)
    run = Path(args.run)
    span = C.white_level(cfg) - float(np.mean(C.black_rggb(cfg)))
    u: dict = {}

    # --- identity -------------------------------------------------------------------------------
    u["camera"] = lens_model(C.resolve(cfg, cfg["paths"]["bursts"]) / f"iso{args.denoise_iso}")
    u["project1_repository_url"] = args.project1_url

    # --- demosaic -------------------------------------------------------------------------------
    dm = load(res / f"demosaic_{args.demosaic_tag}.json")
    ref = load(res / f"reference_{args.demosaic_tag}.json")
    if dm:
        r = dm["results"]["averaged burst"]
        u["demosaic_reference"] = ("2x2-block quarter-resolution image of the averaged burst (all frames aligned "
                                   "to frame 0, defect-corrected, white-balanced), re-mosaicked; interior PSNR, peak 1.0")
        u["demosaic_reference_frames_averaged"] = ref["frames"] if ref else None
        u["n_demosaic_test_images"] = 1
        u["demosaic_psnr_bilinear_db"] = pair(*r["bilinear"]["psnr_interior_db"])
        u["demosaic_psnr_mhc_db"] = pair(*r["mhc"]["psnr_interior_db"])
        u["demosaic_ssim_bilinear"] = pair(r["bilinear"]["ssim_interior"], None)
        u["demosaic_ssim_mhc"] = pair(r["mhc"]["ssim_interior"], None)

    # --- ablation -------------------------------------------------------------------------------
    ab = load(res / f"ablation_iso{args.ablation_iso}.json")
    if ab:
        for i, (variant, name, change) in enumerate(ABLATION_STAGES, 1):
            d = ab["variants"][variant]["delta_vs_full_db"]
            if not isinstance(d, list):
                raise SystemExit("ablation JSON has no paired uncertainty: re-run the updated ablation.py")
            u[f"ablation_stage_{i}_name"] = f"{name} (ISO {args.ablation_iso})"
            u[f"ablation_stage_{i}_change"] = change
            u[f"ablation_stage_{i}_psnr_cost_db"] = pair(-d[0], d[1])

    # --- denoise --------------------------------------------------------------------------------
    dn = load(res / f"denoise_iso{args.denoise_iso}.json")
    rf = load(res / f"reference_iso{args.denoise_iso}.json")
    if dn:
        s = dn["summary"]
        k = "raw" if args.denoise_domain == "raw" else "rgb"
        n_ref = rf["noise_normalised"]["n_in_reference"] if rf else None
        u["denoise_reference"] = (f"leave-one-out mean of the other {n_ref} frames of a static-scene burst, aligned to "
                                  f"the test frame (never resampled), defect-corrected; "
                                  + ("packed Bayer, normalised, peak 1.0" if k == "raw" else
                                     "both taken through the same downstream pipeline to display sRGB, peak 1.0"))
        u["denoise_ground_truth_frames_averaged"] = n_ref
        if rf:
            ch = [v["sigma_reference"] for v in rf["noise_normalised"]["channels"].values()]
            u["denoise_reference_residual_noise_dn"] = pair(np.mean(ch) * span, (max(ch) - min(ch)) / 2 * span)
        u["denoise_test_iso"] = args.denoise_iso
        u["n_denoise_test_pairs"] = len(dn["frames_scored"])
        u["denoise_psnr_noisy_db"] = pair(*s["noisy"][f"{k}_psnr"])
        u["denoise_classical_method"] = (f"guided filter (He et al. 2013), each Bayer plane its own guide, after a "
                                         f"generalised Anscombe transform from the noise model; r = 2, eps_scale = "
                                         f"{dn['guided_eps_scale']} tuned on frame {dn['guided_tuning_frame']} "
                                         f"(not scored)")
        u["denoise_psnr_classical_db"] = pair(*s["guided"][f"{k}_psnr"])
        u["denoise_ssim_classical"] = pair(*s["guided"][f"{k}_ssim"])
        u["denoise_psnr_learned_db"] = pair(*s[args.learned_label][f"{k}_psnr"])
        u["denoise_ssim_learned"] = pair(*s[args.learned_label][f"{k}_ssim"])
        lp_c, lp_l = s["guided"].get("rgb_lpips"), s[args.learned_label].get("rgb_lpips")
        u["perceptual_metric_name"] = "LPIPS (AlexNet, torchmetrics), display sRGB" if lp_c else None
        u["perceptual_classical"] = pair(*lp_c) if lp_c else None
        u["perceptual_learned"] = pair(*lp_l) if lp_l else None

    # --- model ----------------------------------------------------------------------------------
    meta = load(run / "train_meta.json")
    if meta:
        mc = meta["model_config"]
        u["learned_model_architecture"] = (f"DnCNN-style residual CNN, {mc['depth']} 3x3 conv layers, "
                                           f"{mc['width']} channels, ReLU; input packed RGGB + per-pixel "
                                           f"noise-std map ({2 * mc['in_ch']} channels)")
        u["learned_model_parameters"] = meta["parameters"]
        u["training_pairs_source"] = (f"synthetic: Poisson-Gaussian noise from the measured noise model (flat and "
                                      f"dark pairs) added to {meta['n_clean_images']} ISO 100 frames of other scenes, "
                                      f"2x2-binned; fresh noise per patch")
        u["n_training_pairs"] = meta["pairs_seen"]
        u["training_noise_levels_iso"] = meta.get("isos")
        u["training_loss"] = "MSE (L2)"
    entry = cfg["noise"]["iso"].get(args.denoise_iso)
    if entry:
        K, Ku = entry["gain_e_per_dn"]
        r, ru = entry["read_noise_dn"]
        u["conversion_gain_used_dn_per_e"] = pair(1 / K, Ku / K**2)
        u["read_noise_used_e"] = pair(r * K, float(np.hypot(ru * K, r * Ku)))

    # --- latency --------------------------------------------------------------------------------
    onnx = load(run / "onnx_report.json") or load(res / "onnx_report.json")
    if onnx:
        u["export_format"] = "ONNX (opset 18), onnxruntime"
        u["latency_image_size_px"] = [args.latency_size, args.latency_size]
        cpu = [r for r in onnx["latency_cpu"] if r["sensor_hw"] == [args.latency_size] * 2]
        gpu = [r for r in onnx.get("latency_accelerated", []) if r["sensor_hw"] == [args.latency_size] * 2]
        u["latency_learned_stage_cpu_ms"] = pair(cpu[0]["mean_ms"], cpu[0]["std_ms"]) if cpu else None
        u["latency_learned_stage_gpu_ms"] = pair(gpu[0]["mean_ms"], gpu[0]["std_ms"]) if gpu else None
        u["gpu_device"] = args.gpu_device if gpu else None
    lat = load(res / args.latency_file)
    if lat:
        tot, tot_s = lat["total_ms"]
        u["latency_full_pipeline_ms"] = pair(tot, tot_s)
        name, (m, sd) = max(lat["stages_ms"].items(), key=lambda kv: kv[1][0])
        frac = m / tot
        u["slowest_stage_name"] = f"{name} ({lat['denoiser']} denoiser pipeline, full {lat['sensor_hw'][1]}x" \
                                  f"{lat['sensor_hw'][0]} frame)"
        u["slowest_stage_fraction"] = pair(frac, frac * float(np.hypot(sd / m, tot_s / tot)))

    # --- detector -------------------------------------------------------------------------------
    det = load(res / args.detector_file)
    if det:
        ps = det["per_scene"]
        a = det["aggregate"]
        u["detector_model"] = f"torchvision {det['detector']} (COCO weights)"
        u["detector_confidence_threshold"] = det["threshold"]
        u["n_detector_scenes"] = det["n_scenes"]
        u["detections_phone_isp"] = int(sum(s["camera_jpeg"]["count"] for s in ps.values()))
        u["detections_my_isp"] = int(sum(s["ours"]["count"] for s in ps.values()))
        u["detections_raw_minimal"] = int(sum(s["minimal"]["count"] for s in ps.values()))
        for key, name in (("phone_isp", "camera_jpeg"), ("my_isp", "ours"), ("raw_minimal", "minimal")):
            c = a[name]["mean_confidence"]
            u[f"detector_mean_confidence_{key}"] = pair(*c) if c else None
        u["detector_agreement_my_isp_vs_phone"] = pair(*a["ours"]["f1_vs_reference"])
        u["detector_agreement_raw_minimal_vs_phone"] = pair(*a["minimal"]["f1_vs_reference"])
        u["detector_agreement_definition"] = (f"F1 of greedy one-to-one matching against the camera JPEG's "
                                              f"detections (highest score first), same COCO class and IoU >= "
                                              f"{det['iou']}, both at confidence >= {det['threshold']}; boxes in "
                                              f"normalised image coordinates; mean ± std over scenes "
                                              f"(white balance: {det.get('white_balance', 'config')})")

    # --- null everything not measured, then write ------------------------------------------------
    template = json.loads(Path(args.template).read_text())
    missing = [k for k in template if not k.startswith("_") and (k not in u or u[k] is None)]
    for k in missing:
        u[k] = None
    fill_template(args.template, args.out, u)
    print(f"wrote {args.out}: {sum(v is not None for v in u.values())} entries filled")
    if missing:
        print("left null (not measured or file missing):\n  " + "\n  ".join(missing))


if __name__ == "__main__":
    main()