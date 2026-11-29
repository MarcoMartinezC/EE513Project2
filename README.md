# An image signal processor from raw

EE513 Project 2 · Marco Martinez Corral · camera: Nikon Z 50 + NIKKOR Z DX 16-50 mm (same body and lens as Project 1)

## Problem

Build the pipeline that turns a raw sensor mosaic into a displayable image,
using only calibration I measured myself (Project 1's methods, recaptured for
this project: levels, noise model per ISO, shading, white balance, colour matrix). Then measure three things:
what each stage contributes, whether a small learned denoiser trained on my
own sensor's noise model beats a classical one on real noise, and whether any
of it helps an object detector.

## Method

```
raw DN ─► black level ─► defects ─► denoise ─► lens shading ─► white balance ─► clip
       ─► demosaic (bilinear | MHC) ─► colour matrix ─► tone curve ─► unsharp mask ─► sRGB
```

| Stage | Where | Notes |
|---|---|---|
| Black level, saturation | `pipeline.black_level`, `clip_highlights` | per Bayer site; highlights clipped after WB so they stay neutral |
| Defective pixels | `calib.hot_pixels_from_darks`, `stuck_pixels_from_flat` | found from dark frames and the flat; idempotent correction |
| Lens shading | `calib.shading_gain_from_flat` | per channel (R, G1, G2, B), degree-6 polynomial fit |
| White balance | `pipeline.wb` | before demosaicing (see `tests/test_stages.py::test_wb_order_matters_for_mhc`) |
| Demosaicing | `demosaic.bilinear`, `demosaic.mhc` | from scratch; Bayer-phase-preserving borders |
| Classical denoiser | `denoise_classical.denoise_packed` | guided filter on packed Bayer after a variance-stabilising transform |
| Learned denoiser | `learned/` | DnCNN-style, packed Bayer + noise-level map, trained on synthetic Poisson-Gaussian noise |
| Colour, tone, sharpening | `pipeline.ccm`, `tone`, `sharpen` | colour matrix measured under natural light; sRGB curve; unsharp mask on luminance |

Ground truth (`groundtruth.py`):

- **Denoising**: frame *k* of a burst (never resampled) against the mean of
  the other frames aligned to *k* (leave-one-out). Repeating over frames gives
  the uncertainty.
- **Demosaicing**: 2×2 blocks of the averaged burst → R, mean G, B → re-mosaic
  → demosaic → compare.
- **Registration**: plain upsampled cross-correlation on a full-resolution
  [1 2 1] luminance proxy of each mosaic, with defects corrected first. Three
  more obvious choices were biased against known shifts (see
  `groundtruth.estimate_shift`, `registration_proxy`, and `docs/decisions_log.md`).

## Results

Every number: what it is measured against, and ± what.

| Measurement | Value | Against | Uncertainty from |
|---|---|---|---|
| Noise left in the leave-one-out reference, ISO 800 / 3200 | measured / predicted std of (noisy − reference) = 1.00 / 1.00 | noise model (flat pairs + darks) | — |
| Gain from the burst vs from flat pairs, ISO 800 / 3200 | 0.401 vs 0.399 / 0.101 vs 0.1004 e⁻/DN | Project 1 method, new flats | fit std |
| MHC − bilinear, averaged ISO 100 burst | +0.09 dB (62.05 ± 0.21 vs 61.96 ± 0.25 dB) | 2×2 ground truth | tile bootstrap |
| MHC − bilinear, single frame / detail scene | −0.87 / −0.82 dB | 2×2 ground truth | tile bootstrap |
| Cost of skipping black level, ISO 100 / 800 / 3200 | 34.30 ± 0.30 / 29.43 ± 0.06 / 25.00 ± 0.07 dB | correct pipeline | std over 8 frames (paired) |
| Cost of skipping lens shading, ISO 100 / 800 / 3200 | 22.57 ± 0.21 / 17.20 ± 0.06 / 12.79 ± 0.08 dB | correct pipeline | std over 8 frames (paired) |
| Learned − guided filter, display PSNR, ISO 100 / 800 / 3200 | +0.92 ± 0.10 / +1.76 ± 0.03 / +1.24 ± 0.04 dB | leave-one-out burst mean | std over frames (paired) |
| ISO 3200-only model − all-ISO model, ISO 100 / 800 / 3200 | −3.06 ± 0.37 / −0.66 ± 0.04 / +0.06 ± 0.01 dB | leave-one-out burst mean | std over frames (paired) |
| ONNX denoiser, 512² / 2048² sensor px, CPU | 16.3 ± 1.8 / 246.9 ± 35.4 ms | — | std over runs |
| ONNX denoiser, 2048², Core ML (Apple Silicon) | 145.9 ± 24.8 ms | — | std over runs |
| Full pipeline, one 20.9 MP frame, Mac (Python), guided / learned | 1308 ± 23 / 3625 ± 74 ms | — | std over 5 runs |
| Full pipeline on device, guided: iPhone 17 Pro Max / iPad Pro M2 | 84.4 ± 1.4 / 58.8 ± 0.3 ms | — | std over 5 runs |
| Full pipeline on device, learned on GPU: iPhone / iPad | 449 ± 2 / 421 ± 1 ms | — | std over 5 runs |
| Full pipeline on device, learned on Neural Engine (float16): iPhone / iPad | 247 ± 11 / 249 ± 4 ms | — | std over 5 runs |
| App output vs Python, guided / learned float32 / learned float16 | 106.2 / 118.4 / 69–70 dB PSNR | Python pipeline, same DNG | full frame, both devices |
| Detector F1, ours vs camera JPEG (14 scenes) | 0.87 pooled (daylight COCO objects 0.91, indoor lamp 0.71); per-scene mean 0.88 ± 0.17 | camera JPEG | std over scenes |

Ablation table: `results/ablation_iso*.md`. Denoiser table: `results/denoise_iso*.md`.
Detector table: `results/detector.md`. Filled course template: `results2.json`.

### On-device version (iOS)

`ios/` holds a SwiftUI app that runs the same pipeline on a Z 50 DNG: Metal kernels for every
classical stage, the DnCNN through Core ML. It checks itself against the Python pipeline after every stage
at 3,656 probe pixels (`scripts/export_ios_reference.py`); `scripts/compare_ios_output.py` compares the full
frame. The NEF → DNG conversion is verified bit-exact with `scripts/check_dng.py`. Setup: `ios/README.md`.
Kernel logic is tested in numpy against the Python stages in `tests/test_ios_port.py`.

## Reproduce

```bash
uv sync --group learning --group dev     # PyTorch, onnxruntime, torchmetrics, pytest
make test                                # unit tests, no data needed
make demo                                # whole chain on a simulated camera, no data needed (~15 min CPU)
make reproduce                           # whole chain on the real captures (see data/README.md)
```

Individual steps (each script has `--help`):

```bash
python scripts/calibrate.py                                   # defect map + shading gains
python scripts/build_reference.py --burst data/burst/iso3200  # align, residual noise, noise fit
python scripts/score_demosaic.py --reference data/derived/burst_iso100.npz
python scripts/ablation.py --reference data/derived/burst_iso3200.npz
python scripts/build_clean_pool.py data/pool/*.NEF --exclude-burst data/burst
python scripts/train_denoiser.py --isos 100 800 3200 --out runs/dncnn_all
python scripts/eval_denoisers.py --reference data/derived/burst_iso3200.npz --model all=runs/dncnn_all/model.pt --lpips
python scripts/export_onnx.py runs/dncnn_all/model.pt --sizes 256 512 1024
python scripts/benchmark_pipeline.py data/detail/DSC_xxxx.NEF
python scripts/detect_compare.py --scenes data/detector
python scripts/run_pipeline.py data/detail/DSC_xxxx.NEF --save-stages results/stages/
python scripts/make_results_json.py --project1-url <url> --latency-file latency_DSC_2223_dng_learned_mac.json
```

iOS (see `ios/README.md`):

```bash
python scripts/check_dng.py data/detail/DSC_2223.NEF data/ios/DSC_2223.dng     # DNG holds the NEF's exact data
python scripts/export_ios_bundle.py --model runs/dncnn_all_30k/model.pt --fp16 \
  --out ios/ISPRawApp/ISPRawApp/ISPBundle --models-out ios/ISPRawApp/ISPRawApp/Models
python scripts/export_ios_reference.py data/ios/DSC_2223.dng                   # per-stage reference for the app
python scripts/compare_ios_output.py results/ios/DSC_2223_guided_config.python.png <app export>.ios.png
```

## Layout

```
config/camera.yaml   Project 1 constants as [value, uncertainty]
src/isp/             the pipeline (rawio, demosaic, calib, pipeline, groundtruth, noise_model, metrics, ...)
src/isp/learned/     model, synthetic pairs, training, tiled inference, ONNX export
scripts/             one script per deliverable; outputs JSON + figures in results/
tests/               pytest; includes an end-to-end check against the simulated camera
docs/decisions_log.md  running log for the decisions-and-verification statement
data/README.md       where the captures go and how they were taken
ios/                 iPhone/iPad app: Metal pipeline + Core ML denoiser, self-check against Python
results2.json        the course template, filled from results/
```

## Tests

`make test` runs unit tests for the core functions, including:
a flat colour demosaics back exactly (both methods, including borders);
measured Bayer sites come back unchanged; defect correction is idempotent;
shading correction flattens its own flat; known sub-pixel shifts are recovered
to 0.05 px; the noise model's sampled variance matches its formula; the GAT
gives unit variance; a short training run beats its noisy input (guards
against dead-ReLU collapse); tiled inference equals whole-image inference;
ONNX matches PyTorch to float32 rounding; burst registration survives detail
that aliases in the Bayer planes; and the full pipeline recovers a simulated
camera's scene and constants. With the course's `make_figures.py`
on the path, the demosaicers are also checked against it. `tests/test_ios_port.py`
emulates every iOS Metal kernel in numpy (filter taps read from the shader source)
and checks it against the Python stage.
