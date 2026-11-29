# ISP from raw on iPhone

The app runs the classical pipeline (`src/isp/pipeline.py`, `DEFAULT_STEPS`) on a Nikon Z 50 capture, on the phone's GPU. It can also run the learned denoiser through Core ML. It uses the same calibration (`config/camera.yaml` and `data/derived/calib.npz`) and the same stage parameters as the Python pipeline. It checks itself against the Python pipeline on the same file, after every stage.

| Python stage(s) | App | Where |
| --- | --- | --- |
| to_unit + black_level | `normalize_mosaic` | Metal |
| defects | `correct_defects` (sparse, same border rule) | Metal |
| denoise: guided | `gat_pack`, `box_v_stats`, `box_h`, `guided_ab`, `box_v`, `box_h`, `guided_out` | Metal |
| denoise: learned | DnCNN via Core ML, 512-pixel tiles + real-context padding | Core ML |
| lsc + wb + clip_highlights | `lsc_wb_clip` (shading rebuilt from the fitted polynomial) | Metal |
| demosaic | `demosaic_mhc` / `demosaic_bilinear` (mirror border) | Metal |
| ccm + tone | `ccm_tone` (the same 2^18-entry sRGB table) | Metal |
| sharpen | `luma`, `gauss_v`, `gauss_h`, `sharpen_apply` | Metal |

`tests/test_ios_port.py` emulates every kernel in numpy and compares it with the Python stage. It reads the demosaic taps directly from `Shaders.metal`. It also runs the whole app (emulated from the exported bundle files alone) against a Python reference on the synthetic camera. Largest differences: 0 through denoising, 1.2e-7 after demosaicing, 1.5e-5 after sharpening (from one sRGB table step).

## 1. Convert NEF to DNG (on the Mac)

Use Adobe DNG Converter. In Preferences, set **Compatibility** to *Custom*, **Linear (demosaiced)** off and **Uncompressed** on. Also set **JPEG preview** to *None* and turn **Embed original raw file** off. The app reads uncompressed CFA data only; it tells you if a file is compressed.

Then check that the DNG holds exactly the NEF's data:

```bash
../.venv/bin/python scripts/check_dng.py data/detail/DSC_2223.NEF data/ios/DSC_2223.dng
```

It must print `IDENTICAL`, meaning the same size, the same CFA phase and the same DN at every site. If it doesn't, the app wouldn't be processing your capture.

## 2. Export the calibration and the model

```bash
../.venv/bin/python -m pip install coremltools        # or: uv pip install --python ../.venv/bin/python coremltools
../.venv/bin/python scripts/export_ios_bundle.py --model runs/dncnn_all_30k/model.pt --fp16
```

This writes `ios/ISPRaw/ISPBundle/`:
- `calibration.json`: levels, white balance, colour matrix, noise table, stage parameters and shading coefficients.
- `defects_i32.bin`
- `srgb_lut_f32.bin`

It also writes `ios/ISPRaw/Models/DnCNN.mlpackage` and `DnCNN_fp16.mlpackage`. On a Mac it runs the Core ML model once and prints `max |CoreML - torch|`.

For shading, the export refits 1/gain as the degree-6 polynomial it came from and prints the reconstruction error (6.5e-8 on the synthetic camera). Shipping the polynomial avoids a 70 MB gain map.

## 3. Export Python references for the files you will run

```bash
../.venv/bin/python scripts/export_ios_reference.py data/ios/DSC_2223.dng
../.venv/bin/python scripts/export_ios_reference.py data/ios/DSC_2223.dng --denoise learned --model runs/dncnn_all_30k/model.pt
../.venv/bin/python scripts/export_ios_reference.py data/ios/DSC_2300.dng --wb as-shot      # an outdoor detector scene
```

Each run writes `results/ios/<stem>_<denoise>_<wb>.reference.json` (stage values at 3,656 probe pixels, all border bands included) and a 16-bit `.python.png`. AirDrop the DNGs and the `.reference.json` files to the phone's Files app.

## 4. Xcode project

1. Create a new **iOS App** with SwiftUI as the interface, called `ISPRaw`, with a deployment target of iOS 17. Delete the template's `ContentView.swift` and `ISPRawApp.swift`.
2. Drag in the sources from `ios/ISPRaw/`: `*.swift` and `Shaders.metal`, with target membership on.
3. Drag in `ios/ISPRaw/ISPBundle` and choose **Create folder references**. It must show as a blue folder.
4. Drag in `ios/ISPRaw/Models/DnCNN.mlpackage` (and the fp16 one), with target membership on. Xcode compiles each one to `.mlmodelc`. Don't put them inside the folder reference, or they're copied but not compiled.
5. In Build Settings, set **Metal Compiler – Enable Fast Math** to **No** (`MTL_FAST_MATH = NO`). With fast math on, results drift by more than float rounding and the checks will fail.
6. Under Signing & Capabilities, add **Increased Memory Limit**. The app keeps about 1.3 GB of buffers for a 24 MP frame.
7. Set Edit Scheme → Run → Build Configuration to **Release** before timing anything. Debug Swift loops (PNG export, Core ML tiling) are much slower.

The sources haven't been compiled yet (they were written without Xcode), so expect a few fix-ups on the first build. Compiler errors in a file point to the line to fix.

## 5. On the phone

1. **Open DNG…**, then **Open Python reference…**. Loading the reference sets the options (denoise, WB) to match it.
2. **Run (and verify)** shows the image, the per-stage times and a ✓/✗ table of app vs Python at the probe pixels. Tolerances run from 1e-6 at the mosaic stages to 1e-3 after sharpening. The learned stage on CPU allows 1e-4. If a stage fails, every stage after it fails too, so look at the first ✗.
3. **Benchmark** does one warm-up plus 5 runs and gives mean ± std per stage, with wall time and GPU time. Upload of the mosaic is timed separately, like file decoding in `benchmark_pipeline.py`.
4. **Export** gives `<stem>.ios.png` (16-bit) and `<stem>.ios.json` (times, device, options, verification). Save both to the Mac.

Then compare the full frame:

```bash
../.venv/bin/python scripts/compare_ios_output.py results/ios/DSC_2223_guided_config.python.png ~/Downloads/DSC_2223_guided_config.ios.png
```

This reports PSNR, max |difference| and the share of pixels that differ at 8 bits, and writes a difference heat map.

## What to report

- **Equivalence:** the per-stage check table for one guided and one learned run. Also give the full-frame PSNR from `compare_ios_output.py`. Learned on CPU should match to float32 rounding; on GPU or the Neural Engine (float16) it won't, so give the PSNR between the two.
- **Latency:** per-stage mean ± std on the phone next to the Mac (`benchmark_pipeline.py`). Do this for the guided and the learned pipeline, and for the learned model on CPU, CPU+GPU and All (ANE, fp16 model). Name the phone model and iOS version; both are in the exported JSON.
- **Limits:** uncompressed DNG from the Z 50 only, at the calibration's frame size. The DNG step is a conversion, not processing, and `check_dng.py` shows the data is unchanged. The ANE path trades exactness for speed.
