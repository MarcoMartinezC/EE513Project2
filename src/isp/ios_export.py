"""Everything the iOS app needs from the Python side, and the reference it is checked against.

The app (ios/ISPRaw) runs the same stages as ``pipeline.DEFAULT_STEPS`` on a
DNG converted from a Z 50 NEF. Its inputs come from here:

* ``build_bundle``: calibration.json (levels, WB, CCM, noise table, stage
  parameters, shading polynomial), defects_i32.bin (flat indices of the
  defect mask) and srgb_lut_f32.bin (the exact table ``srgb_oetf_lut`` uses).
* ``reference_probes``: the Python pipeline's values after each stage at a
  fixed set of pixels (including every border row and column class), plus
  per-stage channel means. The app computes the same numbers and reports the
  difference, so "the app runs my pipeline" is a measured claim.

Shading. The calibration stores the packed gain map, which for
``lsc_method: poly`` is max(s) / s with s a degree-d polynomial. 1 / gain is
then exactly a polynomial, so it is refitted here and shipped as 4 x 28
coefficients instead of a 70 MB map; the reconstruction error is checked and,
if the map was not polynomial (``gauss``), the full map is shipped instead.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import config as C
from . import pipeline as P
from .noise_model import NoiseModel

# Stages the app reports after. The app fuses to_unit + black_level,
# lsc + wb + clip_highlights, and ccm + tone, so it is compared after each fused group.
COMPARED_STAGES = ("black_level", "defects", "denoise", "clip_highlights", "demosaic", "tone", "sharpen")


# --------------------------------------------------------------------------- #
# Shading
# --------------------------------------------------------------------------- #
def _poly_basis(h: int, w: int, degree: int, ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
    """Same monomial order as ``calib.poly_surface``: u^i v^j, i = 0..d, j = 0..d-i."""
    u = 2 * xs / (w - 1) - 1
    v = 2 * ys / (h - 1) - 1
    return np.stack([u**i * v**j for i in range(degree + 1) for j in range(degree + 1 - i)], axis=-1)


def eval_poly_plane(coef: np.ndarray, h: int, w: int, degree: int) -> np.ndarray:
    """Evaluate one plane's polynomial on the full packed grid, row by row (as the app does)."""
    xs = np.arange(w, dtype=np.float64)
    u = 2 * xs / (w - 1) - 1
    out = np.empty((h, w))
    terms = [(i, j) for i in range(degree + 1) for j in range(degree + 1 - i)]
    for y in range(h):
        v = 2 * y / (h - 1) - 1
        # Collapse to a polynomial in u for this row, then Horner.
        cu = np.zeros(degree + 1)
        for k, (i, j) in enumerate(terms):
            cu[i] += coef[k] * v**j
        acc = np.zeros(w)
        for i in range(degree, -1, -1):
            acc = acc * u + cu[i]
        out[y] = acc
    return out


def refit_shading(gain_packed: np.ndarray, degree: int, step: int | None = None):
    """Coefficients (4, n_terms) of 1/gain per plane, and the largest relative gain error."""
    h, w, _ = gain_packed.shape
    step = step or max(1, min(h, w) // 100)
    yy, xx = np.mgrid[0:h:step, 0:w:step]
    B = _poly_basis(h, w, degree, yy.astype(np.float64), xx.astype(np.float64)).reshape(-1, (degree + 1) * (degree + 2) // 2)
    coefs = []
    worst = 0.0
    for c in range(4):
        target = 1.0 / gain_packed[0:h:step, 0:w:step, c].astype(np.float64)
        coef, *_ = np.linalg.lstsq(B, target.ravel(), rcond=None)
        coefs.append(coef)
        rebuilt = 1.0 / eval_poly_plane(coef, h, w, degree)
        worst = max(worst, float(np.max(np.abs(rebuilt / gain_packed[..., c] - 1.0))))
    return np.asarray(coefs), worst


def shading_rgb_from_coefs(coefs: np.ndarray, h: int, w: int, degree: int) -> np.ndarray:
    """(h, w, 3) float32 gains R, mean G, B, built the way the app builds them."""
    g = [(1.0 / eval_poly_plane(coefs[c], h, w, degree)).astype(np.float32) for c in range(4)]
    return np.stack([g[0], np.float32(0.5) * (g[1] + g[2]), g[3]], axis=-1)


# --------------------------------------------------------------------------- #
# Other constants
# --------------------------------------------------------------------------- #
def gaussian_weights(sigma: float, truncate: float = 4.0) -> list[float]:
    """The kernel scipy.ndimage.gaussian_filter uses (same formula as its private helper)."""
    radius = int(truncate * float(sigma) + 0.5)
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    phi = np.exp(-0.5 / (float(sigma) ** 2) * x**2)
    return (phi / phi.sum()).tolist()


def srgb_lut() -> np.ndarray:
    n = 1 << P._SRGB_LUT_BITS
    return P.srgb_oetf(np.linspace(0.0, 1.0, n, dtype=np.float32)).astype(np.float32)


def stage_params(steps=P.DEFAULT_STEPS) -> dict:
    p = {name: dict(params) for name, params in steps}
    dn = p["denoise"]
    if dn.get("guide", "self") != "self":
        raise ValueError("the app implements guide='self' only")
    if p["tone"].get("curve", "srgb") not in ("srgb", "srgb_exact"):
        raise ValueError("the app implements the sRGB tone curve only")
    return {
        "order": [name for name, _ in steps],
        "denoise": {"r": int(dn.get("r", 2)), "eps_scale": float(dn.get("eps_scale", 4.0))},
        "demosaic": {"method": p["demosaic"].get("method", "mhc")},
        "tone": {"exposure": float(p["tone"].get("exposure", 1.0))},
        "sharpen": {"sigma": float(p["sharpen"].get("sigma", 1.0)), "amount": float(p["sharpen"].get("amount", 0.5)),
                    "weights": gaussian_weights(p["sharpen"].get("sigma", 1.0)),
                    "luma": [0.2126, 0.7152, 0.0722]},
    }


def noise_table(cfg: dict) -> list[dict]:
    rows = []
    for iso, e in sorted((int(k), v) for k, v in (cfg.get("noise", {}).get("iso") or {}).items()):
        if e["gain_e_per_dn"][0] is None or e["read_noise_dn"][0] is None:
            continue
        rows.append({"iso": iso, "gain_e_per_dn": float(e["gain_e_per_dn"][0]),
                     "read_noise_dn": float(e["read_noise_dn"][0])})
    return rows


# --------------------------------------------------------------------------- #
# Bundle
# --------------------------------------------------------------------------- #
def build_bundle(cfg: dict, calib, out_dir, shading_tol: float = 1e-5) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    black = C.black_rggb(cfg)
    white = C.white_level(cfg)
    if black is None or white is None:
        raise C.MissingCalibration("raw.black_level_dn / white_level_dn must be set")
    if calib is None or calib.lsc_gain_packed is None:
        raise C.MissingCalibration("no shading map: run scripts/calibrate.py first")

    gain = calib.lsc_gain_packed
    h2, w2, _ = gain.shape
    degree = int(cfg.get("calibration", {}).get("lsc_degree", 6))
    coefs, worst = refit_shading(gain, degree)
    if worst <= shading_tol:
        shading = {"kind": "poly", "degree": degree, "packed_hw": [h2, w2], "coefficients": coefs.tolist(),
                   "max_relative_error": worst}
    else:
        g3 = np.stack([gain[..., 0], np.float32(0.5) * (gain[..., 1] + gain[..., 2]), gain[..., 3]], axis=-1)
        g3.astype("<f4").tofile(out / "shading_rgb_f32.bin")
        shading = {"kind": "map", "packed_hw": [h2, w2], "file": "shading_rgb_f32.bin",
                   "note": f"not a polynomial (refit error {worst:.2e}); full map shipped"}

    n_defects = 0
    if calib.defect_mask is not None:
        if calib.defect_mask.shape != (2 * h2, 2 * w2):
            raise ValueError("defect mask and shading map disagree in shape")
        idx = np.flatnonzero(calib.defect_mask).astype("<i4")
        idx.tofile(out / "defects_i32.bin")
        n_defects = int(idx.size)

    srgb_lut().astype("<f4").tofile(out / "srgb_lut_f32.bin")

    bundle = {
        "format": 1,
        "camera": {k: cfg.get("camera", {}).get(k) for k in ("make", "model", "lens", "focal_length_mm", "aperture_f")},
        "mosaic_hw": [2 * h2, 2 * w2],
        "black_rggb_dn": [float(b) for b in black],
        "white_dn": float(white),
        "wb_gains_rgb": C.wb_gains(cfg).tolist(),
        "ccm": C.ccm(cfg).tolist(),
        "noise": noise_table(cfg),
        "stages": stage_params(),
        "shading": shading,
        "defects": {"file": "defects_i32.bin" if n_defects else None, "count": n_defects},
        "srgb_lut": {"file": "srgb_lut_f32.bin", "bits": P._SRGB_LUT_BITS},
    }
    (out / "calibration.json").write_text(json.dumps(bundle, indent=1))
    return bundle


# --------------------------------------------------------------------------- #
# Reference probes
# --------------------------------------------------------------------------- #
def probe_points(h: int, w: int, n_random: int = 3000, seed: int = 513) -> np.ndarray:
    """(N, 2) int (y, x): random interior points plus all four border bands, both Bayer phases."""
    rng = np.random.default_rng(seed)
    pts = [np.stack([rng.integers(0, h, n_random), rng.integers(0, w, n_random)], axis=1)]
    for y in (0, 1, 2, 3, h - 4, h - 3, h - 2, h - 1):
        pts.append(np.stack([np.full(40, y), rng.integers(0, w, 40)], axis=1))
    for x in (0, 1, 2, 3, w - 4, w - 3, w - 2, w - 1):
        pts.append(np.stack([rng.integers(0, h, 40), np.full(40, x)], axis=1))
    for y in (0, 1, h - 2, h - 1):
        for x in (0, 1, w - 2, w - 1):
            pts.append(np.array([[y, x]]))
    return np.concatenate(pts).astype(np.int64)


def reference_probes(intermediates: dict, points: np.ndarray) -> dict:
    ys, xs = points[:, 0], points[:, 1]
    stages = {}
    for name in COMPARED_STAGES:
        if name not in intermediates:
            continue
        a = intermediates[name]
        vals = a[ys, xs]
        mean = (a.reshape(-1, a.shape[-1]).mean(axis=0, dtype=np.float64) if a.ndim == 3
                else np.array([a.mean(dtype=np.float64)]))
        stages[name] = {"values": np.asarray(vals, dtype=np.float64).ravel().tolist(), "channels": 3 if a.ndim == 3 else 1,
                        "mean": mean.tolist()}
    return {"points": points.tolist(), "stages": stages}


def tile_shapes(h2: int, w2: int, tile: int, pad: int) -> list[tuple[int, int]]:
    """Every (height, width) a tile takes in learned.infer.tiled for a packed h2 x w2 frame."""
    def sides(n):
        return sorted({min(n, t + min(tile, n - t) + pad) - max(0, t - pad) for t in range(0, n, tile)})
    return [(h, w) for h in sides(h2) for w in sides(w2)]


def noise_for(cfg: dict, iso: int, black_rggb, white: float) -> NoiseModel:
    return NoiseModel.from_config(cfg, iso, float(np.mean(black_rggb)), white)
