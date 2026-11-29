"""The iOS port (ios/ISPRaw) must compute what pipeline.py computes.

Swift and Metal cannot run here, so each Metal kernel is emulated in numpy
with the same index rules, border handling and operation order, and compared
with the Python stage. The demosaic taps are parsed out of Shaders.metal, so a
typo in a shader coefficient fails this test.
"""

import re
from pathlib import Path

import numpy as np
import pytest

from isp import ios_export as X
from isp import pipeline as P
from isp.calib import correct_defects
from isp.noise_model import NoiseModel
from isp.rawio import pack_rggb

SHADERS = Path(__file__).resolve().parents[1] / "ios" / "ISPRaw" / "Shaders.metal"


def reflect_half(i, n):
    return np.where(i < 0, -i - 1, np.where(i >= n, 2 * n - 1 - i, i))


def mirror(i, n):
    return np.where(i < 0, -i, np.where(i >= n, 2 * n - 2 - i, i))


def taps(fn: str) -> list[tuple[float, int, int]]:
    src = SHADERS.read_text()
    body = re.search(rf"inline float {fn}\(.*?\{{(.*?)return a;", src, re.S).group(1)
    return [(float(w), int(dy), int(dx)) for w, dy, dx in re.findall(r"a \+= (-?[\d.]+)f \* AT\((-?\d+), (-?\d+)\)", body)]


@pytest.fixture
def mosaic():
    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[0:46, 0:62]
    m = 0.3 + 0.2 * np.sin(xx / 5.0) * np.cos(yy / 7.0) + 0.05 * rng.standard_normal((46, 62))
    m[10:20, 30:40] = 0.95  # bright patch to exercise clipping
    return m.astype(np.float32)


# --------------------------------------------------------------------------- #
def test_normalize_matches_to_unit_and_black_level():
    rng = np.random.default_rng(0)
    dn = rng.integers(900, 16383, (8, 10)).astype(np.float32)
    black = np.array([1008.26, 1008.26, 1008.26, 1008.26])
    ctx = P.Context(white=16383.0, black_rggb=black)
    ref = P.black_level(P.to_unit(dn, ctx), ctx)
    bw = (black.astype(np.float32) / np.float32(16383.0))
    site = (np.arange(8)[:, None] % 2) * 2 + (np.arange(10)[None, :] % 2)
    b = bw[site]
    app = (dn / np.float32(16383.0) - b) / (np.float32(1.0) - b)
    np.testing.assert_array_equal(app, ref)


def test_defects_kernel_matches_sparse_python(mosaic):
    rng = np.random.default_rng(1)
    mask = rng.random(mosaic.shape) < 0.03
    mask[0, 0] = mask[-1, -1] = mask[1, -2] = True
    ref = correct_defects(mosaic, mask)
    out = mosaic.copy()
    H, W = mosaic.shape
    for i in np.flatnonzero(mask):
        y, x = divmod(int(i), W)
        num = den = 0.0
        for dy in (-2, 0, 2):
            for dx in (-2, 0, 2):
                if dy == dx == 0:
                    continue
                yy, xx = y + dy, x + dx
                yy = yy + 2 if yy < 0 else (yy - 2 if yy >= H else yy)
                xx = xx + 2 if xx < 0 else (xx - 2 if xx >= W else xx)
                if not mask[yy, xx]:
                    num += np.float32(out[yy, xx]); den += 1
        if den:
            out[y, x] = np.float32(num / den)
    np.testing.assert_allclose(out, ref, atol=1e-6)


def _box_vh(planes, r):
    """box_v then box_h with half-sample reflect, as the kernels (scipy: axis 0 then axis 1)."""
    h, w = planes.shape[1:]
    iy = np.arange(h)
    ix = np.arange(w)
    v = sum(planes[:, reflect_half(iy + k, h), :] for k in range(-r, r + 1)) / np.float32(2 * r + 1)
    v = v.astype(np.float32)
    o = sum(v[:, :, reflect_half(ix + k, w)] for k in range(-r, r + 1)) / np.float32(2 * r + 1)
    return o.astype(np.float32)


def test_guided_kernels_match_python(mosaic):
    noise = NoiseModel(0.399, 3.351, 1008.26, 16383.0)
    r, eps_scale = 2, 4.0
    ctx = P.Context(white=16383.0, black_rggb=np.full(4, 1008.26), noise=noise)
    ref = P.denoise(mosaic, ctx, method="guided", r=r, eps_scale=eps_scale)

    a = noise.alpha
    af, c1, s2, k = np.float32(a), np.float32(0.375 * a * a), np.float32(noise.sigma ** 2), np.float32(2.0 / a)
    p = pack_rggb(mosaic).transpose(2, 0, 1)  # planar
    t = af * p
    t = t + c1
    t = t + s2
    Y = (k * np.sqrt(np.maximum(t, 0))).astype(np.float32)
    M = _box_vh(np.concatenate([Y, Y * Y]), r)
    mi, mii = M[:4], M[4:]
    var = mii - mi * mi
    A = var / (var + np.float32(eps_scale))
    B = mi - A * mi
    MAB = _box_vh(np.concatenate([A, B]), r)
    o = MAB[:4] * Y + MAB[4:]
    t = af * o
    t = t / np.float32(2.0)
    t = t * t
    t = t - c1
    t = t - s2
    out = (t / af).astype(np.float32)
    app = np.empty_like(mosaic)
    app[0::2, 0::2], app[0::2, 1::2], app[1::2, 0::2], app[1::2, 1::2] = out
    np.testing.assert_allclose(app, ref, atol=2e-6)


def _poly_gain_map(h2, w2, degree=6):
    """A packed gain map made the way calib.shading_gain_from_flat makes it (max / poly)."""
    yy, xx = np.mgrid[0:h2, 0:w2].astype(np.float64)
    u, v = 2 * xx / (w2 - 1) - 1, 2 * yy / (h2 - 1) - 1
    planes = []
    for c, (s0, s1) in enumerate([(0.35, 0.1), (0.3, 0.05), (0.31, 0.06), (0.4, 0.12)]):
        s = 1.0 - s0 * (u**2 + v**2) + s1 * (u**4) * v**2 - 0.02 * u**3 + 0.01 * c * v
        planes.append(s.max() / s)
    return np.stack(planes, axis=-1).astype(np.float32)


def test_shading_refit_reconstructs_the_gain_map():
    gain = _poly_gain_map(23, 31)
    coefs, worst = X.refit_shading(gain, 6)
    assert worst < 1e-5
    g3_app = X.shading_rgb_from_coefs(coefs, 23, 31, 6)
    g3_ref = np.stack([gain[..., 0], np.float32(0.5) * (gain[..., 1] + gain[..., 2]), gain[..., 3]], axis=-1)
    np.testing.assert_allclose(g3_app, g3_ref, rtol=2e-6)


def test_lsc_wb_clip_kernel_matches_python(mosaic):
    from isp.calib import lsc_rgb_full

    gain = _poly_gain_map(23, 31)
    wbg = np.array([2.3091, 1.0, 1.5225])
    ctx = P.Context(white=16383.0, black_rggb=np.full(4, 1008.26), wb_gains=wbg, lsc_rgb=lsc_rgb_full(gain))
    ref = P.clip_highlights(P.wb(P.lsc(mosaic, ctx), ctx), ctx)
    coefs, _ = X.refit_shading(gain, 6)
    g3 = X.shading_rgb_from_coefs(coefs, 23, 31, 6)
    H, W = mosaic.shape
    yy, xx = np.mgrid[0:H, 0:W]
    site = (yy % 2) * 2 + xx % 2
    ch = np.where(site == 0, 0, np.where(site == 3, 2, 1))
    wb_site = np.array([wbg[0], wbg[1], wbg[1], wbg[2]], dtype=np.float32)
    v = mosaic * g3[yy // 2, xx // 2, ch]
    v = v * wb_site[site]
    app = np.minimum(v, np.float32(1.0))
    np.testing.assert_allclose(app, ref, rtol=3e-6, atol=1e-7)


@pytest.mark.parametrize("method", ["mhc", "bilinear"])
def test_demosaic_shader_taps_match_python(mosaic, method):
    ref = P.demosaic(mosaic, None, method=method)
    H, W = mosaic.shape
    yy, xx = np.mgrid[0:H, 0:W]

    def apply(fn):
        acc = np.zeros((H, W), np.float32)
        for w, dy, dx in taps(fn):
            acc += np.float32(w) * mosaic[mirror(yy + dy, H), mirror(xx + dx, W)]
        return acc

    if method == "mhc":
        G, ROW, COL, BR = (apply(f) for f in ("g_at_rb", "rb_at_g_row", "rb_at_g_col", "rb_at_br"))
        PLUS = X_ = H_ = V_ = None
        per_site = {0: (mosaic, G, BR), 1: (ROW, mosaic, COL), 2: (COL, mosaic, ROW), 3: (BR, G, mosaic)}
    else:
        PLUS, X_, H_, V_ = (apply(f) for f in ("avg_plus", "avg_x", "avg_h", "avg_v"))
        per_site = {0: (mosaic, PLUS, X_), 1: (H_, mosaic, V_), 2: (V_, mosaic, H_), 3: (X_, PLUS, mosaic)}
    site = (yy % 2) * 2 + xx % 2
    app = np.zeros((H, W, 3), np.float32)
    for s, chans in per_site.items():
        for c in range(3):
            app[..., c] = np.where(site == s, chans[c], app[..., c])
    np.testing.assert_allclose(app, ref, atol=2e-6)


def test_ccm_tone_kernel_matches_python():
    rng = np.random.default_rng(4)
    rgb = rng.uniform(-0.05, 1.1, (20, 30, 3)).astype(np.float32)
    m = np.array([[1.6485, -0.4997, -0.1902], [-0.1731, 1.7019, -0.5288], [0.0275, -0.5290, 1.4935]])
    ctx = P.Context(white=1.0, black_rggb=np.zeros(4), ccm=m)
    ref = P.tone(P.ccm(rgb, ctx), ctx, curve="srgb", exposure=1.0)
    lut = X.srgb_lut()
    mf = m.astype(np.float32)
    out = np.stack([rgb[..., 0] * mf[i, 0] + rgb[..., 1] * mf[i, 1] + rgb[..., 2] * mf[i, 2] for i in range(3)], axis=-1)
    t = np.clip(out * np.float32(1.0), 0, 1) * np.float32(lut.size - 1) + np.float32(0.5)
    app = lut[t.astype(np.int32)]
    # A matmul may round differently from the explicit sum; at most one table step apart.
    assert np.abs(app - ref).max() < 1e-4
    assert np.mean(app == ref) > 0.99


def test_sharpen_kernels_match_python():
    rng = np.random.default_rng(5)
    rgb = rng.random((24, 36, 3)).astype(np.float32)
    ref = P.sharpen(rgb, None, sigma=1.0, amount=0.5)
    wts = np.array(X.gaussian_weights(1.0), dtype=np.float32)
    rad = len(wts) // 2
    L = rgb[..., 0] * np.float32(0.2126) + rgb[..., 1] * np.float32(0.7152) + rgb[..., 2] * np.float32(0.0722)
    H, W = L.shape
    iy, ix = np.arange(H), np.arange(W)
    t1 = sum(wts[k + rad] * L[reflect_half(iy + k, H), :] for k in range(-rad, rad + 1)).astype(np.float32)
    t2 = sum(wts[k + rad] * t1[:, reflect_half(ix + k, W)] for k in range(-rad, rad + 1)).astype(np.float32)
    app = np.clip(rgb + (np.float32(0.5) * (L - t2))[..., None], 0, 1)
    np.testing.assert_allclose(app, ref, atol=2e-6)


def test_gaussian_weights_match_scipy():
    from scipy.ndimage import correlate1d, gaussian_filter1d

    x = np.zeros(21); x[10] = 1.0
    np.testing.assert_allclose(correlate1d(x, X.gaussian_weights(1.0), mode="reflect"),
                               gaussian_filter1d(x, 1.0, mode="reflect"), atol=1e-15)


def test_probes_cover_borders_and_round_trip():
    pts = X.probe_points(40, 60, n_random=50)
    assert {0, 1, 38, 39} <= set(pts[:, 0]) and {0, 1, 58, 59} <= set(pts[:, 1])
    inter = {"black_level": np.random.default_rng(0).random((40, 60)).astype(np.float32),
             "demosaic": np.random.default_rng(1).random((40, 60, 3)).astype(np.float32)}
    ref = X.reference_probes(inter, pts)
    vals = np.array(ref["stages"]["demosaic"]["values"]).reshape(-1, 3)
    np.testing.assert_array_equal(vals, inter["demosaic"][pts[:, 0], pts[:, 1]])
    assert ref["stages"]["black_level"]["channels"] == 1


def test_stage_params_are_the_pipeline_defaults():
    sp = X.stage_params()
    assert sp["order"] == [n for n, _ in P.DEFAULT_STEPS]
    assert sp["denoise"] == {"r": 2, "eps_scale": 4.0}
    assert sp["demosaic"]["method"] == "mhc" and len(sp["sharpen"]["weights"]) == 9


# --------------------------------------------------------------------------- #
# End to end: the whole app, emulated from the exported bundle files alone,
# against the reference JSON the app is checked with on the phone.
# --------------------------------------------------------------------------- #
APP_TOLERANCE = {"black_level": 1e-6, "defects": 1e-6, "denoise": 5e-5, "clip_highlights": 7e-5,
                 "demosaic": 2.1e-4, "tone": 5e-4, "sharpen": 1e-3}  # as in MetalPipeline.swift


def emulate_app(bundle_dir: Path, dn: np.ndarray, iso: int) -> dict:
    import json

    cal = json.loads((bundle_dir / "calibration.json").read_text())
    H, W = dn.shape
    st = cal["stages"]
    black = np.array(cal["black_rggb_dn"]); white = cal["white_dn"]
    out = {}
    yy, xx = np.mgrid[0:H, 0:W]
    site = (yy % 2) * 2 + xx % 2
    # black_level
    wf = np.float32(white)
    b = (black.astype(np.float32) / wf)[site]
    m = (dn.astype(np.float32) / wf - b) / (np.float32(1.0) - b)
    out["black_level"] = m.copy()
    # defects
    idx = np.fromfile(bundle_dir / cal["defects"]["file"], dtype="<i4") if cal["defects"]["file"] else np.zeros(0, int)
    mask = np.zeros(H * W, bool); mask[idx] = True
    m = correct_defects(m, mask.reshape(H, W))  # kernel equality tested above
    out["defects"] = m.copy()
    # denoise (guided), noise picked as NoiseParams.pick
    tab = {r["iso"]: r for r in cal["noise"]}
    e = tab[iso]
    nm = NoiseModel(e["gain_e_per_dn"], e["read_noise_dn"], float(black.mean()), white)
    ctx = P.Context(white=white, black_rggb=black, noise=nm)
    m = P.denoise(m, ctx, method="guided", r=st["denoise"]["r"], eps_scale=st["denoise"]["eps_scale"])  # kernels tested above
    out["denoise"] = m.copy()
    # lsc + wb + clip from the shipped polynomial
    sh = cal["shading"]
    h2, w2 = sh["packed_hw"]
    g3 = X.shading_rgb_from_coefs(np.array(sh["coefficients"]), h2, w2, sh["degree"])
    ch = np.where(site == 0, 0, np.where(site == 3, 2, 1))
    wbg = cal["wb_gains_rgb"]
    wb_site = np.array([wbg[0], wbg[1], wbg[1], wbg[2]], dtype=np.float32)
    m = np.minimum((m * g3[yy // 2, xx // 2, ch]) * wb_site[site], np.float32(1.0))
    out["clip_highlights"] = m.copy()
    rgb = P.demosaic(m, None, method=st["demosaic"]["method"])
    out["demosaic"] = rgb.copy()
    lut = np.fromfile(bundle_dir / cal["srgb_lut"]["file"], dtype="<f4")
    mf = np.array(cal["ccm"], dtype=np.float32)
    o = np.stack([rgb[..., 0] * mf[i, 0] + rgb[..., 1] * mf[i, 1] + rgb[..., 2] * mf[i, 2] for i in range(3)], axis=-1)
    t = np.clip(o * np.float32(st["tone"]["exposure"]), 0, 1) * np.float32(lut.size - 1) + np.float32(0.5)
    rgb = lut[t.astype(np.int32)]
    out["tone"] = rgb.copy()
    out["sharpen"] = P.sharpen(rgb, None, sigma=st["sharpen"]["sigma"], amount=st["sharpen"]["amount"])
    return out


def test_bundle_end_to_end_on_synthetic_camera(tmp_path):
    import json
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    syn = root / "data" / "synthetic"
    if not (syn / "derived" / "calib.npz").exists() or not (syn / "detail" / "detail.npz").exists():
        pytest.skip("run `make demo` first (needs the synthetic calibration)")
    env = {"PYTHONPATH": str(root / "src"), "PATH": "/usr/bin:/bin"}
    cfg = str(syn / "camera.yaml")
    subprocess.run([sys.executable, "scripts/export_ios_bundle.py", "--config", cfg, "--out", str(tmp_path / "b")],
                   cwd=root, env=env, check=True, capture_output=True)
    subprocess.run([sys.executable, "scripts/export_ios_reference.py", str(syn / "detail" / "detail.npz"), "--config", cfg,
                    "--iso", "1600", "--out", str(tmp_path / "r")], cwd=root, env=env, check=True, capture_output=True)
    ref = json.loads((tmp_path / "r" / "detail_guided_config.reference.json").read_text())
    dn = np.load(syn / "detail" / "detail.npz")["mosaic"]
    app = emulate_app(tmp_path / "b", dn, 1600)
    pts = np.array(ref["points"])
    for name, s in ref["stages"].items():
        vals = np.array(s["values"]).reshape(len(pts), -1)
        a = app[name][pts[:, 0], pts[:, 1]].reshape(len(pts), -1)
        assert np.abs(a - vals).max() <= APP_TOLERANCE[name], name


def test_tile_shapes_are_the_ones_the_python_tiler_uses():
    from isp.learned.infer import tiled

    seen = set()

    def record(x):
        seen.add(x.shape[:2])
        return x

    tiled(record, np.zeros((1864, 2800, 4), np.float32), tile=512, pad=12)
    assert sorted(seen) == X.tile_shapes(1864, 2800, 512, 12)
