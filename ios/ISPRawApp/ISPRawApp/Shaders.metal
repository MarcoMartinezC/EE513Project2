// Metal versions of the stages in src/isp/pipeline.py (DEFAULT_STEPS).
//
// Each kernel follows the Python arithmetic step by step, in float32 and in
// the same order, so the app can be compared with the Python pipeline to
// float rounding (tests/test_ios_port.py emulates these index rules in numpy).
// Build with "Enable Fast Math" = No (MTL_FAST_MATH = NO), or fused and
// reordered arithmetic will move the results by more than rounding.
//
// Layouts:
//   mosaic  float[H * W], RGGB with red at (0, 0)
//   packed  float[plane][h2 * w2] planar, planes R, G1, G2, B (h2 = H/2, w2 = W/2)
//   rgb     float[H * W * 3] interleaved

#include <metal_stdlib>
using namespace metal;

struct Dims { uint W; uint H; uint w2; uint h2; };
struct GATParams { float a; float c1; float s2; float k; };      // k = 2/a, c1 = 0.375 a^2
struct BoxParams { uint w; uint h; uint nplanes; int r; };
struct GuidedParams { float eps; uint n; uint pad0; uint pad1; };  // n = h2 * w2
struct ToneParams {
    float m0, m1, m2, m3, m4, m5, m6, m7, m8;  // CCM, row-major (rows produce sRGB R, G, B)
    float exposure;
    uint lutSize;
    uint pad0;
};
struct SharpenParams { float amount; float l0; float l1; float l2; int radius; uint w; uint h; uint pad0; };

inline uint site(uint y, uint x) { return ((y & 1u) << 1) | (x & 1u); }

// scipy "reflect" (half-sample): d c b a | a b c d
inline int reflect_half(int i, int n) { return i < 0 ? -i - 1 : (i >= n ? 2 * n - 1 - i : i); }
// numpy "reflect" == scipy "mirror" (whole-sample): d c b | a b c d. Keeps the Bayer phase.
inline int mirror(int i, int n) { return i < 0 ? -i : (i >= n ? 2 * n - 2 - i : i); }

// --------------------------------------------------------------------------
// to_unit + black_level:  x = DN / white;  (x - b) / (1 - b),  b = black / white per site
// --------------------------------------------------------------------------
kernel void normalize_mosaic(device const ushort* raw [[buffer(0)]],
                             device float* mos [[buffer(1)]],
                             constant Dims& d [[buffer(2)]],
                             constant float4& bOverW [[buffer(3)]],
                             constant float& white [[buffer(4)]],
                             uint2 g [[thread_position_in_grid]]) {
    if (g.x >= d.W || g.y >= d.H) return;
    uint i = g.y * d.W + g.x;
    float b = bOverW[site(g.y, g.x)];
    float x = float(raw[i]) / white;
    mos[i] = (x - b) / (1.0f - b);
}

// --------------------------------------------------------------------------
// defects: mean of the unmasked same-colour neighbours two sites away,
// out-of-range neighbours reflected back as calib.correct_defects does.
// One thread per defective site; in place is safe (masked values are never read).
// --------------------------------------------------------------------------
kernel void correct_defects(device float* mos [[buffer(0)]],
                            device const uchar* mask [[buffer(1)]],
                            device const int* idx [[buffer(2)]],
                            constant Dims& d [[buffer(3)]],
                            constant uint& count [[buffer(4)]],
                            uint t [[thread_position_in_grid]]) {
    if (t >= count) return;
    int W = int(d.W), H = int(d.H);
    int i = idx[t];
    int y = i / W, x = i - (i / W) * W;
    float num = 0.0f, den = 0.0f;
    for (int dy = -2; dy <= 2; dy += 2) {
        for (int dx = -2; dx <= 2; dx += 2) {
            if (dy == 0 && dx == 0) continue;
            int yy = y + dy, xx = x + dx;
            yy = yy < 0 ? yy + 2 : (yy >= H ? yy - 2 : yy);
            xx = xx < 0 ? xx + 2 : (xx >= W ? xx - 2 : xx);
            int j = yy * W + xx;
            if (mask[j] == 0) { num += mos[j]; den += 1.0f; }
        }
    }
    if (den > 0.0f) mos[i] = num / den;
}

// --------------------------------------------------------------------------
// denoise (guided filter, guide = self, after the generalised Anscombe transform)
// --------------------------------------------------------------------------
kernel void gat_pack(device const float* mos [[buffer(0)]],
                     device float* Y [[buffer(1)]],
                     constant Dims& d [[buffer(2)]],
                     constant GATParams& p [[buffer(3)]],
                     uint2 g [[thread_position_in_grid]]) {
    if (g.x >= d.w2 || g.y >= d.h2) return;
    uint n = d.w2 * d.h2, q = g.y * d.w2 + g.x;
    for (uint c = 0; c < 4; ++c) {
        float v = mos[(2 * g.y + (c >> 1)) * d.W + 2 * g.x + (c & 1u)];
        float t = p.a * v;
        t = t + p.c1;
        t = t + p.s2;
        Y[c * n + q] = p.k * sqrt(max(t, 0.0f));
    }
}

// Vertical box mean of Y (planes 0-3) and of Y*Y (written to planes 4-7).
// scipy.ndimage.uniform_filter filters axis 0 first, then axis 1.
kernel void box_v_stats(device const float* Y [[buffer(0)]],
                        device float* out [[buffer(1)]],
                        constant BoxParams& p [[buffer(2)]],
                        uint3 g [[thread_position_in_grid]]) {
    if (g.x >= p.w || g.y >= p.h || g.z >= 4) return;
    uint n = p.w * p.h;
    device const float* src = Y + g.z * n;
    float s = 0.0f, s2 = 0.0f;
    for (int k = -p.r; k <= p.r; ++k) {
        float v = src[uint(reflect_half(int(g.y) + k, int(p.h))) * p.w + g.x];
        s += v;
        s2 += v * v;
    }
    float size = float(2 * p.r + 1);
    out[g.z * n + g.y * p.w + g.x] = s / size;
    out[(g.z + 4) * n + g.y * p.w + g.x] = s2 / size;
}

kernel void box_v(device const float* in [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  constant BoxParams& p [[buffer(2)]],
                  uint3 g [[thread_position_in_grid]]) {
    if (g.x >= p.w || g.y >= p.h || g.z >= p.nplanes) return;
    uint n = p.w * p.h;
    device const float* src = in + g.z * n;
    float s = 0.0f;
    for (int k = -p.r; k <= p.r; ++k) s += src[uint(reflect_half(int(g.y) + k, int(p.h))) * p.w + g.x];
    out[g.z * n + g.y * p.w + g.x] = s / float(2 * p.r + 1);
}

kernel void box_h(device const float* in [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  constant BoxParams& p [[buffer(2)]],
                  uint3 g [[thread_position_in_grid]]) {
    if (g.x >= p.w || g.y >= p.h || g.z >= p.nplanes) return;
    uint n = p.w * p.h;
    device const float* src = in + g.z * n + g.y * p.w;
    float s = 0.0f;
    for (int k = -p.r; k <= p.r; ++k) s += src[reflect_half(int(g.x) + k, int(p.w))];
    out[g.z * n + g.y * p.w + g.x] = s / float(2 * p.r + 1);
}

// a = var / (var + eps), b = mean - a * mean   (planes 0-3: a, 4-7: b)
kernel void guided_ab(device const float* M [[buffer(0)]],
                      device float* AB [[buffer(1)]],
                      constant GuidedParams& p [[buffer(2)]],
                      uint2 g [[thread_position_in_grid]]) {
    if (g.x >= p.n || g.y >= 4) return;
    uint c = g.y, q = g.x;
    float mi = M[c * p.n + q];
    float mii = M[(c + 4) * p.n + q];
    float cov = mii - mi * mi;   // guide == source, so cov_ip == var_i
    float var = mii - mi * mi;
    float a = cov / (var + p.eps);
    AB[c * p.n + q] = a;
    AB[(c + 4) * p.n + q] = mi - a * mi;
}

// q = mean(a) * y + mean(b), then the algebraic inverse GAT, written back to the mosaic.
kernel void guided_out(device const float* Y [[buffer(0)]],
                       device const float* AB [[buffer(1)]],
                       device float* mos [[buffer(2)]],
                       constant Dims& d [[buffer(3)]],
                       constant GATParams& p [[buffer(4)]],
                       uint2 g [[thread_position_in_grid]]) {
    if (g.x >= d.w2 || g.y >= d.h2) return;
    uint n = d.w2 * d.h2, q = g.y * d.w2 + g.x;
    for (uint c = 0; c < 4; ++c) {
        float y = Y[c * n + q];
        float o = AB[c * n + q] * y;
        o = o + AB[(c + 4) * n + q];
        float t = p.a * o;
        t = t / 2.0f;
        t = t * t;
        t = t - p.c1;
        t = t - p.s2;
        mos[(2 * g.y + (c >> 1)) * d.W + 2 * g.x + (c & 1u)] = t / p.a;
    }
}

// Pack / unpack for the learned denoiser path (Core ML runs on the CPU side).
kernel void pack_planar(device const float* mos [[buffer(0)]],
                        device float* P [[buffer(1)]],
                        constant Dims& d [[buffer(2)]],
                        uint2 g [[thread_position_in_grid]]) {
    if (g.x >= d.w2 || g.y >= d.h2) return;
    uint n = d.w2 * d.h2, q = g.y * d.w2 + g.x;
    for (uint c = 0; c < 4; ++c) P[c * n + q] = mos[(2 * g.y + (c >> 1)) * d.W + 2 * g.x + (c & 1u)];
}

kernel void unpack_planar(device const float* P [[buffer(0)]],
                          device float* mos [[buffer(1)]],
                          constant Dims& d [[buffer(2)]],
                          uint2 g [[thread_position_in_grid]]) {
    if (g.x >= d.w2 || g.y >= d.h2) return;
    uint n = d.w2 * d.h2, q = g.y * d.w2 + g.x;
    for (uint c = 0; c < 4; ++c) mos[(2 * g.y + (c >> 1)) * d.W + 2 * g.x + (c & 1u)] = P[c * n + q];
}

// --------------------------------------------------------------------------
// lsc + wb + clip_highlights (in that order). gain3: packed (h2, w2, 3) R, mean G, B,
// nearest-upsampled as calib.lsc_rgb_full does. wb: per site R, G, G, B.
// --------------------------------------------------------------------------
kernel void lsc_wb_clip(device float* mos [[buffer(0)]],
                        device const float* gain3 [[buffer(1)]],
                        constant Dims& d [[buffer(2)]],
                        constant float4& wb [[buffer(3)]],
                        uint2 g [[thread_position_in_grid]]) {
    if (g.x >= d.W || g.y >= d.H) return;
    uint i = g.y * d.W + g.x;
    uint s = site(g.y, g.x);
    uint ch = s == 0 ? 0u : (s == 3 ? 2u : 1u);
    float v = mos[i] * gain3[((g.y >> 1) * d.w2 + (g.x >> 1)) * 3 + ch];
    v = v * wb[s];
    mos[i] = min(v, 1.0f);
}

// --------------------------------------------------------------------------
// demosaic. Same filters, same accumulation order as demosaic.mhc_fast /
// bilinear_fast (np.nonzero order of each kernel), mirror border.
// --------------------------------------------------------------------------
#define AT(dy, dx) m[uint(mirror(y + (dy), H)) * uint(W) + uint(mirror(x + (dx), W))]

inline float g_at_rb(device const float* m, int y, int x, int H, int W) {
    float a = 0.0f;
    a += -0.125f * AT(-2, 0); a += 0.25f * AT(-1, 0);
    a += -0.125f * AT(0, -2); a += 0.25f * AT(0, -1); a += 0.5f * AT(0, 0); a += 0.25f * AT(0, 1); a += -0.125f * AT(0, 2);
    a += 0.25f * AT(1, 0); a += -0.125f * AT(2, 0);
    return a;
}
inline float rb_at_g_row(device const float* m, int y, int x, int H, int W) {
    float a = 0.0f;
    a += 0.0625f * AT(-2, 0);
    a += -0.125f * AT(-1, -1); a += -0.125f * AT(-1, 1);
    a += -0.125f * AT(0, -2); a += 0.5f * AT(0, -1); a += 0.625f * AT(0, 0); a += 0.5f * AT(0, 1); a += -0.125f * AT(0, 2);
    a += -0.125f * AT(1, -1); a += -0.125f * AT(1, 1);
    a += 0.0625f * AT(2, 0);
    return a;
}
inline float rb_at_g_col(device const float* m, int y, int x, int H, int W) {
    float a = 0.0f;
    a += -0.125f * AT(-2, 0);
    a += -0.125f * AT(-1, -1); a += 0.5f * AT(-1, 0); a += -0.125f * AT(-1, 1);
    a += 0.0625f * AT(0, -2); a += 0.625f * AT(0, 0); a += 0.0625f * AT(0, 2);
    a += -0.125f * AT(1, -1); a += 0.5f * AT(1, 0); a += -0.125f * AT(1, 1);
    a += -0.125f * AT(2, 0);
    return a;
}
inline float rb_at_br(device const float* m, int y, int x, int H, int W) {
    float a = 0.0f;
    a += -0.1875f * AT(-2, 0);
    a += 0.25f * AT(-1, -1); a += 0.25f * AT(-1, 1);
    a += -0.1875f * AT(0, -2); a += 0.75f * AT(0, 0); a += -0.1875f * AT(0, 2);
    a += 0.25f * AT(1, -1); a += 0.25f * AT(1, 1);
    a += -0.1875f * AT(2, 0);
    return a;
}
inline float avg_plus(device const float* m, int y, int x, int H, int W) {
    float a = 0.0f; a += 0.25f * AT(-1, 0); a += 0.25f * AT(0, -1); a += 0.25f * AT(0, 1); a += 0.25f * AT(1, 0); return a;
}
inline float avg_h(device const float* m, int y, int x, int H, int W) {
    float a = 0.0f; a += 0.5f * AT(0, -1); a += 0.5f * AT(0, 1); return a;
}
inline float avg_v(device const float* m, int y, int x, int H, int W) {
    float a = 0.0f; a += 0.5f * AT(-1, 0); a += 0.5f * AT(1, 0); return a;
}
inline float avg_x(device const float* m, int y, int x, int H, int W) {
    float a = 0.0f; a += 0.25f * AT(-1, -1); a += 0.25f * AT(-1, 1); a += 0.25f * AT(1, -1); a += 0.25f * AT(1, 1); return a;
}

kernel void demosaic_mhc(device const float* m [[buffer(0)]],
                         device float* rgb [[buffer(1)]],
                         constant Dims& d [[buffer(2)]],
                         uint2 g [[thread_position_in_grid]]) {
    if (g.x >= d.W || g.y >= d.H) return;
    int y = int(g.y), x = int(g.x), H = int(d.H), W = int(d.W);
    float v = m[g.y * d.W + g.x], r, gg, b;
    switch (site(g.y, g.x)) {
        case 0: r = v; gg = g_at_rb(m, y, x, H, W); b = rb_at_br(m, y, x, H, W); break;           // R site
        case 1: r = rb_at_g_row(m, y, x, H, W); gg = v; b = rb_at_g_col(m, y, x, H, W); break;    // G, red row
        case 2: r = rb_at_g_col(m, y, x, H, W); gg = v; b = rb_at_g_row(m, y, x, H, W); break;    // G, blue row
        default: r = rb_at_br(m, y, x, H, W); gg = g_at_rb(m, y, x, H, W); b = v; break;          // B site
    }
    uint o = (g.y * d.W + g.x) * 3;
    rgb[o] = r; rgb[o + 1] = gg; rgb[o + 2] = b;
}

kernel void demosaic_bilinear(device const float* m [[buffer(0)]],
                              device float* rgb [[buffer(1)]],
                              constant Dims& d [[buffer(2)]],
                              uint2 g [[thread_position_in_grid]]) {
    if (g.x >= d.W || g.y >= d.H) return;
    int y = int(g.y), x = int(g.x), H = int(d.H), W = int(d.W);
    float v = m[g.y * d.W + g.x], r, gg, b;
    switch (site(g.y, g.x)) {
        case 0: r = v; gg = avg_plus(m, y, x, H, W); b = avg_x(m, y, x, H, W); break;
        case 1: r = avg_h(m, y, x, H, W); gg = v; b = avg_v(m, y, x, H, W); break;
        case 2: r = avg_v(m, y, x, H, W); gg = v; b = avg_h(m, y, x, H, W); break;
        default: r = avg_x(m, y, x, H, W); gg = avg_plus(m, y, x, H, W); b = v; break;
    }
    uint o = (g.y * d.W + g.x) * 3;
    rgb[o] = r; rgb[o + 1] = gg; rgb[o + 2] = b;
}
#undef AT

// --------------------------------------------------------------------------
// ccm + tone: x @ M.T, * exposure, then the sRGB table exactly as srgb_oetf_lut indexes it.
// --------------------------------------------------------------------------
kernel void ccm_tone(device float* rgb [[buffer(0)]],
                     device const float* lut [[buffer(1)]],
                     constant ToneParams& p [[buffer(2)]],
                     constant uint& count [[buffer(3)]],
                     uint i [[thread_position_in_grid]]) {
    if (i >= count) return;
    uint o = i * 3;
    float r = rgb[o], g = rgb[o + 1], b = rgb[o + 2];
    float out[3];
    out[0] = r * p.m0 + g * p.m1 + b * p.m2;
    out[1] = r * p.m3 + g * p.m4 + b * p.m5;
    out[2] = r * p.m6 + g * p.m7 + b * p.m8;
    float nm1 = float(p.lutSize - 1);
    for (uint c = 0; c < 3; ++c) {
        float t = clamp(out[c] * p.exposure, 0.0f, 1.0f);
        t = t * nm1;
        t = t + 0.5f;
        rgb[o + c] = lut[uint(t)];
    }
}

// --------------------------------------------------------------------------
// sharpen: unsharp mask on luminance. scipy gaussian_filter: axis 0, then axis 1, reflect.
// --------------------------------------------------------------------------
kernel void luma(device const float* rgb [[buffer(0)]],
                 device float* L [[buffer(1)]],
                 constant SharpenParams& p [[buffer(2)]],
                 uint i [[thread_position_in_grid]]) {
    if (i >= p.w * p.h) return;
    L[i] = rgb[3 * i] * p.l0 + rgb[3 * i + 1] * p.l1 + rgb[3 * i + 2] * p.l2;
}

kernel void gauss_v(device const float* in [[buffer(0)]],
                    device float* out [[buffer(1)]],
                    device const float* wts [[buffer(2)]],
                    constant SharpenParams& p [[buffer(3)]],
                    uint2 g [[thread_position_in_grid]]) {
    if (g.x >= p.w || g.y >= p.h) return;
    float s = 0.0f;
    for (int k = -p.radius; k <= p.radius; ++k)
        s += wts[k + p.radius] * in[uint(reflect_half(int(g.y) + k, int(p.h))) * p.w + g.x];
    out[g.y * p.w + g.x] = s;
}

kernel void gauss_h(device const float* in [[buffer(0)]],
                    device float* out [[buffer(1)]],
                    device const float* wts [[buffer(2)]],
                    constant SharpenParams& p [[buffer(3)]],
                    uint2 g [[thread_position_in_grid]]) {
    if (g.x >= p.w || g.y >= p.h) return;
    device const float* row = in + g.y * p.w;
    float s = 0.0f;
    for (int k = -p.radius; k <= p.radius; ++k) s += wts[k + p.radius] * row[reflect_half(int(g.x) + k, int(p.w))];
    out[g.y * p.w + g.x] = s;
}

kernel void sharpen_apply(device float* rgb [[buffer(0)]],
                          device const float* L [[buffer(1)]],
                          device const float* blur [[buffer(2)]],
                          constant SharpenParams& p [[buffer(3)]],
                          uint i [[thread_position_in_grid]]) {
    if (i >= p.w * p.h) return;
    float detail = L[i] - blur[i];
    float add = p.amount * detail;
    for (uint c = 0; c < 3; ++c) rgb[3 * i + c] = clamp(rgb[3 * i + c] + add, 0.0f, 1.0f);
}

// Display copy: round(clip(x) * 255), round-half-even like numpy.
kernel void to_rgba8(device const float* rgb [[buffer(0)]],
                     device uchar4* out [[buffer(1)]],
                     constant uint& count [[buffer(2)]],
                     uint i [[thread_position_in_grid]]) {
    if (i >= count) return;
    float3 v = clamp(float3(rgb[3 * i], rgb[3 * i + 1], rgb[3 * i + 2]), 0.0f, 1.0f);
    out[i] = uchar4(uchar(rint(v.x * 255.0f)), uchar(rint(v.y * 255.0f)), uchar(rint(v.z * 255.0f)), 255);
}
