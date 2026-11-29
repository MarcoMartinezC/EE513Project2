// The pipeline of src/isp/pipeline.py (DEFAULT_STEPS) on the GPU.
//
// Stage groups, in order, each timed as its own command buffer:
//   black_level      to_unit + black_level                      normalize_mosaic
//   defects          sparse same-colour mean                    correct_defects
//   denoise          guided filter after the GAT (GPU) or DnCNN (Core ML), packed Bayer
//   clip_highlights  lsc + wb + clip_highlights                 lsc_wb_clip
//   demosaic         MHC or bilinear, mirror border             demosaic_mhc / demosaic_bilinear
//   tone             ccm + tone (sRGB table)                    ccm_tone
//   sharpen          luminance unsharp mask                     luma, gauss_v, gauss_h, sharpen_apply
// The stage names are the Python stage after which the result is compared.

import Accelerate
import CoreGraphics
import CoreML
import Foundation
import ImageIO
import Metal
import QuartzCore
import UniformTypeIdentifiers

enum DenoiseChoice: String, CaseIterable, Identifiable { case guided, learned, none; var id: String { rawValue } }
enum WBChoice: String, CaseIterable, Identifiable {
    case config, asShot = "as-shot"
    var id: String { rawValue }
}
enum DemosaicChoice: String, CaseIterable, Identifiable { case mhc, bilinear; var id: String { rawValue } }
enum UnitsChoice: String, CaseIterable, Identifiable {
    case cpuOnly = "CPU", cpuGPU = "CPU+GPU", all = "All (ANE)"
    var id: String { rawValue }
    var units: MLComputeUnits { switch self { case .cpuOnly: return .cpuOnly; case .cpuGPU: return .cpuAndGPU; case .all: return .all } }
}

struct RunOptions {
    var denoise: DenoiseChoice = .guided
    var wb: WBChoice = .config
    var demosaic: DemosaicChoice = .mhc
    var units: UnitsChoice = .cpuOnly
    var fp16Model = false
    var isoOverride: Int? = nil
}

struct StageTime: Identifiable {
    let id = UUID()
    let name: String
    let wallMs: Double     // CPU wall clock: submit to completion (includes Core ML for denoise=learned)
    let gpuMs: Double      // GPU execution time of the command buffer (0 for CPU-only work)
}

struct RunReport {
    let times: [StageTime]
    let uploadMs: Double
    let iso: Int
    let noise: NoiseParams?
    let wbGains: [Double]
    let notes: [String]
    var totalMs: Double { times.reduce(0) { $0 + $1.wallMs } }
}

private struct Dims { var W: UInt32; var H: UInt32; var w2: UInt32; var h2: UInt32 }
private struct GATParams { var a: Float; var c1: Float; var s2: Float; var k: Float }
private struct BoxParams { var w: UInt32; var h: UInt32; var nplanes: UInt32; var r: Int32 }
private struct GuidedParams { var eps: Float; var n: UInt32; var pad0: UInt32 = 0; var pad1: UInt32 = 0 }
private struct ToneParams {
    var m0, m1, m2, m3, m4, m5, m6, m7, m8: Float
    var exposure: Float
    var lutSize: UInt32
    var pad0: UInt32 = 0
}
private struct SharpenParams { var amount: Float; var l0: Float; var l1: Float; var l2: Float; var radius: Int32; var w: UInt32; var h: UInt32; var pad0: UInt32 = 0 }

final class MetalISP: @unchecked Sendable {
    let device: MTLDevice
    let queue: MTLCommandQueue
    let cal: CalibrationBundle
    private var pso: [String: MTLComputePipelineState] = [:]

    // Size-independent buffers
    private let gainBuf: MTLBuffer, lutBuf: MTLBuffer, weightBuf: MTLBuffer
    private let defectBuf: MTLBuffer?, maskBuf: MTLBuffer?

    // Per-frame buffers (the calibration fixes the frame size)
    private let W: Int, H: Int
    private let rawBuf, mosBuf, yBuf, aBuf, bBuf, rgbBuf, rgba8Buf: MTLBuffer
    // Sharpening scratch lives in the guided filter's buffers (free by then): saves 3 x H x W floats.
    // aBuf holds 2 x H x W floats: luminance at 0, the vertical pass at H x W; bBuf: the horizontal pass.
    private var lumBuf: MTLBuffer { aBuf }
    private var t1Buf: MTLBuffer { aBuf }
    private var t2Buf: MTLBuffer { bBuf }
    private var t1Offset: Int { W * H * MemoryLayout<Float>.stride }

    private var learned: [String: LearnedDenoiser] = [:]

    init(calibration: CalibrationBundle) throws {
        guard let dev = MTLCreateSystemDefaultDevice(), let q = dev.makeCommandQueue() else {
            throw DNGError.unsupported("no Metal device")
        }
        device = dev; queue = q; cal = calibration
        let cb = calibration
        let lib = try dev.makeDefaultLibrary(bundle: .main)
        var states: [String: MTLComputePipelineState] = [:]
        for name in ["normalize_mosaic", "correct_defects", "gat_pack", "box_v_stats", "box_v", "box_h", "guided_ab",
                     "guided_out", "pack_planar", "unpack_planar", "lsc_wb_clip", "demosaic_mhc", "demosaic_bilinear",
                     "ccm_tone", "luma", "gauss_v", "gauss_h", "sharpen_apply", "to_rgba8"] {
            guard let f = lib.makeFunction(name: name) else { throw DNGError.unsupported("Metal function \(name) missing") }
            states[name] = try dev.makeComputePipelineState(function: f)
        }
        pso = states

        let fw = cb.mosaicW, fh = cb.mosaicH
        W = fw; H = fh
        let n = fw * fh, n2 = n / 4, f = MemoryLayout<Float>.stride
        func buf(_ bytes: Int) throws -> MTLBuffer {
            guard let b = dev.makeBuffer(length: max(bytes, 16), options: .storageModeShared) else {
                throw DNGError.unsupported("out of GPU memory allocating \(bytes / 1_000_000) MB")
            }
            return b
        }
        rawBuf = try buf(n * 2)
        mosBuf = try buf(n * f)
        yBuf = try buf(4 * n2 * f)
        aBuf = try buf(8 * n2 * f)
        bBuf = try buf(8 * n2 * f)
        rgbBuf = try buf(3 * n * f)
        rgba8Buf = try buf(4 * n)

        gainBuf = try cb.shadingRGB.withUnsafeBytes { p in
            guard let b = dev.makeBuffer(bytes: p.baseAddress!, length: p.count, options: .storageModeShared) else { throw DNGError.unsupported("gain buffer") }
            return b
        }
        lutBuf = try cb.lut.withUnsafeBytes { p in
            guard let b = dev.makeBuffer(bytes: p.baseAddress!, length: p.count, options: .storageModeShared) else { throw DNGError.unsupported("lut buffer") }
            return b
        }
        let w = cb.file.stages.sharpen.weights.map { Float($0) }
        weightBuf = try w.withUnsafeBytes { p in
            guard let b = dev.makeBuffer(bytes: p.baseAddress!, length: p.count, options: .storageModeShared) else { throw DNGError.unsupported("weights") }
            return b
        }
        if cb.defectIndices.isEmpty {
            defectBuf = nil; maskBuf = nil
        } else {
            var mask = [UInt8](repeating: 0, count: n)
            for i in cb.defectIndices { mask[Int(i)] = 1 }
            defectBuf = cb.defectIndices.withUnsafeBytes { p in dev.makeBuffer(bytes: p.baseAddress!, length: p.count, options: .storageModeShared) }
            maskBuf = dev.makeBuffer(bytes: mask, length: n, options: .storageModeShared)
        }
    }

    var mosaicPointer: UnsafeMutablePointer<Float> { mosBuf.contents().bindMemory(to: Float.self, capacity: W * H) }
    var rgbPointer: UnsafeMutablePointer<Float> { rgbBuf.contents().bindMemory(to: Float.self, capacity: 3 * W * H) }

    // MARK: - Running

    func run(_ raw: RawMosaic, _ opt: RunOptions, verifier: Verifier? = nil) throws -> RunReport {
        guard raw.width == W, raw.height == H else {
            throw DNGError.unsupported("frame is \(raw.width)x\(raw.height), calibration is \(W)x\(H)")
        }
        var notes: [String] = []
        let iso = opt.isoOverride ?? raw.iso ?? 0
        let black = cal.file.black, white = cal.file.white
        let noise = NoiseParams.pick(cal.file.noise, iso: iso, black: black, white: white)
        if let s = noise?.scaledFrom { notes.append("ISO \(iso) not measured: K scaled from ISO \(s) (as NoiseModel.from_config)") }
        if opt.denoise != .none && noise == nil { throw DNGError.unsupported("no noise model for ISO \(iso)") }

        var wb = cal.file.wbGains
        if opt.wb == .asShot {
            guard let g = raw.asShotGains else { throw DNGError.unsupported("no AsShotNeutral in this DNG") }
            wb = g
        }
        verifier?.reset()

        var d = Dims(W: UInt32(W), H: UInt32(H), w2: UInt32(W / 2), h2: UInt32(H / 2))
        let n = W * H, n2 = n / 4

        // Upload (timed separately, like file decoding in benchmark_pipeline.py)
        let tu = CACurrentMediaTime()
        raw.dn.withUnsafeBytes { p in rawBuf.contents().copyMemory(from: p.baseAddress!, byteCount: p.count) }
        let uploadMs = (CACurrentMediaTime() - tu) * 1e3

        var times: [StageTime] = []

        // black_level
        let wf = Float(white)
        var bOverW = SIMD4<Float>(Float(black[0]) / wf, Float(black[1]) / wf, Float(black[2]) / wf, Float(black[3]) / wf)
        var whiteF = wf
        times.append(gpuStage("black_level") { e in
            self.set(e, "normalize_mosaic"); e.setBuffer(self.rawBuf, offset: 0, index: 0); e.setBuffer(self.mosBuf, offset: 0, index: 1)
            e.setBytes(&d, length: MemoryLayout<Dims>.stride, index: 2)
            e.setBytes(&bOverW, length: MemoryLayout<SIMD4<Float>>.stride, index: 3)
            e.setBytes(&whiteF, length: 4, index: 4)
            self.grid2(e, "normalize_mosaic", self.W, self.H)
        })
        verifier?.check(stage: "black_level", mosaic: mosaicPointer, width: W, height: H, tolerance: 1e-6)

        // defects
        if let db = defectBuf, let mb = maskBuf {
            var count = UInt32(cal.defectIndices.count)
            times.append(gpuStage("defects") { e in
                self.set(e, "correct_defects"); e.setBuffer(self.mosBuf, offset: 0, index: 0); e.setBuffer(mb, offset: 0, index: 1)
                e.setBuffer(db, offset: 0, index: 2); e.setBytes(&d, length: MemoryLayout<Dims>.stride, index: 3)
                e.setBytes(&count, length: 4, index: 4)
                self.grid1(e, "correct_defects", Int(count))
            })
        } else {
            notes.append("no defect list in the bundle")
        }
        verifier?.check(stage: "defects", mosaic: mosaicPointer, width: W, height: H, tolerance: 1e-6)

        // denoise
        switch opt.denoise {
        case .none:
            break
        case .guided:
            let nz = noise!
            let a = nz.alpha
            var g = GATParams(a: Float(a), c1: Float(0.375 * a * a), s2: Float(nz.sigma * nz.sigma), k: Float(2.0 / a))
            let r = Int32(cal.file.stages.denoise.r)
            var stats = BoxParams(w: d.w2, h: d.h2, nplanes: 4, r: r)
            var box8 = BoxParams(w: d.w2, h: d.h2, nplanes: 8, r: r)
            var gp = GuidedParams(eps: Float(cal.file.stages.denoise.epsScale * 1.0), n: UInt32(n2))
            times.append(gpuStage("denoise") { e in
                self.set(e, "gat_pack"); e.setBuffer(self.mosBuf, offset: 0, index: 0); e.setBuffer(self.yBuf, offset: 0, index: 1)
                e.setBytes(&d, length: MemoryLayout<Dims>.stride, index: 2); e.setBytes(&g, length: MemoryLayout<GATParams>.stride, index: 3)
                self.grid2(e, "gat_pack", self.W / 2, self.H / 2)

                self.set(e, "box_v_stats"); e.setBuffer(self.yBuf, offset: 0, index: 0); e.setBuffer(self.aBuf, offset: 0, index: 1)
                e.setBytes(&stats, length: MemoryLayout<BoxParams>.stride, index: 2)
                self.grid3(e, "box_v_stats", self.W / 2, self.H / 2, 4)

                self.set(e, "box_h"); e.setBuffer(self.aBuf, offset: 0, index: 0); e.setBuffer(self.bBuf, offset: 0, index: 1)
                e.setBytes(&box8, length: MemoryLayout<BoxParams>.stride, index: 2)
                self.grid3(e, "box_h", self.W / 2, self.H / 2, 8)

                self.set(e, "guided_ab"); e.setBuffer(self.bBuf, offset: 0, index: 0); e.setBuffer(self.aBuf, offset: 0, index: 1)
                e.setBytes(&gp, length: MemoryLayout<GuidedParams>.stride, index: 2)
                self.grid2(e, "guided_ab", n2, 4)

                self.set(e, "box_v"); e.setBuffer(self.aBuf, offset: 0, index: 0); e.setBuffer(self.bBuf, offset: 0, index: 1)
                e.setBytes(&box8, length: MemoryLayout<BoxParams>.stride, index: 2)
                self.grid3(e, "box_v", self.W / 2, self.H / 2, 8)

                self.set(e, "box_h"); e.setBuffer(self.bBuf, offset: 0, index: 0); e.setBuffer(self.aBuf, offset: 0, index: 1)
                e.setBytes(&box8, length: MemoryLayout<BoxParams>.stride, index: 2)
                self.grid3(e, "box_h", self.W / 2, self.H / 2, 8)

                self.set(e, "guided_out"); e.setBuffer(self.yBuf, offset: 0, index: 0); e.setBuffer(self.aBuf, offset: 0, index: 1)
                e.setBuffer(self.mosBuf, offset: 0, index: 2); e.setBytes(&d, length: MemoryLayout<Dims>.stride, index: 3)
                e.setBytes(&g, length: MemoryLayout<GATParams>.stride, index: 4)
                self.grid2(e, "guided_out", self.W / 2, self.H / 2)
            })
        case .learned:
            let nz = noise!
            let spec = opt.fp16Model ? cal.file.learnedFP16 : cal.file.learned
            guard let spec else { throw DNGError.unsupported("no \(opt.fp16Model ? "fp16 " : "")model in the bundle") }
            let key = "\(spec.compiledName)-\(opt.units.rawValue)"
            if learned[key] == nil { learned = [:]; learned[key] = try LearnedDenoiser(spec: spec, units: opt.units.units) }  // keep one model loaded
            let model = learned[key]!
            let t0 = CACurrentMediaTime()
            let packT = gpuStage("pack") { e in
                self.set(e, "pack_planar"); e.setBuffer(self.mosBuf, offset: 0, index: 0); e.setBuffer(self.yBuf, offset: 0, index: 1)
                e.setBytes(&d, length: MemoryLayout<Dims>.stride, index: 2); self.grid2(e, "pack_planar", self.W / 2, self.H / 2)
            }
            try model.run(planar: yBuf.contents().bindMemory(to: Float.self, capacity: 4 * n2), h: H / 2, w: W / 2,
                          alpha: nz.alpha, sigma: nz.sigma)
            let unpackT = gpuStage("unpack") { e in
                self.set(e, "unpack_planar"); e.setBuffer(self.yBuf, offset: 0, index: 0); e.setBuffer(self.mosBuf, offset: 0, index: 1)
                e.setBytes(&d, length: MemoryLayout<Dims>.stride, index: 2); self.grid2(e, "unpack_planar", self.W / 2, self.H / 2)
            }
            times.append(StageTime(name: "denoise", wallMs: (CACurrentMediaTime() - t0) * 1e3, gpuMs: packT.gpuMs + unpackT.gpuMs))
            notes.append(model.lastTiming.summary)
            if spec.precision == "float16" || opt.units != .cpuOnly {
                notes.append("learned: \(spec.precision) model on \(opt.units.rawValue); Core ML may run in float16 off the CPU, so expect differences above float32 rounding")
            }
        }
        let denoiseTol = opt.denoise == .learned ? 1e-4 : 5e-5  // GPU rounding, amplified by var = E[y^2] - E[y]^2 with y ~ 400
        verifier?.check(stage: "denoise", mosaic: mosaicPointer, width: W, height: H, tolerance: denoiseTol)

        // clip_highlights  (lsc + wb + clip)
        var wbSite = SIMD4<Float>(Float(wb[0]), Float(wb[1]), Float(wb[1]), Float(wb[2]))
        times.append(gpuStage("clip_highlights") { e in
            self.set(e, "lsc_wb_clip"); e.setBuffer(self.mosBuf, offset: 0, index: 0); e.setBuffer(self.gainBuf, offset: 0, index: 1)
            e.setBytes(&d, length: MemoryLayout<Dims>.stride, index: 2); e.setBytes(&wbSite, length: MemoryLayout<SIMD4<Float>>.stride, index: 3)
            self.grid2(e, "lsc_wb_clip", self.W, self.H)
        })
        let shadeTol = max(2e-5, 2 * (cal.file.shading.maxRelativeError ?? 0))   // the refitted polynomial
        verifier?.check(stage: "clip_highlights", mosaic: mosaicPointer, width: W, height: H, tolerance: denoiseTol + shadeTol)

        // demosaic
        let dm = opt.demosaic == .mhc ? "demosaic_mhc" : "demosaic_bilinear"
        times.append(gpuStage("demosaic") { e in
            self.set(e, dm); e.setBuffer(self.mosBuf, offset: 0, index: 0); e.setBuffer(self.rgbBuf, offset: 0, index: 1)
            e.setBytes(&d, length: MemoryLayout<Dims>.stride, index: 2); self.grid2(e, dm, self.W, self.H)
        })
        verifier?.check(stage: "demosaic", rgb: rgbPointer, width: W, height: H, tolerance: 3 * (denoiseTol + shadeTol))

        // tone  (ccm + tone)
        let m = cal.file.ccm.flatMap { $0 }.map { Float($0) }
        var tp = ToneParams(m0: m[0], m1: m[1], m2: m[2], m3: m[3], m4: m[4], m5: m[5], m6: m[6], m7: m[7], m8: m[8],
                            exposure: Float(cal.file.stages.tone.exposure), lutSize: UInt32(cal.lut.count))
        var count = UInt32(n)
        times.append(gpuStage("tone") { e in
            self.set(e, "ccm_tone"); e.setBuffer(self.rgbBuf, offset: 0, index: 0); e.setBuffer(self.lutBuf, offset: 0, index: 1)
            e.setBytes(&tp, length: MemoryLayout<ToneParams>.stride, index: 2); e.setBytes(&count, length: 4, index: 3)
            self.grid1(e, "ccm_tone", n)
        })
        // sRGB slope near black is 12.92 and one table step is ~4e-6 of input: allow a few steps.
        verifier?.check(stage: "tone", rgb: rgbPointer, width: W, height: H, tolerance: 5e-4)

        // sharpen
        let sh = cal.file.stages.sharpen
        if sh.amount != 0 {
            var sp = SharpenParams(amount: Float(sh.amount), l0: Float(sh.luma[0]), l1: Float(sh.luma[1]), l2: Float(sh.luma[2]),
                                   radius: Int32(sh.weights.count / 2), w: UInt32(W), h: UInt32(H))
            times.append(gpuStage("sharpen") { e in
                self.set(e, "luma"); e.setBuffer(self.rgbBuf, offset: 0, index: 0); e.setBuffer(self.lumBuf, offset: 0, index: 1)
                e.setBytes(&sp, length: MemoryLayout<SharpenParams>.stride, index: 2); self.grid1(e, "luma", n)

                self.set(e, "gauss_v"); e.setBuffer(self.lumBuf, offset: 0, index: 0); e.setBuffer(self.t1Buf, offset: self.t1Offset, index: 1)
                e.setBuffer(self.weightBuf, offset: 0, index: 2); e.setBytes(&sp, length: MemoryLayout<SharpenParams>.stride, index: 3)
                self.grid2(e, "gauss_v", self.W, self.H)

                self.set(e, "gauss_h"); e.setBuffer(self.t1Buf, offset: self.t1Offset, index: 0); e.setBuffer(self.t2Buf, offset: 0, index: 1)
                e.setBuffer(self.weightBuf, offset: 0, index: 2); e.setBytes(&sp, length: MemoryLayout<SharpenParams>.stride, index: 3)
                self.grid2(e, "gauss_h", self.W, self.H)

                self.set(e, "sharpen_apply"); e.setBuffer(self.rgbBuf, offset: 0, index: 0); e.setBuffer(self.lumBuf, offset: 0, index: 1)
                e.setBuffer(self.t2Buf, offset: 0, index: 2); e.setBytes(&sp, length: MemoryLayout<SharpenParams>.stride, index: 3)
                self.grid1(e, "sharpen_apply", n)
            })
            verifier?.check(stage: "sharpen", rgb: rgbPointer, width: W, height: H, tolerance: 1e-3)
        }

        return RunReport(times: times, uploadMs: uploadMs, iso: iso, noise: noise, wbGains: wb, notes: notes)
    }

    // MARK: - Output

    /// 8-bit display image (not timed as a pipeline stage).
    func displayImage() -> CGImage? {
        let n = W * H
        guard let cb = queue.makeCommandBuffer(), let e = cb.makeComputeCommandEncoder() else { return nil }
        var count = UInt32(n)
        set(e, "to_rgba8"); e.setBuffer(rgbBuf, offset: 0, index: 0); e.setBuffer(rgba8Buf, offset: 0, index: 1)
        e.setBytes(&count, length: 4, index: 2); grid1(e, "to_rgba8", n)
        e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
        let data = Data(bytes: rgba8Buf.contents(), count: 4 * n) as CFData
        guard let provider = CGDataProvider(data: data) else { return nil }
        return CGImage(width: W, height: H, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: 4 * W,
                       space: CGColorSpace(name: CGColorSpace.sRGB)!,
                       bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                       provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent)
    }

    /// 16-bit RGB PNG of the float result: round(clip(x) * 65535), as cliutil.save_png(bits=16).
    func writePNG16(to url: URL) throws {
        let n = W * H
        let src = rgbPointer
        var px = [UInt16](repeating: 0, count: 3 * n)
        for i in 0..<(3 * n) {
            let v = min(max(src[i], 0), 1) * 65535
            px[i] = UInt16(v.rounded(.toNearestOrEven)).littleEndian
        }
        let data = px.withUnsafeBytes { Data($0) } as CFData
        guard let provider = CGDataProvider(data: data),
              let img = CGImage(width: W, height: H, bitsPerComponent: 16, bitsPerPixel: 48, bytesPerRow: 6 * W,
                                space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue | CGBitmapInfo.byteOrder16Little.rawValue),
                                provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent),
              let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil) else {
            throw DNGError.unsupported("could not create the PNG")
        }
        CGImageDestinationAddImage(dest, img, nil)
        guard CGImageDestinationFinalize(dest) else { throw DNGError.unsupported("PNG write failed") }
    }

    // MARK: - Helpers

    private func gpuStage(_ name: String, _ encode: (MTLComputeCommandEncoder) -> Void) -> StageTime {
        let t0 = CACurrentMediaTime()
        let cb = queue.makeCommandBuffer()!
        let e = cb.makeComputeCommandEncoder()!
        encode(e)
        e.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        return StageTime(name: name, wallMs: (CACurrentMediaTime() - t0) * 1e3, gpuMs: (cb.gpuEndTime - cb.gpuStartTime) * 1e3)
    }

    private func set(_ e: MTLComputeCommandEncoder, _ name: String) { e.setComputePipelineState(pso[name]!) }

    private func grid1(_ e: MTLComputeCommandEncoder, _ name: String, _ n: Int) {
        let w = min(pso[name]!.maxTotalThreadsPerThreadgroup, 256)
        e.dispatchThreads(MTLSize(width: n, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: w, height: 1, depth: 1))
    }

    private func grid2(_ e: MTLComputeCommandEncoder, _ name: String, _ w: Int, _ h: Int) {
        e.dispatchThreads(MTLSize(width: w, height: h, depth: 1), threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
    }

    private func grid3(_ e: MTLComputeCommandEncoder, _ name: String, _ w: Int, _ h: Int, _ planes: Int) {
        e.dispatchThreads(MTLSize(width: w, height: h, depth: planes), threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
    }
}
