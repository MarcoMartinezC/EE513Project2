// The DnCNN denoiser through Core ML, tiled exactly as isp.learned.infer.tiled does:
// 512 x 512 packed tiles, each given `pad` pixels of real context where the image has
// them and none beyond the border, so the result equals the whole-image result.
//
// Tiles are run grouped by shape (the model has 9 enumerated input shapes), and the time
// is split into filling inputs, Core ML prediction and copying outputs (lastTiming), so the
// report can say where the learned stage's time goes.

import CoreML
import Foundation
import QuartzCore

struct DenoiserTiming {
    var fillMs = 0.0, predictMs = 0.0, copyMs = 0.0
    var tiles = 0, shapes = 0
    var summary: String {
        String(format: "learned split: fill %.0f ms, Core ML predict %.0f ms, copy back %.0f ms (%d tiles, %d shapes)",
               fillMs, predictMs, copyMs, tiles, shapes)
    }
}

final class LearnedDenoiser {
    let model: MLModel
    let spec: LearnedSpec
    let units: MLComputeUnits
    private(set) var lastTiming = DenoiserTiming()

    init(spec: LearnedSpec, units: MLComputeUnits) throws {
        guard let url = Bundle.main.url(forResource: spec.compiledName, withExtension: "mlmodelc") else {
            throw DNGError.unsupported("\(spec.compiledName).mlmodelc is not in the app. Add \(spec.model) to the target.")
        }
        let cfg = MLModelConfiguration()
        cfg.computeUnits = units
        model = try MLModel(contentsOf: url, configuration: cfg)
        self.spec = spec
        self.units = units
    }

    private struct Tile { let ty, tx, th, tw, y0, x0, hh, ww: Int }

    /// In place on planar packed data P[4][h][w] (normalised units).
    /// sigma map = sqrt(alpha * max(x, 0) + sigma^2), the NoiseModel.std the model was trained with.
    func run(planar P: UnsafeMutablePointer<Float>, h: Int, w: Int, alpha: Double, sigma: Double) throws {
        let n = h * w
        let src = [Float](UnsafeBufferPointer(start: P, count: 4 * n))   // tiles read untouched input
        let a = Float(alpha), s2 = Float(sigma * sigma)
        let tile = spec.tile, pad = spec.pad
        let joined = spec.input == "x"

        var tiles: [Tile] = []
        for ty in stride(from: 0, to: h, by: tile) {
            for tx in stride(from: 0, to: w, by: tile) {
                let th = min(tile, h - ty), tw = min(tile, w - tx)
                let y0 = max(0, ty - pad), x0 = max(0, tx - pad)
                let y1 = min(h, ty + th + pad), x1 = min(w, tx + tw + pad)
                tiles.append(Tile(ty: ty, tx: tx, th: th, tw: tw, y0: y0, x0: x0, hh: y1 - y0, ww: x1 - x0))
            }
        }
        // Same shapes together: Core ML specialises per input shape on GPU / ANE.
        tiles.sort { ($0.hh, $0.ww) < ($1.hh, $1.ww) }
        var timing = DenoiserTiming()
        timing.tiles = tiles.count
        timing.shapes = Set(tiles.map { "\($0.hh)x\($0.ww)" }).count

        try src.withUnsafeBufferPointer { inp in
            for t in tiles {
                // Core ML's per-prediction buffers are autoreleased; free them tile by tile.
                try autoreleasepool {
                    let t0 = CACurrentMediaTime()
                    let noisy = try MLMultiArray(shape: [1, joined ? 8 : 4, t.hh, t.ww].map { NSNumber(value: $0) }, dataType: .float32)
                    let sig = try (joined ? noisy : MLMultiArray(shape: [1, 4, t.hh, t.ww].map { NSNumber(value: $0) }, dataType: .float32))
                    let sc = joined ? 4 : 0
                    let ns = noisy.strides.map { $0.intValue }, ss = sig.strides.map { $0.intValue }
                    let np = noisy.dataPointer.bindMemory(to: Float.self, capacity: noisy.count)
                    let sp = sig.dataPointer.bindMemory(to: Float.self, capacity: sig.count)
                    for c in 0..<4 {
                        for y in 0..<t.hh {
                            let row = inp.baseAddress! + c * n + (t.y0 + y) * w + t.x0
                            let nrow = np + c * ns[1] + y * ns[2]
                            let srow = sp + (c + sc) * ss[1] + y * ss[2]
                            let nx = ns[3], sx = ss[3]
                            for x in 0..<t.ww {
                                let v = row[x]
                                nrow[x * nx] = v
                                var q = a * max(v, 0)
                                q = q + s2
                                srow[x * sx] = q.squareRoot()
                            }
                        }
                    }
                    let input = try MLDictionaryFeatureProvider(dictionary: joined ? ["x": noisy] : ["noisy": noisy, "sigma": sig])
                    let t1 = CACurrentMediaTime()
                    let result = try model.prediction(from: input)
                    let t2 = CACurrentMediaTime()
                    guard let out = result.featureValue(for: "denoised")?.multiArrayValue else {
                        throw DNGError.unsupported("model has no 'denoised' output")
                    }
                    let os = out.strides.map { $0.intValue }
                    let dy = t.ty - t.y0, dx = t.tx - t.x0
                    switch out.dataType {
                    case .float32:
                        let op = out.dataPointer.bindMemory(to: Float.self, capacity: out.count)
                        for c in 0..<4 { for y in 0..<t.th {
                            let orow = op + c * os[1] + (y + dy) * os[2] + dx * os[3]
                            let prow = P + c * n + (t.ty + y) * w + t.tx
                            for x in 0..<t.tw { prow[x] = orow[x * os[3]] }
                        } }
                    case .float16:
                        let op = out.dataPointer.bindMemory(to: Float16.self, capacity: out.count)
                        for c in 0..<4 { for y in 0..<t.th {
                            let orow = op + c * os[1] + (y + dy) * os[2] + dx * os[3]
                            let prow = P + c * n + (t.ty + y) * w + t.tx
                            for x in 0..<t.tw { prow[x] = Float(orow[x * os[3]]) }
                        } }
                    default:
                        throw DNGError.unsupported("model output type \(out.dataType.rawValue)")
                    }
                    let t3 = CACurrentMediaTime()
                    timing.fillMs += (t1 - t0) * 1e3
                    timing.predictMs += (t2 - t1) * 1e3
                    timing.copyMs += (t3 - t2) * 1e3
                }
            }
        }
        lastTiming = timing
    }
}
