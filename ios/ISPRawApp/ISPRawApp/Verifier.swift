// Compares the app with the Python pipeline at the probe pixels written by
// scripts/export_ios_reference.py, after each (fused) stage.

import Foundation

struct ReferenceFile: Decodable {
    struct Stage: Decodable { let values: [Double]; let channels: Int; let mean: [Double] }
    let points: [[Int]]
    let stages: [String: Stage]
    let dng: String
    let mosaicHW: [Int]
    let iso: Int
    let denoise: String
    let wb: String
    let wbGains: [Double]
    let pythonMs: [String: Double]
    let pythonTotalMs: Double
    enum CodingKeys: String, CodingKey {
        case points, stages, dng, iso, denoise, wb
        case mosaicHW = "mosaic_hw", wbGains = "wb_gains_rgb", pythonMs = "python_ms", pythonTotalMs = "python_total_ms"
    }
}

struct StageCheck: Identifiable {
    let id = UUID()
    let stage: String
    let maxAbs: Double
    let rms: Double
    let meanDiff: [Double]        // app mean - Python mean, per channel (whole frame)
    let tolerance: Double
    var pass: Bool { maxAbs <= tolerance }
}

final class Verifier {
    let ref: ReferenceFile
    private(set) var checks: [StageCheck] = []

    init(url: URL) throws {
        ref = try JSONDecoder().decode(ReferenceFile.self, from: Data(contentsOf: url))
    }

    /// Problems that make the comparison meaningless (different file, size or settings).
    func mismatches(raw: RawMosaic, denoise: String, wb: String, iso: Int) -> [String] {
        var m: [String] = []
        if ref.mosaicHW != [raw.height, raw.width] { m.append("size \(ref.mosaicHW) vs \([raw.height, raw.width])") }
        if !ref.dng.hasPrefix(raw.name) { m.append("reference is for \(ref.dng)") }
        if ref.denoise != denoise { m.append("reference denoise=\(ref.denoise), app \(denoise)") }
        if ref.wb != wb { m.append("reference wb=\(ref.wb), app \(wb)") }
        if ref.iso != iso { m.append("reference ISO \(ref.iso), app \(iso)") }
        return m
    }

    func reset() { checks = [] }

    /// `mosaic` or `rgb` (interleaved) points at the app's buffer after `stage`.
    func check(stage: String, mosaic: UnsafePointer<Float>? = nil, rgb: UnsafePointer<Float>? = nil,
               width: Int, height: Int, tolerance: Double) {
        guard let s = ref.stages[stage] else { return }
        var maxAbs = 0.0, sq = 0.0, n = 0
        for (k, p) in ref.points.enumerated() {
            let i = p[0] * width + p[1]
            for c in 0..<s.channels {
                let app = Double(s.channels == 1 ? mosaic![i] : rgb![3 * i + c])
                let d = app - s.values[k * s.channels + c]
                maxAbs = max(maxAbs, abs(d)); sq += d * d; n += 1
            }
        }
        var means = [Double](repeating: 0, count: s.channels)
        let count = width * height
        if s.channels == 1, let m = mosaic {
            var acc = 0.0
            for i in 0..<count { acc += Double(m[i]) }
            means[0] = acc / Double(count)
        } else if let r = rgb {
            var acc = [0.0, 0.0, 0.0]
            for i in 0..<count { acc[0] += Double(r[3 * i]); acc[1] += Double(r[3 * i + 1]); acc[2] += Double(r[3 * i + 2]) }
            means = acc.map { $0 / Double(count) }
        }
        checks.append(StageCheck(stage: stage, maxAbs: maxAbs, rms: (sq / Double(max(n, 1))).squareRoot(),
                                 meanDiff: zip(means, s.mean).map { $0 - $1 }, tolerance: tolerance))
    }
}
