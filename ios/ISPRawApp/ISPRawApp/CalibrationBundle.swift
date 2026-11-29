// Loads Bundle/calibration.json and the binary files written by scripts/export_ios_bundle.py.

import Foundation

struct NoiseEntry: Decodable {
    let iso: Int
    let gain: Double
    let read: Double
    enum CodingKeys: String, CodingKey { case iso, gain = "gain_e_per_dn", read = "read_noise_dn" }
}

struct StageParams: Decodable {
    struct Denoise: Decodable { let r: Int; let epsScale: Double
        enum CodingKeys: String, CodingKey { case r, epsScale = "eps_scale" } }
    struct Demosaic: Decodable { let method: String }
    struct Tone: Decodable { let exposure: Double }
    struct Sharpen: Decodable { let sigma: Double; let amount: Double; let weights: [Double]; let luma: [Double] }
    let order: [String]
    let denoise: Denoise
    let demosaic: Demosaic
    let tone: Tone
    let sharpen: Sharpen
}

struct ShadingSpec: Decodable {
    let kind: String              // "poly" or "map"
    let degree: Int?
    let packedHW: [Int]
    let coefficients: [[Double]]?
    let maxRelativeError: Double?
    let file: String?
    enum CodingKeys: String, CodingKey {
        case kind, degree, coefficients, file
        case packedHW = "packed_hw", maxRelativeError = "max_relative_error"
    }
}

struct LearnedSpec: Decodable {
    let model: String             // e.g. "DnCNN.mlpackage" (compiled into the app as DnCNN.mlmodelc)
    let precision: String
    let tile: Int
    let pad: Int
    let maxSide: Int
    let input: String?            // "x": one 8-channel input (noisy + sigma planes); nil: older two-input model
    enum CodingKeys: String, CodingKey { case model, precision, tile, pad, input, maxSide = "max_side" }
    var compiledName: String { (model as NSString).deletingPathExtension }
}

struct CalibrationFile: Decodable {
    struct Defects: Decodable { let file: String?; let count: Int }
    struct Lut: Decodable { let file: String; let bits: Int }
    let format: Int
    let mosaicHW: [Int]
    let black: [Double]
    let white: Double
    let wbGains: [Double]
    let ccm: [[Double]]
    let noise: [NoiseEntry]
    let stages: StageParams
    let shading: ShadingSpec
    let defects: Defects
    let srgbLut: Lut
    let learned: LearnedSpec?
    let learnedFP16: LearnedSpec?
    enum CodingKeys: String, CodingKey {
        case format, ccm, noise, stages, shading, defects, learned
        case mosaicHW = "mosaic_hw", black = "black_rggb_dn", white = "white_dn", wbGains = "wb_gains_rgb"
        case srgbLut = "srgb_lut", learnedFP16 = "learned_fp16"
    }
    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        format = try c.decode(Int.self, forKey: .format)
        mosaicHW = try c.decode([Int].self, forKey: .mosaicHW)
        black = try c.decode([Double].self, forKey: .black)
        white = try c.decode(Double.self, forKey: .white)
        wbGains = try c.decode([Double].self, forKey: .wbGains)
        ccm = try c.decode([[Double]].self, forKey: .ccm)
        noise = try c.decode([NoiseEntry].self, forKey: .noise)
        stages = try c.decode(StageParams.self, forKey: .stages)
        shading = try c.decode(ShadingSpec.self, forKey: .shading)
        defects = try c.decode(Defects.self, forKey: .defects)
        srgbLut = try c.decode(Lut.self, forKey: .srgbLut)
        learned = try c.decodeIfPresent(LearnedSpec.self, forKey: .learned)
        learnedFP16 = try c.decodeIfPresent(LearnedSpec.self, forKey: .learnedFP16)
    }
}

/// Poisson-Gaussian model in normalised units, chosen exactly as NoiseModel.from_config does.
struct NoiseParams {
    let iso: Int
    let gain: Double, read: Double
    let span: Double
    let scaledFrom: Int?          // set when the ISO was not measured and K was scaled 1/ISO
    var alpha: Double { 1.0 / (gain * span) }
    var sigma: Double { read / span }

    static func pick(_ table: [NoiseEntry], iso: Int, black: [Double], white: Double) -> NoiseParams? {
        let span = white - black.reduce(0, +) / Double(black.count)
        if let e = table.first(where: { $0.iso == iso }) {
            return NoiseParams(iso: iso, gain: e.gain, read: e.read, span: span, scaledFrom: nil)
        }
        guard let near = table.min(by: { abs(log(Double($0.iso) / Double(iso))) < abs(log(Double($1.iso) / Double(iso))) })
        else { return nil }
        return NoiseParams(iso: iso, gain: near.gain * Double(near.iso) / Double(iso), read: near.read, span: span,
                           scaledFrom: near.iso)
    }
}

final class CalibrationBundle {
    let file: CalibrationFile
    let shadingRGB: [Float]       // packed (h2, w2, 3): R, mean G, B
    let defectIndices: [Int32]
    let lut: [Float]
    var mosaicW: Int { file.mosaicHW[1] }
    var mosaicH: Int { file.mosaicHW[0] }

    init(directory: URL) throws {
        let data = try Data(contentsOf: directory.appendingPathComponent("calibration.json"))
        file = try JSONDecoder().decode(CalibrationFile.self, from: data)
        let h2 = file.shading.packedHW[0], w2 = file.shading.packedHW[1]

        switch file.shading.kind {
        case "poly":
            guard let coefs = file.shading.coefficients, let deg = file.shading.degree, coefs.count == 4 else {
                throw DNGError.corrupt("calibration.json: poly shading without coefficients")
            }
            shadingRGB = CalibrationBundle.evalShading(coefs, h: h2, w: w2, degree: deg)
        default:
            guard let name = file.shading.file else { throw DNGError.corrupt("calibration.json: no shading file") }
            shadingRGB = try CalibrationBundle.readF32(directory.appendingPathComponent(name), count: h2 * w2 * 3)
        }

        if let name = file.defects.file {
            let d = try Data(contentsOf: directory.appendingPathComponent(name))
            defectIndices = d.withUnsafeBytes { Array($0.bindMemory(to: Int32.self)) }.map { Int32(littleEndian: $0) }
        } else {
            defectIndices = []
        }
        lut = try CalibrationBundle.readF32(directory.appendingPathComponent(file.srgbLut.file), count: 1 << file.srgbLut.bits)
    }

    static func readF32(_ url: URL, count: Int) throws -> [Float] {
        let d = try Data(contentsOf: url)
        guard d.count == 4 * count else { throw DNGError.corrupt("\(url.lastPathComponent): \(d.count) bytes, expected \(4 * count)") }
        return d.withUnsafeBytes { raw in
            raw.bindMemory(to: UInt32.self).map { Float(bitPattern: UInt32(littleEndian: $0)) }
        }
    }

    /// 1 / poly per plane, evaluated in Double row by row (ios_export.eval_poly_plane), then
    /// gains R, 0.5 * (G1 + G2), B in Float as calib.lsc_rgb_full builds them.
    static func evalShading(_ coefs: [[Double]], h: Int, w: Int, degree: Int) -> [Float] {
        var terms: [(Int, Int)] = []
        for i in 0...degree { for j in 0...(degree - i) { terms.append((i, j)) } }
        var out = [Float](repeating: 0, count: h * w * 3)
        let us = (0..<w).map { 2.0 * Double($0) / Double(w - 1) - 1.0 }
        var gains = [[Float]](repeating: [Float](repeating: 0, count: w), count: 4)
        out.withUnsafeMutableBufferPointer { o in
            for y in 0..<h {
                let v = 2.0 * Double(y) / Double(h - 1) - 1.0
                for c in 0..<4 {
                    var cu = [Double](repeating: 0, count: degree + 1)
                    for (k, (i, j)) in terms.enumerated() { cu[i] += coefs[c][k] * pow(v, Double(j)) }
                    for x in 0..<w {
                        var acc = 0.0
                        for i in stride(from: degree, through: 0, by: -1) { acc = acc * us[x] + cu[i] }
                        gains[c][x] = Float(1.0 / acc)
                    }
                }
                for x in 0..<w {
                    let base = (y * w + x) * 3
                    o[base] = gains[0][x]
                    o[base + 1] = Float(0.5) * (gains[1][x] + gains[2][x])
                    o[base + 2] = gains[3][x]
                }
            }
        }
        return out
    }
}
