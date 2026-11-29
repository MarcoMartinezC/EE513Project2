// Minimal DNG reader: uncompressed 16-bit CFA data, strips or tiles, either byte order.
//
// Mirrors rawio.load_raw: crop to the ActiveArea (what rawpy's raw_image_visible
// returns), read the CFA pattern from the file, then drop one row and/or column
// so red is at (0, 0) and both sides are even. scripts/check_dng.py checks that
// the DNG holds the same DN as the NEF; the app's black_level probes check this
// reader against rawpy.

import Foundation

struct RawMosaic {
    let width: Int            // even; RGGB with red at (0, 0)
    let height: Int
    let dn: [UInt16]          // row-major, width * height
    let cfa: String           // native pattern as read, e.g. "RGGB"
    let offset: (row: Int, col: Int)
    let iso: Int?
    let asShotNeutral: [Double]?   // camera neutral (R, G, B); WB gains = G / neutral
    let fileBlack: [Double]
    let fileWhite: Double?
    let name: String

    /// As-shot gains with G = 1, as rawpy's camera_whitebalance gives them for a DNG.
    var asShotGains: [Double]? {
        guard let n = asShotNeutral, n.count >= 3, n[0] > 0, n[2] > 0 else { return nil }
        return [n[1] / n[0], 1.0, n[1] / n[2]]
    }
}

enum DNGError: LocalizedError {
    case notTIFF, noRawIFD, unsupported(String), corrupt(String)
    var errorDescription: String? {
        switch self {
        case .notTIFF: return "Not a TIFF/DNG file."
        case .noRawIFD: return "No CFA raw image in this DNG."
        case .unsupported(let s): return "Unsupported DNG: \(s)"
        case .corrupt(let s): return "Corrupt DNG: \(s)"
        }
    }
}

private struct Entry { let tag: Int; let type: Int; let count: Int; let valueOffset: Int }

private final class TIFF {
    let b: [UInt8]
    let little: Bool

    init(_ data: Data) throws {
        b = [UInt8](data)
        guard b.count > 8 else { throw DNGError.notTIFF }
        if b[0] == 0x49 && b[1] == 0x49 { little = true }
        else if b[0] == 0x4D && b[1] == 0x4D { little = false }
        else { throw DNGError.notTIFF }
        guard u16(2) == 42 else { throw DNGError.notTIFF }
    }

    func u16(_ o: Int) -> Int { little ? Int(b[o]) | Int(b[o + 1]) << 8 : Int(b[o]) << 8 | Int(b[o + 1]) }
    func u32(_ o: Int) -> Int {
        little ? Int(b[o]) | Int(b[o + 1]) << 8 | Int(b[o + 2]) << 16 | Int(b[o + 3]) << 24
               : Int(b[o]) << 24 | Int(b[o + 1]) << 16 | Int(b[o + 2]) << 8 | Int(b[o + 3])
    }

    static func size(_ type: Int) -> Int {
        switch type { case 3, 8: return 2; case 4, 9, 11, 13: return 4; case 5, 10, 12: return 8; default: return 1 }
    }

    func ifd(_ off: Int) throws -> (entries: [Int: Entry], next: Int) {
        guard off + 2 <= b.count else { throw DNGError.corrupt("IFD offset out of range") }
        let n = u16(off)
        guard off + 2 + 12 * n + 4 <= b.count else { throw DNGError.corrupt("IFD runs past end of file") }
        var e: [Int: Entry] = [:]
        for k in 0..<n {
            let p = off + 2 + 12 * k
            let tag = u16(p), type = u16(p + 2), count = u32(p + 4)
            let bytes = TIFF.size(type) * count
            e[tag] = Entry(tag: tag, type: type, count: count, valueOffset: bytes <= 4 ? p + 8 : u32(p + 8))
        }
        return (e, u32(off + 2 + 12 * n))
    }

    func ints(_ e: Entry) -> [Int] {
        (0..<e.count).map { i in
            switch e.type {
            case 3, 8: return u16(e.valueOffset + 2 * i)
            case 4, 9, 13: return u32(e.valueOffset + 4 * i)
            default: return Int(b[e.valueOffset + i])
            }
        }
    }

    func doubles(_ e: Entry) -> [Double] {
        (0..<e.count).map { i in
            switch e.type {
            case 5: let o = e.valueOffset + 8 * i; let d = u32(o + 4); return d == 0 ? 0 : Double(u32(o)) / Double(d)
            case 10:
                let o = e.valueOffset + 8 * i
                let n = Int32(truncatingIfNeeded: u32(o)), d = Int32(truncatingIfNeeded: u32(o + 4))
                return d == 0 ? 0 : Double(n) / Double(d)
            case 11: return Double(Float(bitPattern: UInt32(u32(e.valueOffset + 4 * i))))
            case 12:
                let o = e.valueOffset + 8 * i
                let hi = UInt64(u32(little ? o + 4 : o)), lo = UInt64(u32(little ? o : o + 4))
                return Double(bitPattern: hi << 32 | lo)
            case 3, 8: return Double(u16(e.valueOffset + 2 * i))
            case 4, 9: return Double(u32(e.valueOffset + 4 * i))
            default: return Double(b[e.valueOffset + i])
            }
        }
    }
}

enum DNGReader {
    // Tags
    private static let newSubfileType = 254, width = 256, height = 257, bitsPerSample = 258, compression = 259
    private static let photometric = 262, stripOffsets = 273, samplesPerPixel = 277, rowsPerStrip = 278
    private static let stripByteCounts = 279, tileWidth = 322, tileLength = 323, tileOffsets = 324
    private static let tileByteCounts = 325, subIFDs = 330, cfaRepeat = 33421, cfaPattern = 33422
    private static let exifIFD = 34665, isoTag = 34855, linearization = 50712, blackLevel = 50714
    private static let whiteLevel = 50717, asShotNeutral = 50728, activeArea = 50829

    static func read(url: URL) throws -> RawMosaic {
        let t = try TIFF(try Data(contentsOf: url, options: .mappedIfSafe))

        // Walk IFD0 chain and SubIFDs; keep IFD0 (metadata) and the full-resolution CFA IFD.
        var seen = Set<Int>(), todo = [t.u32(4)], ifds: [[Int: Entry]] = []
        while let off = todo.popLast() {
            if off == 0 || seen.contains(off) || off >= t.b.count { continue }
            seen.insert(off)
            let (e, next) = try t.ifd(off)
            ifds.append(e)
            if let s = e[subIFDs] { todo += t.ints(s) }
            todo.append(next)
        }
        guard let ifd0 = ifds.first else { throw DNGError.notTIFF }
        let raw = ifds.first { e in
            (e[photometric].map { t.ints($0)[0] } ?? 0) == 32803 && (e[newSubfileType].map { t.ints($0)[0] } ?? 0) == 0
        }
        guard let r = raw else { throw DNGError.noRawIFD }

        func intIn(_ e: [Int: Entry], _ tag: Int) -> Int? { e[tag].map { t.ints($0)[0] } }
        func int(_ tag: Int) -> Int? { intIn(r, tag) }
        guard let W = int(width), let H = int(height) else { throw DNGError.corrupt("no image size") }
        let comp = int(compression) ?? 1
        guard comp == 1 else {
            throw DNGError.unsupported("compression \(comp). Re-convert with compression off (ios/README.md).")
        }
        guard (int(bitsPerSample) ?? 16) == 16 else { throw DNGError.unsupported("\(int(bitsPerSample)!) bits per sample") }
        guard (int(samplesPerPixel) ?? 1) == 1 else { throw DNGError.unsupported("more than one sample per pixel") }

        // Decode the whole raw IFD into a W x H UInt16 buffer.
        var full = [UInt16](repeating: 0, count: W * H)
        let little = t.little
        try t.b.withUnsafeBufferPointer { src in
            try full.withUnsafeMutableBufferPointer { dst in
                func sample(_ o: Int) -> UInt16 {
                    little ? UInt16(src[o]) | UInt16(src[o + 1]) << 8 : UInt16(src[o]) << 8 | UInt16(src[o + 1])
                }
                if let to = r[tileOffsets], let tw = int(tileWidth), let tl = int(tileLength) {
                    let offs = t.ints(to)
                    let across = (W + tw - 1) / tw
                    for (k, base) in offs.enumerated() {
                        let ty = (k / across) * tl, tx = (k % across) * tw
                        guard base + 2 * tw * tl <= src.count else { throw DNGError.corrupt("tile \(k) past end") }
                        for y in 0..<min(tl, H - ty) {
                            let row = base + 2 * y * tw, out = (ty + y) * W + tx
                            for x in 0..<min(tw, W - tx) { dst[out + x] = sample(row + 2 * x) }
                        }
                    }
                } else if let so = r[stripOffsets] {
                    let offs = t.ints(so)
                    let rps = int(rowsPerStrip) ?? H
                    for (k, base) in offs.enumerated() {
                        let y0 = k * rps, rows = min(rps, H - y0)
                        if rows <= 0 { break }
                        guard base + 2 * rows * W <= src.count else { throw DNGError.corrupt("strip \(k) past end") }
                        for i in 0..<(rows * W) { dst[y0 * W + i] = sample(base + 2 * i) }
                    }
                } else {
                    throw DNGError.corrupt("no strips or tiles")
                }
            }
        }

        if let lt = r[linearization] {
            let table = t.ints(lt).map { UInt16(clamping: $0) }
            let last = table.count - 1
            for i in 0..<full.count { full[i] = table[min(Int(full[i]), last)] }
        }

        // Active area (top, left, bottom, right); the CFA pattern is relative to its origin.
        var top = 0, left = 0, bottom = H, right = W
        if let aa = r[activeArea] { let v = t.ints(aa); if v.count == 4 { (top, left, bottom, right) = (v[0], v[1], v[2], v[3]) } }

        guard let rep = r[cfaRepeat].map({ t.ints($0) }), rep == [2, 2],
              let pat = r[cfaPattern].map({ t.ints($0) }), pat.count == 4 else {
            throw DNGError.unsupported("CFA is not a 2x2 pattern")
        }
        let letters = pat.map { ["R", "G", "B"][min($0, 2)] }
        let cfa = letters.joined()
        var phase: (Int, Int)? = nil
        for rr in 0..<2 { for cc in 0..<2 where phase == nil && letters[rr * 2 + cc] == "R" {
            guard letters[((rr + 1) % 2) * 2 + (cc + 1) % 2] == "B" else { throw DNGError.unsupported("not a Bayer pattern: \(cfa)") }
            phase = (rr, cc)
        } }
        guard let ph = phase else { throw DNGError.unsupported("no red site in \(cfa)") }
        let (pr, pc) = ph

        let y0 = top + pr, x0 = left + pc
        let h = (bottom - y0) / 2 * 2, w = (right - x0) / 2 * 2
        var dn = [UInt16](repeating: 0, count: w * h)
        full.withUnsafeBufferPointer { s in
            dn.withUnsafeMutableBufferPointer { d in
                for y in 0..<h { for x in 0..<w { d[y * w + x] = s[(y0 + y) * W + x0 + x] } }
            }
        }

        // Metadata: ISO from the EXIF IFD (or IFD0), as-shot neutral, file black/white (informational).
        var iso: Int? = intIn(ifd0, isoTag)
        if iso == nil, let ex = intIn(ifd0, exifIFD), let exif = try? t.ifd(ex) { iso = intIn(exif.entries, isoTag) }
        let neutral = ifd0[asShotNeutral].map { t.doubles($0) }
        let black = r[blackLevel].map { t.doubles($0) } ?? [0]
        let white = r[whiteLevel].map { t.doubles($0)[0] }

        return RawMosaic(width: w, height: h, dn: dn, cfa: cfa, offset: (pr, pc), iso: iso, asShotNeutral: neutral,
                         fileBlack: black, fileWhite: white, name: url.deletingPathExtension().lastPathComponent)
    }
}
