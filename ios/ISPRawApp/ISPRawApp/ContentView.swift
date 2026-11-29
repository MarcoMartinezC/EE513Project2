// UI: open a DNG (and optionally its Python reference), choose options, run or benchmark,
// see the image, stage timings and the per-stage comparison, export PNG + JSON.

import Combine
import QuartzCore
import SwiftUI
import UIKit
import UniformTypeIdentifiers

extension RawMosaic: @unchecked Sendable {}
extension Verifier: @unchecked Sendable {}

struct BenchRow: Identifiable { let id = UUID(); let name: String; let wall: (Double, Double); let gpu: (Double, Double) }

@MainActor
final class AppModel: ObservableObject {
    @Published var status = "Open a DNG converted from a Z 50 NEF."
    @Published var raw: RawMosaic?
    @Published var refName: String?
    @Published var image: UIImage?
    @Published var report: RunReport?
    @Published var checks: [StageCheck] = []
    @Published var mismatches: [String] = []
    @Published var bench: [BenchRow] = []
    @Published var busy = false
    @Published var options = RunOptions()
    @Published var isoText = ""
    @Published var shareURLs: [URL] = []

    private(set) var cal: CalibrationBundle?
    private var isp: MetalISP?
    private var verifier: Verifier?

    init() {
        do {
            // A blue folder reference keeps ISPBundle/ in the app; a synchronized (yellow) folder
            // copies its files to the bundle root. Accept either.
            guard let dir = Bundle.main.url(forResource: "ISPBundle", withExtension: nil) ?? Bundle.main.resourceURL,
                  FileManager.default.fileExists(atPath: dir.appendingPathComponent("calibration.json").path) else {
                status = "calibration.json missing from the app: add the ISPBundle folder to the target (see ios/README.md)."; return
            }
            let c = try CalibrationBundle(directory: dir)
            cal = c
            isp = try MetalISP(calibration: c)
            status = "Calibration loaded: \(c.mosaicW)x\(c.mosaicH), \(c.defectIndices.count) defects, shading \(c.file.shading.kind). Open a DNG."
        } catch {
            status = "Setup failed: \(error.localizedDescription)"
        }
    }

    var hasLearned: Bool { cal?.file.learned != nil }
    var hasFP16: Bool { cal?.file.learnedFP16 != nil }

    func openDNG(_ url: URL) {
        busy = true; status = "Reading \(url.lastPathComponent)…"
        Task.detached {
            let ok = url.startAccessingSecurityScopedResource(); defer { if ok { url.stopAccessingSecurityScopedResource() } }
            do {
                let t0 = CACurrentMediaTime()
                let r = try DNGReader.read(url: url)
                let ms = (CACurrentMediaTime() - t0) * 1e3
                await MainActor.run {
                    self.raw = r; self.image = nil; self.report = nil; self.checks = []; self.bench = []; self.shareURLs = []
                    self.isoText = r.iso.map(String.init) ?? ""
                    self.status = "\(r.name): \(r.width)x\(r.height), CFA \(r.cfa) offset \(r.offset), ISO \(r.iso.map(String.init) ?? "?"), read in \(Int(ms)) ms"
                    self.busy = false
                }
            } catch {
                await MainActor.run { self.status = "Could not read DNG: \(error.localizedDescription)"; self.busy = false }
            }
        }
    }

    func openReference(_ url: URL) {
        let ok = url.startAccessingSecurityScopedResource(); defer { if ok { url.stopAccessingSecurityScopedResource() } }
        do {
            let v = try Verifier(url: url)
            verifier = v; refName = url.lastPathComponent
            options.denoise = DenoiseChoice(rawValue: v.ref.denoise) ?? options.denoise
            options.wb = WBChoice(rawValue: v.ref.wb) ?? options.wb
            status = "Reference \(url.lastPathComponent): \(v.ref.points.count) probe pixels, denoise \(v.ref.denoise), wb \(v.ref.wb). Options set to match."
        } catch {
            status = "Could not read reference: \(error.localizedDescription)"
        }
    }

    func run(benchmarkRuns: Int = 0) {
        guard let raw, let isp else { return }
        var opt = options
        opt.isoOverride = Int(isoText)
        let verifier = self.verifier
        busy = true; status = benchmarkRuns > 0 ? "Benchmark: 1 warm-up + \(benchmarkRuns) runs…" : "Running…"
        Task.detached {
            do {
                var reports: [RunReport] = []
                // The first run is the checked one; in a benchmark it is also the discarded warm-up.
                let first = try isp.run(raw, opt, verifier: verifier)
                for _ in 0..<benchmarkRuns { reports.append(try isp.run(raw, opt)) }
                let cg = isp.displayImage()
                await MainActor.run {
                    self.report = benchmarkRuns > 0 ? reports.last : first
                    self.image = cg.map { UIImage(cgImage: $0) }
                    if let v = verifier {
                        self.checks = v.checks
                        self.mismatches = v.mismatches(raw: raw, denoise: opt.denoise.rawValue, wb: opt.wb.rawValue, iso: first.iso)
                    }
                    if benchmarkRuns > 0 { self.bench = AppModel.summarise(reports) }
                    let total = benchmarkRuns > 0 ? (self.bench.first(where: { $0.name == "total" })?.wall.0 ?? 0) : first.totalMs
                    self.status = "Done: \(Int(total)) ms total" + (self.checks.isEmpty ? "" :
                        ", verification \(self.checks.allSatisfy(\.pass) ? "PASSED" : "has failures")")
                    self.busy = false
                    self.writeExports(raw: raw, opt: opt, first: first, runs: reports)
                }
            } catch {
                await MainActor.run { self.status = "Run failed: \(error.localizedDescription)"; self.busy = false }
            }
        }
    }

    nonisolated static func summarise(_ rs: [RunReport]) -> [BenchRow] {
        func ms(_ v: [Double]) -> (Double, Double) {
            let m = v.reduce(0, +) / Double(v.count)
            let s = v.count > 1 ? (v.map { ($0 - m) * ($0 - m) }.reduce(0, +) / Double(v.count - 1)).squareRoot() : 0
            return (m, s)
        }
        guard let names = rs.first?.times.map(\.name) else { return [] }
        var rows = names.map { n in
            BenchRow(name: n, wall: ms(rs.compactMap { $0.times.first { $0.name == n }?.wallMs }),
                     gpu: ms(rs.compactMap { $0.times.first { $0.name == n }?.gpuMs }))
        }
        rows.append(BenchRow(name: "total", wall: ms(rs.map(\.totalMs)), gpu: ms(rs.map { $0.times.reduce(0) { $0 + $1.gpuMs } })))
        return rows
    }

    private func writeExports(raw: RawMosaic, opt: RunOptions, first: RunReport, runs: [RunReport]) {
        guard let isp else { return }
        let stem = "\(raw.name)_\(opt.denoise.rawValue)_\(opt.wb.rawValue.replacingOccurrences(of: "-", with: ""))"
        let dir = FileManager.default.temporaryDirectory
        var urls: [URL] = []
        let png = dir.appendingPathComponent("\(stem).ios.png")
        do { try isp.writePNG16(to: png); urls.append(png) } catch { status += " (PNG export failed)" }

        var u = utsname(); uname(&u)
        let machine = withUnsafeBytes(of: &u.machine) { String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self) }
        var j: [String: Any] = [
            "dng": raw.name, "sensor_hw": [raw.height, raw.width], "iso": first.iso,
            "options": ["denoise": opt.denoise.rawValue, "wb": opt.wb.rawValue, "demosaic": opt.demosaic.rawValue,
                        "compute_units": opt.units.rawValue, "fp16_model": opt.fp16Model],
            "wb_gains_rgb": first.wbGains, "notes": (runs.last ?? first).notes,
            "hardware": ["machine": machine, "system": "iOS \(UIDevice.current.systemVersion)"],
            "upload_ms": first.uploadMs,
            "single_run_ms": Dictionary(uniqueKeysWithValues: first.times.map { ($0.name, ["wall": $0.wallMs, "gpu": $0.gpuMs]) }),
        ]
        if !runs.isEmpty {
            j["runs"] = runs.count; j["warmup_discarded"] = 1
            j["stages_ms"] = Dictionary(uniqueKeysWithValues: AppModel.summarise(runs).map {
                ($0.name, ["wall_mean": $0.wall.0, "wall_std": $0.wall.1, "gpu_mean": $0.gpu.0, "gpu_std": $0.gpu.1])
            })
        }
        if !checks.isEmpty {
            j["verification"] = ["reference": refName ?? "", "mismatched_settings": mismatches,
                                 "stages": checks.map { ["stage": $0.stage, "max_abs": $0.maxAbs, "rms": $0.rms,
                                                         "mean_diff": $0.meanDiff, "tolerance": $0.tolerance, "pass": $0.pass] }]
        }
        let jsonURL = dir.appendingPathComponent("\(stem).ios.json")
        if let data = try? JSONSerialization.data(withJSONObject: j, options: [.prettyPrinted, .sortedKeys]),
           (try? data.write(to: jsonURL)) != nil { urls.append(jsonURL) }
        shareURLs = urls
    }
}

struct ContentView: View {
    @StateObject private var m = AppModel()
    @State private var importing = false
    @State private var importKind = 0  // 0 DNG, 1 reference JSON
    private let dngType = UTType(filenameExtension: "dng") ?? .data

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    Text(m.status).font(.footnote)
                    Button("Open DNG…") { importKind = 0; importing = true }
                    Button("Open Python reference (.json)…") { importKind = 1; importing = true }
                    if let r = m.refName { Text("Reference: \(r)").font(.caption) }
                }
                Section("Options") {
                    Picker("Denoise", selection: $m.options.denoise) {
                        ForEach(DenoiseChoice.allCases) { c in
                            if c != .learned || m.hasLearned { Text(c.rawValue).tag(c) }
                        }
                    }
                    if m.options.denoise == .learned {
                        Picker("Compute units", selection: $m.options.units) { ForEach(UnitsChoice.allCases) { Text($0.rawValue).tag($0) } }
                        if m.hasFP16 { Toggle("float16 model", isOn: $m.options.fp16Model) }
                    }
                    Picker("White balance", selection: $m.options.wb) { ForEach(WBChoice.allCases) { Text($0.rawValue).tag($0) } }
                    Picker("Demosaic", selection: $m.options.demosaic) { ForEach(DemosaicChoice.allCases) { Text($0.rawValue).tag($0) } }
                    HStack { Text("ISO"); TextField("from file", text: $m.isoText).keyboardType(.numberPad).multilineTextAlignment(.trailing) }
                }
                Section {
                    Button("Run (and verify)") { m.run() }.disabled(m.raw == nil || m.busy)
                    Button("Benchmark: warm-up + 5 runs") { m.run(benchmarkRuns: 5) }.disabled(m.raw == nil || m.busy)
                    if m.busy { ProgressView() }
                }
                if let img = m.image {
                    Section("Output") { Image(uiImage: img).resizable().scaledToFit() }
                }
                if let r = m.report {
                    Section("Stages (last run)") {
                        ForEach(r.times) { t in
                            HStack { Text(t.name); Spacer(); Text(String(format: "%.1f ms (GPU %.1f)", t.wallMs, t.gpuMs)).monospacedDigit() }
                        }
                        HStack { Text("total").bold(); Spacer(); Text(String(format: "%.1f ms", r.totalMs)).monospacedDigit() }
                        Text(String(format: "upload %.1f ms · ISO %d · WB %.4f %.4f %.4f", r.uploadMs, r.iso, r.wbGains[0], r.wbGains[1], r.wbGains[2]))
                            .font(.caption)
                        ForEach(r.notes, id: \.self) { Text($0).font(.caption).foregroundStyle(.orange) }
                    }
                }
                if !m.bench.isEmpty {
                    Section("Benchmark (mean ± std, ms)") {
                        ForEach(m.bench) { b in
                            HStack { Text(b.name); Spacer()
                                Text(String(format: "%.1f ± %.1f  (GPU %.1f)", b.wall.0, b.wall.1, b.gpu.0)).monospacedDigit() }
                        }
                    }
                }
                if !m.checks.isEmpty {
                    Section("App vs Python (probe pixels)") {
                        ForEach(m.mismatches, id: \.self) { Text("⚠︎ \($0)").foregroundStyle(.red).font(.caption) }
                        ForEach(m.checks) { c in
                            HStack {
                                Text(c.pass ? "✓" : "✗").foregroundStyle(c.pass ? .green : .red)
                                Text(c.stage); Spacer()
                                Text(String(format: "max %.1e  rms %.1e", c.maxAbs, c.rms)).monospacedDigit().font(.caption)
                            }
                        }
                    }
                }
                if !m.shareURLs.isEmpty {
                    Section { ShareLink("Export 16-bit PNG + JSON", items: m.shareURLs) }
                }
            }
            .navigationTitle("ISP from raw")
        }
        .fileImporter(isPresented: $importing, allowedContentTypes: importKind == 0 ? [dngType] : [.json]) { result in
            guard case .success(let url) = result else { return }
            if importKind == 0 { m.openDNG(url) } else { m.openReference(url) }
        }
    }
}
