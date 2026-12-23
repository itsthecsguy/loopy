import Combine
import Foundation
import UIKit
#if os(iOS)
import os
#endif

/// Records what a test on a real phone has to answer: the memory limit iOS grants, the least memory that
/// was left, the heat, and whether iOS closed the app midway. Nothing leaves the phone unless the report
/// is copied by hand.
final class RunMonitor: ObservableObject {
    @Published private(set) var freeGiB: Double = 0
    @Published private(set) var thermal = "nominal"
    /// Set when the previous run was cut off while loading or generating.
    @Published private(set) var lastCrash: String?

    let limitGiB: Double
    private(set) var lowestGiB: Double
    private var stage: String?
    private var timer: Timer?

    init() {
        let start = Self.available()
        limitGiB = start
        lowestGiB = start
        freeGiB = start
        lastCrash = UserDefaults.standard.string(forKey: "stage")
        UserDefaults.standard.removeObject(forKey: "stage")
        timer = Timer.scheduledTimer(withTimeInterval: 0.5, repeats: true) { [weak self] _ in self?.sample() }
    }

    /// Call when heavy work begins, and with nil when it ends normally.
    func enter(_ stage: String?) {
        self.stage = stage
        if stage == nil { UserDefaults.standard.removeObject(forKey: "stage") }
        sample()
    }

    private func sample() {
        freeGiB = Self.available()
        lowestGiB = min(lowestGiB, freeGiB)
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: thermal = "nominal"
        case .fair: thermal = "fair"
        case .serious: thermal = "serious"
        case .critical: thermal = "critical"
        @unknown default: thermal = "unknown"
        }
        if let stage {
            UserDefaults.standard.set(
                String(format: "while %@, %.2f GiB free, heat %@", stage, freeGiB, thermal), forKey: "stage")
        }
    }

    func report(telemetry t: GlimmerTelemetry, status: String) -> String {
        let info = Bundle.main.infoDictionary
        let version = "\(info?["CFBundleShortVersionString"] ?? "?") (\(info?["CFBundleVersion"] ?? "?"))"
        var lines = [
            "Loopy \(version)",
            "Device: \(Self.model), \(ProcessInfo.processInfo.operatingSystemVersionString)",
            String(format: "Memory limit at launch: %.2f GiB, lowest free: %.2f GiB", limitGiB, lowestGiB),
            String(format: "Model: %.2f GiB, %d layers in memory, %d streamed, packed %@",
                   t.deviceGiB, t.residentLayers, t.streamedLayers, t.packedWeights ? "yes" : "no"),
            String(format: "Speed: %.1f tok/s, prompt %.1f tok/s, %d tokens",
                   t.decodeTokS, t.prefillTokS, t.generatedTokens),
            "Heat: \(thermal)",
            "Status: \(status)",
        ]
        if let lastCrash { lines.append("Previous run closed \(lastCrash)") }
        return lines.joined(separator: "\n")
    }

    /// Memory this app may still use before iOS closes it.
    static func available() -> Double {
        #if os(iOS)
        return Double(os_proc_available_memory()) / Double(1 << 30)
        #else
        return Double(loopy_ios_available_memory_bytes()) / Double(1 << 30)
        #endif
    }

    private static let model: String = {
        var info = utsname()
        uname(&info)
        return withUnsafeBytes(of: &info.machine) { String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self) }
    }()
}
